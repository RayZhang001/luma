// The draft model's kernels (gpumodel/dspark.rs) whose arithmetic is the same on every GPU. The file that includes this one has
// the matrix products and says how a row of activations lies in GPU memory: `DsScale`, what a block of 32 values keeps beside
// its nibbles, and slice32(v, q, s, ldq, lds, w), a warp's 32 values -> block w of columns q / q + ldq (words) and s / s + lds.
#pragma once
// A call's inputs, the first three from mapped host memory: the newest token's embedding x [d] into the four streams of row 0, h [T][4][d], and of
// the other rows the guesses' (x0 [T][d]); `mw` words of the token's row of the last-token matrix; one more word. Grid (ceil(d / 256), T),
// block 256
extern "C" __global__ void ds_start(const unsigned *x, const unsigned *x0, unsigned *h, int d, const unsigned *m, unsigned *mo, int mw,
                                    const unsigned *one, unsigned *oo) {
  pdl_entry();
  const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  const bool more = blockIdx.x == 0 && t == 0;
  const unsigned v = i < d ? __ldcg(t ? x0 + (size_t)t * d + i : x + i) : 0u, w = more && i < mw ? __ldcg(m + i) : 0u;
  if (i < d)
#pragma unroll
    for (int s = 0; s < 4; s++) h[((size_t)t * 4 + s) * d + i] = v;
  if (more && i < mw) mo[i] = w;
  if (more && i == 0) *oo = __ldcg(one);
}

// x [T][ldx], k values of it -> columns 2t, 2t + 1. Grid (ceil(k / 256), T), block 256
extern "C" __global__ void ds_slices(const float *x, int ldx, int k, unsigned *q, DsScale *s) {
  pdl_entry();
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5), t = blockIdx.y;
  if (w * 32 >= k) return;
  slice32(x[(size_t)t * ldx + w * 32 + (threadIdx.x & 31)], q + (size_t)t * 2 * (k >> 3), s + (size_t)t * 2 * (k >> 5), k >> 3, k >> 5, w);
}

// the same of x's RMS norm by the weights nw. Grid T, block 1024
extern "C" __global__ void ds_norm_slices(const float *x, int ldx, int k, const float *nw, unsigned *q, DsScale *s, float eps) {
  pdl_entry();
  __shared__ float sh[32];
  const int t = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  x += (size_t)t * ldx;
  float a = 0.f;
  for (int i = threadIdx.x; i < k; i += 1024) a += x[i] * x[i];
#pragma unroll
  for (int i = 16; i; i >>= 1) a += __shfl_xor_sync(0xffffffffu, a, i);
  if (lane == 0) sh[warp] = a;
  __syncthreads();
  a = sh[lane];
#pragma unroll
  for (int i = 16; i; i >>= 1) a += __shfl_xor_sync(0xffffffffu, a, i);
  const float r = rsqrtf(a / k + eps);
  for (int w = warp; w * 32 < k; w += 32) slice32(x[w * 32 + lane] * r * nw[w * 32 + lane], q + (size_t)t * 2 * (k >> 3), s + (size_t)t * 2 * (k >> 5), k >> 3, k >> 5, w);
}
// RoPE of the last RD dimensions, adjacent pairs in neighbouring lanes
#define DS_HD 512
#define DS_RD 64
__device__ __forceinline__ float ds_rope(float v, int dim, int pos, float dir) {
  const int j = dim - (DS_HD - DS_RD);
  const float o = __shfl_xor_sync(0xffffffffu, v, 1);
  if (j < 0) return v;
  float s, c;
  sincosf((float)pos * expf((j >> 1) * (-9.210340371976184f * 2.f / DS_RD)), &s, &c);
  return v * c + (j & 1 ? o : -o) * s * dir;
}

// keys / values of T rows from position pos: x [T][ldx], stage z's 512 at 512 z -> normed, rotated, rounded to FP8 -> its ring
// [R][512]. Grid (T, stages), block 512
extern "C" __global__ void ds_kv(const float *x, int ldx, const float *nw, __nv_bfloat16 *ring, int R, int pos, float eps) {
  pdl_entry();
  __shared__ float sh[16];
  const int t = blockIdx.x, z = blockIdx.y, d = threadIdx.x, warp = d >> 5, lane = d & 31;
  float v = x[(size_t)t * ldx + z * DS_HD + d], a = v * v;
#pragma unroll
  for (int i = 16; i; i >>= 1) a += __shfl_xor_sync(0xffffffffu, a, i);
  if (lane == 0) sh[warp] = a;
  __syncthreads();
  a = 0.f;
#pragma unroll
  for (int i = 0; i < 16; i++) a += sh[i];
  v = ds_rope(v * rsqrtf(a / DS_HD + eps) * nw[z * DS_HD + d], d, pos + t, 1.f);
  // (E4M3 with a power-of-two scale a block of 32)
  a = fmaxf(fabsf(v), 1e-4f);
#pragma unroll
  for (int i = 16; i; i >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, i));
  const unsigned b = __float_as_uint(a * (1.f / 448.f));
  const float s = __uint_as_float(((b >> 23) + ((b & 0x7fffffu) != 0)) << 23), u = fminf(fabsf(v) / s, 448.f);
  const float step = __uint_as_float((max((int)(__float_as_uint(u) >> 23), 121) - 3) << 23);
  ring[((size_t)z * R + (pos + t) % R) * DS_HD + d] = __float2bfloat16(copysignf(rintf(u / step) * step * s, v));
}

// attention of head h of row t (position pos + t) over the ring's rows from `base` and the last 128 before pos on, up to
// pos + T: q [T][64][512] -> its share of the output's columns (32768 long). Grid (T, 64), block 512
extern "C" __global__ void ds_attn(const float *q, const __nv_bfloat16 *ring, const float *sinks, unsigned *oq, DsScale *os, int R, int pos, int base, int T) {
  pdl_entry();
  __shared__ float sq[DS_HD], sc[256];
  const int t = blockIdx.x, h = blockIdx.y, d = threadIdx.x, warp = d >> 5, lane = d & 31;
  const int n0 = max(base, pos - 128), N = pos + T - n0;
  sq[d] = ds_rope(q[((size_t)t * 64 + h) * DS_HD + d], d, pos + t, 1.f);
  __syncthreads();
  float ql[16];
#pragma unroll
  for (int i = 0; i < 16; i++) ql[i] = sq[lane * 16 + i];
  for (int n = warp; n < N; n += 16) {
    const uint4 *k = (const uint4 *)(ring + (size_t)((n0 + n) % R) * DS_HD) + lane * 2;
    const uint4 a = k[0], b = k[1];
    const unsigned w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) s += __uint_as_float(w[i] << 16) * ql[2 * i] + __uint_as_float(w[i] & 0xffff0000u) * ql[2 * i + 1];
#pragma unroll
    for (int i = 16; i; i >>= 1) s += __shfl_xor_sync(0xffffffffu, s, i);
    if (lane == 0) sc[n] = s * 0.044194173824159216f;
  }
  __syncthreads();
  float m = sinks[h];
  for (int n = lane; n < N; n += 32) m = fmaxf(m, sc[n]);
#pragma unroll
  for (int i = 16; i; i >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i));
  __syncthreads();  // (every warp has read sc)
  if (d < N) sc[d] = expf(sc[d] - m);
  __syncthreads();
  float z = lane == 0 ? expf(sinks[h] - m) : 0.f;
  for (int n = lane; n < N; n += 32) z += sc[n];
#pragma unroll
  for (int i = 16; i; i >>= 1) z += __shfl_xor_sync(0xffffffffu, z, i);
  float v = 0.f;
  const int p0 = n0 % R, turn = min(N, R - p0);  // the ring's end
  const __nv_bfloat16 *k = ring + (size_t)p0 * DS_HD + d;
#pragma unroll 8
  for (int n = 0; n < turn; n++) v += sc[n] * __bfloat162float(k[n * DS_HD]);
  k = ring + d;
#pragma unroll 8
  for (int n = turn; n < N; n++) v += sc[n] * __bfloat162float(k[(n - turn) * DS_HD]);
  v = ds_rope(v / z, d, pos + t, -1.f);
  slice32(v, oq + (size_t)t * 2 * 4096, os + (size_t)t * 2 * 1024, 4096, 1024, h * 16 + warp);
}

// y [T][E] = gate [E][d] x. Grid (E, T), block 256
extern "C" __global__ void ds_gate(const __nv_bfloat16 *gate, const float *x, float *y, int E, int d) {
  pdl_entry();
  __shared__ float sh[8];
  const int e = blockIdx.x, t = blockIdx.y, lane = threadIdx.x & 31;
  const uint4 *w = (const uint4 *)(gate + (size_t)e * d);
  const float4 *v = (const float4 *)(x + (size_t)t * d);
  float s = 0.f;
  for (int i = threadIdx.x; i < d / 8; i += 256) {
    const uint4 r = w[i];
    const float4 a = v[2 * i], b = v[2 * i + 1];
    s += __uint_as_float(r.x << 16) * a.x + __uint_as_float(r.x & 0xffff0000u) * a.y + __uint_as_float(r.y << 16) * a.z + __uint_as_float(r.y & 0xffff0000u) * a.w;
    s += __uint_as_float(r.z << 16) * b.x + __uint_as_float(r.z & 0xffff0000u) * b.y + __uint_as_float(r.w << 16) * b.z + __uint_as_float(r.w & 0xffff0000u) * b.w;
  }
#pragma unroll
  for (int i = 16; i; i >>= 1) s += __shfl_xor_sync(0xffffffffu, s, i);
  if (lane == 0) sh[threadIdx.x >> 5] = s;
  __syncthreads();
  if (threadIdx.x) return;
  s = 0.f;
#pragma unroll
  for (int i = 0; i < 8; i++) s += sh[i];
  y[t * E + e] = s;
}

// the best three of the experts by key, those without a slot left out where `slot` is given
__device__ __forceinline__ void ds_best3(int (&b)[3], const float *key, const int *slot, int E) {
  b[0] = b[1] = b[2] = -1;
  for (int i = 0; i < E; i++) {
    if (slot && slot[i] < 0) continue;
    int x = i;
#pragma unroll
    for (int j = 0; j < 3; j++)
      if (b[j] < 0 || (x >= 0 && key[x] > key[b[j]])) {
        const int y = b[j];
        b[j] = x, x = y;
        if (x < 0) break;
      }
  }
}
// each token's picks among the experts with a slot (>= 0: where their matrices lie; at least three): the best by
// sqrt(softplus(logit)) + bias, their slots and weights. count (or null): one more for each of the three it would pick of all
// E <= 128. Grid T, block 128
extern "C" __global__ void ds_route(const float *logits, const float *bias, const int *slot, int *sel, float *wts, unsigned *count, int E, float route_scale) {
  pdl_entry();
  __shared__ float sc[128], key[128];
  __shared__ int sl[128];
  const int t = blockIdx.x, e = threadIdx.x;
  if (e < E) sc[e] = sqrtf(log1pf(expf(-fabsf(logits[t * E + e]))) + fmaxf(logits[t * E + e], 0.f)), key[e] = sc[e] + bias[e], sl[e] = slot[e];
  __syncthreads();
  int b[3];
  if (e == 0) {
    ds_best3(b, key, sl, E);
    const float s = route_scale / (sc[b[0]] + sc[b[1]] + sc[b[2]]);
#pragma unroll
    for (int j = 0; j < 3; j++) sel[t * 3 + j] = sl[b[j]], wts[t * 3 + j] = sc[b[j]] * s;
  } else if (e == 32 && count) {
    ds_best3(b, key, nullptr, E);
#pragma unroll
    for (int j = 0; j < 3; j++) atomicAdd(count + b[j], 1u);
  }
}

// All T <= 4 tokens routed in one block, plus unique-expert plan written to sel[12..24] (slot, -1 unused) and
// sel[24..36] (bitmask of pick p = t*3 + j). Grid 1, block 128 * T.
extern "C" __global__ void ds_route_plan(const float *logits, const float *bias, const int *slot, int *sel, float *wts, unsigned *count, int E, int T, float route_scale) {
  pdl_entry();
  __shared__ float sc[4][128], key[4][128];
  __shared__ int sl[128], out_sel[12], ps[12], pm[12];
  const int e = threadIdx.x & 127, t = threadIdx.x >> 7;
  if (t == 0 && e < E) sl[e] = slot[e];
  if (e < E) {
    const float lg = logits[t * E + e];
    sc[t][e] = sqrtf(log1pf(expf(-fabsf(lg))) + fmaxf(lg, 0.f));
    key[t][e] = sc[t][e] + bias[e];
  }
  __syncthreads();
  int b[3];
  if (e == 0) {
    ds_best3(b, key[t], sl, E);
    const float s = route_scale / (sc[t][b[0]] + sc[t][b[1]] + sc[t][b[2]]);
#pragma unroll
    for (int j = 0; j < 3; j++) {
      const int sj = sl[b[j]];
      sel[t * 3 + j] = sj;
      out_sel[t * 3 + j] = sj;
      wts[t * 3 + j] = sc[t][b[j]] * s;
    }
  } else if (e == 32 && count) {
    ds_best3(b, key[t], nullptr, E);
#pragma unroll
    for (int j = 0; j < 3; j++) atomicAdd(count + b[j], 1u);
  }
  __syncthreads();
  if (t == 0 && e == 0) {
    int nu = 0;
    for (int p = 0; p < 3 * T; p++) {
      const int s = out_sel[p];
      int f = -1;
      for (int u = 0; u < nu; u++)
        if (ps[u] == s) {
          f = u;
          break;
        }
      if (f < 0) {
        f = nu++;
        ps[f] = s;
        pm[f] = 0;
      }
      pm[f] |= 1 << p;
    }
    for (int u = 0; u < 3 * T; u++) {
      sel[12 + u] = u < nu ? ps[u] : -1;
      sel[24 + u] = u < nu ? pm[u] : 0;
    }
  }
}

// a [T][d] += sum_{j=0..2} part[(t * 3 + j) * d + i]. Grid (ceil(d / 256), T), block 256.
extern "C" __global__ void ds_down_add(const float *__restrict__ part, float *__restrict__ a, int d) {
  pdl_entry();
  const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  if (i >= d) return;
  const float *p = part + (size_t)(t * 3) * d + i;
  a[(size_t)t * d + i] += p[0] + p[d] + p[2 * d];
}

// a pick's SwiGLU times its weight -> two columns: the picks' [T][3][2], behind them the shared expert's [T][2]. Grid
// (inter / 256, T, 4), block 256
extern "C" __global__ void ds_glu(const float *gu, const float *wts, unsigned *q, DsScale *s, int inter, float lim, int T) {
  pdl_entry();
  const int w = blockIdx.x * 8 + (threadIdx.x >> 5), t = blockIdx.y, j = blockIdx.z, i = w * 32 + (threadIdx.x & 31), p = j < 3 ? t * 3 + j : T * 3 + t;
  if (w * 32 >= inter) return;
  const float *r = gu + ((size_t)t * 4 + j) * 2 * inter + i;
  const float g = fminf(r[0], lim), u = fminf(fmaxf(r[inter], -lim), lim);
  slice32(g / (1.f + expf(-g)) * u * (j < 3 ? wts[p] : 1.f), q + (size_t)p * 2 * (inter >> 3), s + (size_t)p * 2 * (inter >> 5), inter >> 3, inter >> 5, w);
}

// the best of the draft vocabulary after its token *prev: logits + mh x the token's embedding me (rank 256), kept in `val`. A block's
// 64 ids: their best, the sum of exp(value - best), its id. Grid ceil(V / 64), block 256
extern "C" __global__ void ds_pick_blocks(const float *logits, const __nv_bfloat16 *mh, const __nv_bfloat16 *me, const int *prev, float *part, int V, float *val) {
  pdl_entry();
  __shared__ float sm[8], ss[8];
  __shared__ int sa[8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, b0 = blockIdx.x * 64 + warp * 8;
  const __nv_bfloat16 *e = me + (size_t)*prev * 256 + lane * 8;
  float ev[8];
#pragma unroll
  for (int i = 0; i < 8; i++) ev[i] = __bfloat162float(e[i]);
  float v[8], m = -INFINITY;
  int a = b0;
#pragma unroll
  for (int n = 0; n < 8; n++) {
    float s = 0.f;
    if (b0 + n < V) {
      const uint4 w = *(const uint4 *)(mh + (size_t)(b0 + n) * 256 + lane * 8);
      const unsigned x[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int i = 0; i < 4; i++) s += __uint_as_float(x[i] << 16) * ev[2 * i] + __uint_as_float(x[i] & 0xffff0000u) * ev[2 * i + 1];
      if (lane == 0) s += logits[b0 + n];
    } else {
      s = -INFINITY;
    }
    v[n] = s;
  }
#pragma unroll
  for (int n = 0; n < 8; n++) {
#pragma unroll
    for (int i = 16; i; i >>= 1) v[n] += __shfl_xor_sync(0xffffffffu, v[n], i);
    if (v[n] > m) m = v[n], a = b0 + n;
  }
  if (lane == 0) {
#pragma unroll
    for (int n = 0; n < 8; n++)
      if (b0 + n < V) val[b0 + n] = v[n];
  }
  if (lane == 0) sm[warp] = m, sa[warp] = a;
  __syncthreads();
  m = sm[0], a = sa[0];
#pragma unroll
  for (int i = 1; i < 8; i++)
    if (sm[i] > m) m = sm[i], a = sa[i];
  if (lane == 0) {
    float s = 0.f;
#pragma unroll
    for (int n = 0; n < 8; n++) s += expf(v[n] - m);
    ss[warp] = s;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    float *p = part + blockIdx.x * 4, s = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) s += ss[i];
    p[0] = m, p[1] = s, ((int *)p)[2] = a;
  }
}
// the best of the n blocks: its id in the draft vocabulary to *next, its token to host[0], its probability to host[1]. Grid 1,
// block 1024, n <= 1024
extern "C" __global__ void ds_pick(const float *part, const int *ids, int n, int *next, int *host) {
  pdl_entry();
  __shared__ float sm[32], ss[32];
  __shared__ int sa[32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const float4 p = threadIdx.x < n ? ((const float4 *)part)[threadIdx.x] : make_float4(-INFINITY, 0.f, 0.f, 0.f);
  float m = p.x;
  int id = __float_as_int(p.z);
  // (of equals the lowest id, wherever it is)
#define DS_BEST(om, oid) { const float o = om; const int oi = oid; if (o > m || (o == m && oi < id)) m = o, id = oi; }
#pragma unroll
  for (int i = 16; i; i >>= 1) DS_BEST(__shfl_xor_sync(0xffffffffu, m, i), __shfl_xor_sync(0xffffffffu, id, i))
  if (lane == 0) sm[warp] = m, sa[warp] = id;
  __syncthreads();
  m = sm[lane], id = sa[lane];
#pragma unroll
  for (int i = 16; i; i >>= 1) DS_BEST(__shfl_xor_sync(0xffffffffu, m, i), __shfl_xor_sync(0xffffffffu, id, i))
#undef DS_BEST
  float s = p.y * expf(p.x - m);
#pragma unroll
  for (int i = 16; i; i >>= 1) s += __shfl_xor_sync(0xffffffffu, s, i);
  if (lane == 0) ss[warp] = s;
  __syncthreads();
  if (threadIdx.x) return;
  s = 0.f;
  for (int i = 0; i < 32; i++) s += ss[i];
  *next = id;
  host[0] = ids[id];
  ((float *)host)[1] = 1.f / s;
}
// ds_pick_blocks and ds_pick for a request that draws by races (noise.cuh). The guess is the winner of the race over the draft
// model's own logits, or its likeliest token where that is the surer one: the target runs the same race over logits near these.
#define DS_RACE_PULL .85f  // the draft model's logits count this much in its races: they are too sure of themselves
// a leader and the runner-up's level; `b`'s tokens are others than `a`'s
struct DsRace {
  float z, z2, v;
  int id;
};
__device__ __forceinline__ void ds_race_join(DsRace &a, const DsRace &b) {
  const bool other = b.z > a.z || (b.z == a.z && b.id < a.id);
  const float lost = other ? max(a.z, b.z2) : max(b.z, a.z2);
  if (other) a.z = b.z, a.v = b.v, a.id = b.id;
  a.z2 = max(lost, other ? a.z2 : b.z2);
}
template <int LANES>
__device__ __forceinline__ void ds_race_warp(DsRace &a) {
#pragma unroll
  for (int o = LANES / 2; o; o >>= 1) {
    const DsRace b = {__shfl_xor_sync(0xffffffffu, a.z, o), __shfl_xor_sync(0xffffffffu, a.z2, o), __shfl_xor_sync(0xffffffffu, a.v, o), __shfl_xor_sync(0xffffffffu, a.id, o)};
    ds_race_join(a, b);
  }
}
struct DsRacePart {
  float m, s, s2;  // the largest value (logit x inv_t), the sums of exp(value - m) and of its square
  int top;
  DsRace r;
};
// a block's 64 ids. Grid ceil(V / 64), block 256
extern "C" __global__ void ds_race_blocks(const float *logits, const __nv_bfloat16 *mh, const __nv_bfloat16 *me, const int *prev, const int *ids, float inv_t, uint64_t key,
                                          DsRacePart *part, int V) {
  pdl_entry();
  __shared__ DsRacePart sh[8];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, b0 = blockIdx.x * 64 + warp * 8;
  const __nv_bfloat16 *e = me + (size_t)*prev * 256 + lane * 8;
  float ev[8], v[8];
#pragma unroll
  for (int i = 0; i < 8; i++) ev[i] = __bfloat162float(e[i]);
#pragma unroll
  for (int n = 0; n < 8; n++) {
    float s = 0.f;
    if (b0 + n < V) {
      const uint4 w = *(const uint4 *)(mh + (size_t)(b0 + n) * 256 + lane * 8);
      const unsigned x[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int i = 0; i < 4; i++) s += __uint_as_float(x[i] << 16) * ev[2 * i] + __uint_as_float(x[i] & 0xffff0000u) * ev[2 * i + 1];
      if (lane == 0) s += logits[b0 + n];
    } else {
      s = -INFINITY;
    }
    v[n] = s;
  }
  DsRacePart p = {-INFINITY, 0.f, 0.f, b0};
#pragma unroll
  for (int n = 0; n < 8; n++) {
#pragma unroll
    for (int i = 16; i; i >>= 1) v[n] += __shfl_xor_sync(0xffffffffu, v[n], i);
    v[n] *= inv_t;
    if (v[n] > p.m) p.m = v[n], p.top = b0 + n;
  }
#pragma unroll
  for (int n = 0; n < 8; n++) {
    const float x = expf(v[n] - p.m);
    p.s += x, p.s2 += x * x;
  }
  // (every lane has all eight values: lanes 0-7 take one each)
  const int n = lane & 7, id = b0 + n;
  p.r = {-INFINITY, -INFINITY, -INFINITY, id};
  if (id < V) p.r.v = v[n], p.r.z = DS_RACE_PULL * v[n] + race_noise(key, ids[id]);
  ds_race_warp<8>(p.r);
  if (lane == 0) sh[warp] = p;
  __syncthreads();
  if (threadIdx.x) return;
  p = sh[0];
#pragma unroll
  for (int i = 1; i < 8; i++) {
    const DsRacePart &q = sh[i];
    const float m = max(p.m, q.m), a = expf(p.m - m), b = expf(q.m - m);
    p.s = p.s * a + (q.m > -INFINITY ? q.s * b : 0.f), p.s2 = p.s2 * a * a + (q.m > -INFINITY ? q.s2 * b * b : 0.f);
    if (q.m > p.m) p.m = q.m, p.top = q.top;
    ds_race_join(p.r, q.r);
  }
  part[blockIdx.x] = p;
}
__device__ __forceinline__ float ds_odds(float p) {
  p = min(max(p, 1e-6f), 1.f - 1e-6f);
  return min(max(logf(p / (1.f - p)), -9.f), 9.f);
}
// Of the n blocks: the guess's id in the draft vocabulary to *next, to host[0] its token, to host[1] the chance that the target
// picks it: logistic in its lead t = tanh(lead / 2) and the lead, how open the place is (L), its own odds o, by `fit`: 9 numbers for
// the winner (1, t, lead, L, L t, o, o t, whether it is the likeliest too, that x t), 7 for the likeliest token where another wins.
// host[2..7]: the winner's token, its and the runner-up's level, its probability, the likeliest token's, the sum of squares.
// Grid 1, block 1024, n <= 1024
extern "C" __global__ void ds_race_pick(const DsRacePart *part, const int *ids, int n, uint64_t key, const float *fit, int *next, int *host) {
  pdl_entry();
  __shared__ DsRace sr[32];
  __shared__ float sm[32], ss[32], sq[32];
  __shared__ int sa[32];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  DsRacePart p = {-INFINITY, 0.f, 0.f, 0x7fffffff, {-INFINITY, -INFINITY, -INFINITY, 0x7fffffff}};
  if (threadIdx.x < n) p = part[threadIdx.x];
  float m = p.m;
  int top = p.top;
#define DS_BEST(om, oid) { const float o = om; const int oi = oid; if (o > m || (o == m && oi < top)) m = o, top = oi; }
#pragma unroll
  for (int i = 16; i; i >>= 1) DS_BEST(__shfl_xor_sync(0xffffffffu, m, i), __shfl_xor_sync(0xffffffffu, top, i))
  ds_race_warp<32>(p.r);
  if (lane == 0) sm[warp] = m, sa[warp] = top, sr[warp] = p.r;
  __syncthreads();
  m = sm[lane], top = sa[lane];
  DsRace r = sr[lane];
#pragma unroll
  for (int i = 16; i; i >>= 1) DS_BEST(__shfl_xor_sync(0xffffffffu, m, i), __shfl_xor_sync(0xffffffffu, top, i))
#undef DS_BEST
  ds_race_warp<32>(r);
  const float x = p.m > -INFINITY ? expf(p.m - m) : 0.f;
  float s = p.s * x, s2 = p.s2 * x * x;
#pragma unroll
  for (int i = 16; i; i >>= 1) s += __shfl_xor_sync(0xffffffffu, s, i), s2 += __shfl_xor_sync(0xffffffffu, s2, i);
  if (lane == 0) ss[warp] = s, sq[warp] = s2;
  __syncthreads();
  if (threadIdx.x) return;
  s = s2 = 0.f;
  for (int i = 0; i < 32; i++) s += ss[i], s2 += sq[i];
  s2 /= s * s;
  const float L = logf(1.001f - min(s2, 1.f)), pw = expf(r.v - m) / s, pt = 1.f / s, one = r.id == top ? 1.f : 0.f;
  float d = min(r.z - r.z2, 8.f), t = tanhf(.5f * d), o = ds_odds(pw);
  float y = fit[0] + fit[1] * t + fit[2] * d + L * (fit[3] + fit[4] * t) + o * (fit[5] + fit[6] * t) + one * (fit[7] + fit[8] * t);
  int at = r.id;
  if (r.id != top) {
    d = max(DS_RACE_PULL * m + race_noise(key, ids[top]) - r.z, -8.f), t = tanhf(.5f * d), o = ds_odds(pt);
    const float w = fit[9] + fit[10] * t + fit[11] * d + L * (fit[12] + fit[13] * t) + o * (fit[14] + fit[15] * t);
    if (w > y) y = w, at = top;
  }
  *next = at;
  float *h = (float *)host;
  host[0] = ids[at], h[1] = 1.f / (1.f + expf(-y));
  host[2] = ids[r.id], h[3] = r.z, h[4] = r.z2, h[5] = pw, h[6] = pt, h[7] = s2;
}
// how the draft vocabulary's values `val` lie around the token *at picked from them, in shares of its probability: a block's part of the
// probability of the tokens with lower ids, and of the sum of squared probabilities, to out[2 block]. Grid 8, block 1024
extern "C" __global__ void ds_below(const float *val, const int *ids, const int *at, int V, float *out) {
  pdl_entry();
  __shared__ float sl[32], sq[32];
  const int lane = threadIdx.x & 31, tok = ids[*at];
  const float m = val[*at];
  float l = 0.f, q = 0.f;
#pragma unroll 8
  for (int i = blockIdx.x * 1024 + threadIdx.x; i < V; i += 8 * 1024) {
    const float e = expf(val[i] - m);
    l += ids[i] < tok ? e : 0.f, q += e * e;
  }
#pragma unroll
  for (int i = 16; i; i >>= 1) l += __shfl_xor_sync(0xffffffffu, l, i), q += __shfl_xor_sync(0xffffffffu, q, i);
  if (lane == 0) sl[threadIdx.x >> 5] = l, sq[threadIdx.x >> 5] = q;
  __syncthreads();
  if (threadIdx.x >= 32) return;
  l = sl[lane], q = sq[lane];
#pragma unroll
  for (int i = 16; i; i >>= 1) l += __shfl_xor_sync(0xffffffffu, l, i), q += __shfl_xor_sync(0xffffffffu, q, i);
  if (lane == 0) out[2 * blockIdx.x] = l, out[2 * blockIdx.x + 1] = q;
}

// y [T][ldy] = the mean of the four streams of h [T][4][d], as bf16. Grid (ceil(d / 256), T), block 256
template <class H>
__device__ __forceinline__ void ds_mean_body(const H *h, float *y, int d, int ldy) {
  pdl_entry();
  const int i = blockIdx.x * 256 + threadIdx.x, t = blockIdx.y;
  if (i >= d) return;
  const H *r = h + (size_t)t * 4 * d + i;
  y[(size_t)t * ldy + i] = __bfloat162float(__float2bfloat16(.25f * ((float)r[0] + (float)r[d] + (float)r[2 * d] + (float)r[3 * d])));
}
extern "C" __global__ void ds_mean(const float *h, float *y, int d, int ldy) { ds_mean_body(h, y, d, ldy); }
extern "C" __global__ void ds_mean_hb(const __nv_bfloat16 *h, float *y, int d, int ldy) { ds_mean_body(h, y, d, ldy); }
