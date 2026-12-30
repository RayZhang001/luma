// Kernels on compute capability 12.0's architecture-specific tensor cores (sm_120a: block-scaled FP4), a fatbin of their
// own (build.rs): the other GPUs run luma.cu's forms.
#include <math.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include "pdl.cuh"
#include "noise.cuh"

// (2m) of an MXFP4 value (0 1 2 3 4 6 8 12, sign in bit 7: mxfp4_codes_f32's int8 codes), four a word -> E2M1 nibbles in the
// low halves of the bytes
__device__ __forceinline__ unsigned e2m1_bytes(unsigned c) {
  const unsigned sg = c & 0x80808080u, m1 = sg >> 7;              // 1 where negative
  const unsigned mag = (c ^ (m1 * 0xffu)) + m1;                   // |c| per byte (<= 12: no carry between bytes)
  const unsigned big = ((mag + 0x7b7b7b7bu) & 0x80808080u) >> 7;  // 1 where |c| > 4
  const unsigned q = (mag >> 2) & 0x03030303u;
  const unsigned lo = (mag & ~(big * 0xffu)) | ((q + big * 4u) & (big * 0xffu));
  return lo | (sg >> 4);
}
// eight codes (two words of four) -> one word of eight nibbles, element 0 lowest
__device__ __forceinline__ unsigned e2m1_pack8(unsigned a, unsigned b) {
  a = e2m1_bytes(a), b = e2m1_bytes(b);
  a = (a | a >> 4) & 0x00ff00ffu, a = (a | a >> 8) & 0xffffu;
  b = (b | b >> 4) & 0x00ff00ffu, b = (b | b >> 8) & 0xffffu;
  return a | b << 16;
}
// a block's unit u (value = 2m * u, a power of two) as the UE8M0 scale of m: 2u
__device__ __forceinline__ unsigned ue8m0(float u) { return u > 0.f ? min((__float_as_uint(u) >> 23) + 1u, 254u) : 0u; }

// d += a . b over 64 of the 128 values, blocks BID and BID + 1 of the four in the scale words
template <uint16_t BID>
__device__ __forceinline__ void mma_mxfp4(float (&d)[4], const unsigned (&a)[4], unsigned b0, unsigned b1, unsigned sa, unsigned sb) {
  asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "h"(BID), "h"((uint16_t)0), "r"(sb), "h"(BID), "h"((uint16_t)0));
}

// `n` rows of 128 MXFP4 codes + 4 units -> 16 words of nibbles and one of scales. Grid ceil(n / 16), block 256
extern "C" __global__ void mxfp4_pack(const unsigned *code, const float *unit, unsigned *q4, unsigned *qs, int n) {
  pdl_entry();
  const int i = blockIdx.x * 256 + threadIdx.x;
  if (i >= n * 16) return;
  q4[i] = e2m1_pack8(code[2 * i], code[2 * i + 1]);
  if (i % 16 == 0) {
    const float *u = unit + i / 4;
    qs[i / 16] = ue8m0(u[0]) | ue8m0(u[1]) << 8 | ue8m0(u[2]) << 16 | ue8m0(u[3]) << 24;
  }
}

// indexer_score_i8's dense scores (32 heads x 128) from mxfp4_pack's queries [T][32]: score[t][s] = sum_h w[t][h]
// relu(q[t][h] . k[s]), -inf at s >= n_vis[t]. 64 keys a block, 8 warps of 8 keys x 32 heads, `qn` queries a block one
// after the other over the staged keys. Grid (ceil(n / 64), ceil(T / qn)), block 256.
// HEAD_ORDER: the heads added in indexer_score_i8's order, through shared memory: its scores bit for bit where a head's sum
// over the four blocks fits f32's 24 bits (products of units within 2^11 of each other); a wider one may round otherwise,
// blocks 2 and 3 being added at once. Else the heads added as a tree over the warp's lanes (other last bits).
template <bool HEAD_ORDER>
__device__ __forceinline__ void score_mxfp4(const unsigned *q4, const unsigned *qs, const unsigned *kc, const float *ku, const float *w, float *score,
                                            const int *n_vis, int n, int T, int qn) {
  pdl_entry();
  __shared__ __align__(16) unsigned sk[64][18];  // 16 words of nibbles, the scales, a pad: conflict-free fragment loads
  __shared__ float sd[HEAD_ORDER ? 32 : 1][65];
  const int s0 = blockIdx.x * 64, tb = blockIdx.y * qn, te = min(T, tb + qn);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  int nv = 0;
  for (int t = tb; t < te; t++) nv = max(nv, n_vis[t]);
  if (s0 >= nv) {
    for (int t = tb + (tid >> 6); t < te; t += 4)
      if (s0 + (tid & 63) < n) score[(size_t)t * n + s0 + (tid & 63)] = -INFINITY;
    return;
  }
  for (int i = tid; i < 64 * 8; i += 256) {
    const int r = i >> 3, c = i & 7, s = s0 + r;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (s < nv) v = *(const uint4 *)(kc + (size_t)s * 32 + c * 4);
    sk[r][2 * c] = e2m1_pack8(v.x, v.y);
    sk[r][2 * c + 1] = e2m1_pack8(v.z, v.w);
  }
  if (tid < 64) {
    const int s = s0 + tid;
    unsigned b = 0;
    if (s < nv) {
      const float4 u = *(const float4 *)(ku + (size_t)s * 4);
      b = ue8m0(u.x) | ue8m0(u.y) << 8 | ue8m0(u.z) << 16 | ue8m0(u.w) << 24;
    }
    sk[tid][16] = b;
  }
  __syncthreads();
  const int kr = warp * 8 + g, col = warp * 8 + 2 * t4;
  const unsigned b0 = sk[kr][t4], b1 = sk[kr][4 + t4], b2 = sk[kr][8 + t4], b3 = sk[kr][12 + t4], sb = sk[kr][16];
  for (int t = tb; t < te; t++) {
    const float *wt = w + (size_t)t * 32;
    float e = 0.f, o = 0.f;
#pragma unroll
    for (int mh = 0; mh < 2; mh++) {
      const int h0 = mh * 16 + g, h1 = h0 + 8;
      const unsigned *r0 = q4 + ((size_t)t * 32 + h0) * 16, *r1 = r0 + 8 * 16;
      const unsigned a[4] = {r0[t4], r1[t4], r0[4 + t4], r1[4 + t4]}, c[4] = {r0[8 + t4], r1[8 + t4], r0[12 + t4], r1[12 + t4]};
      const unsigned sa = qs[(size_t)t * 32 + ((t4 & 1) ? h1 : h0)];
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      mma_mxfp4<0>(acc, a, b0, b1, sa, sb);
      mma_mxfp4<2>(acc, c, b2, b3, sa, sb);
      if (HEAD_ORDER) {
        sd[h0][col] = acc[0], sd[h0][col + 1] = acc[1], sd[h1][col] = acc[2], sd[h1][col + 1] = acc[3];
      } else {
        e += fmaxf(acc[0], 0.f) * wt[h0] + fmaxf(acc[2], 0.f) * wt[h1];
        o += fmaxf(acc[1], 0.f) * wt[h0] + fmaxf(acc[3], 0.f) * wt[h1];
      }
    }
    if (HEAD_ORDER) {
      __syncthreads();
      const int s = s0 + tid;
      if (tid < 64 && s < n) {
        float tot = -INFINITY;
        if (s < n_vis[t]) {
          tot = 0.f;
          for (int h = 0; h < 32; h++) tot += fmaxf(sd[h][tid], 0.f) * wt[h];
        }
        score[(size_t)t * n + s] = tot;
      }
      __syncthreads();
    } else {
#pragma unroll
      for (int x = 16; x >= 4; x >>= 1) e += __shfl_xor_sync(0xffffffffu, e, x), o += __shfl_xor_sync(0xffffffffu, o, x);
      if (g == 0) {
        const int s = s0 + col;
        if (s < n) score[(size_t)t * n + s] = s < n_vis[t] ? e : -INFINITY;
        if (s + 1 < n) score[(size_t)t * n + s + 1] = s + 1 < n_vis[t] ? o : -INFINITY;
      }
    }
  }
}
#define SCORE_ARGS const unsigned *q4, const unsigned *qs, const unsigned *kc, const float *ku, const float *w, float *score, const int *n_vis, int n, int T, int qn
extern "C" __global__ void __launch_bounds__(256) indexer_score_mxfp4(SCORE_ARGS) { score_mxfp4<true>(q4, qs, kc, ku, w, score, n_vis, n, T, qn); }
extern "C" __global__ void __launch_bounds__(256) indexer_score_mxfp4_tree(SCORE_ARGS) { score_mxfp4<false>(q4, qs, kc, ku, w, score, n_vis, n, T, qn); }

// ---------------------------------------------------------------- the draft model (gpumodel/dspark.rs)
// Products of a matrix, a row of k inputs (a multiple of 128) in blocks of 32 with a power-of-two scale each, with up to four
// rows of activations, each two MXFP4 columns: the values, then what those leave of them. Matrices are
//   MXFP4: k / 8 words of nibbles and k / 32 UE8M0 scale bytes;
//   2-bit: k / 16 words and k / 32 bytes. A value is +-lo or +-hi, one of four pairs of E2M1 values: bits 6-7 of the block's
//   byte name the pair, bits 0-5 + 64 are its scale. 64 values are four words; word w holds values 8w + i of the first 32 in
//   bits 0 (hi) and 3 (negative) of nibble i, those of the second 32 in bits 1 and 2.

typedef uint8_t DsScale;  // UE8M0
__device__ __forceinline__ unsigned e2m1_near(float a) { return (a > .25f) + (a > .75f) + (a > 1.25f) + (a > 1.75f) + (a > 2.5f) + (a > 3.5f) + (a > 5.f); }
__device__ __forceinline__ float e2m1_value(unsigned c) { return c < 5 ? c * .5f : c == 5 ? 3.f : c == 6 ? 4.f : 6.f; }

// a warp's 32 values -> block w of columns q / q + ldq (words) and their scales s / s + lds (bytes)
__device__ __forceinline__ void slice32(float v, unsigned *q, uint8_t *s, int ldq, int lds, int w) {
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int sl = 0; sl < 2; sl++) {
    float a = fabsf(v);
#pragma unroll
    for (int x = 16; x; x >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, x));
    const unsigned b = __float_as_uint(a * (1.f / 6.f)), e = max((b >> 23) + ((b & 0x7fffffu) != 0), 1u);
    const float sc = __uint_as_float(e << 23);
    const unsigned c = e2m1_near(fabsf(v) / sc);
    unsigned n = (c | (v < 0.f ? 8u : 0u)) << 4 * (lane & 7);
#pragma unroll
    for (int x = 4; x; x >>= 1) n |= __shfl_xor_sync(0xffffffffu, n, x);
    if ((lane & 7) == 0) q[(size_t)sl * ldq + w * 4 + (lane >> 3)] = n;
    if (lane == 0) s[(size_t)sl * lds + w] = (uint8_t)e;
    v -= copysignf(e2m1_value(c) * sc, v);
  }
}

#include "dspark.cuh"

extern __shared__ __align__(16) unsigned ds_smem[];

// columns [cols][k] (ldq words apart) and scales into shared memory: [cols][k / 8] words, then [cols][k / 128]
__device__ __forceinline__ void ds_stage(const unsigned *xq, const unsigned *xs, int cols, int k, int ldq) {
  const int W = k >> 5, S = k >> 7;
  for (int i = threadIdx.x; i < cols * W; i += blockDim.x) ((uint4 *)ds_smem)[i] = *(const uint4 *)(xq + (size_t)(i / W) * ldq + 4 * (i % W));
  for (int i = threadIdx.x; i < cols * S; i += blockDim.x) ds_smem[cols * W * 4 + i] = xs[(size_t)(i / S) * (ldq >> 4) + i % S];
  __syncthreads();
}

// a lane's share of 64 values of rows g and g + 8
struct Frag {
  unsigned a, b, c, d, s, t;
};
template <bool Q2>
__device__ __forceinline__ void frag_load(Frag &f, const unsigned *q, const unsigned *s, int R, int S, int c) {
  if (Q2) {
    f.a = q[c * 4], f.b = q[(size_t)8 * R + c * 4];
    f.s = s[c >> 1], f.t = s[8 * S + (c >> 1)];
  } else {
    f.a = q[c * 8], f.b = q[(size_t)8 * R + c * 8], f.c = q[c * 8 + 4], f.d = q[(size_t)8 * R + c * 8 + 4];
    f.s = s[(threadIdx.x & 1) * 8 * S + (c >> 1)];
  }
}
// eight values' nibbles: hi and sign bits at bits 0 and 3 of each, the pair in bits 6-7 of byte b of the scales
__device__ __forceinline__ unsigned q2_nibbles(unsigned hi, unsigned neg, unsigned s, int b) {
  const int p = ((s >> (8 * b + 6)) & 3) * 4;
  return (((0x4232u >> p) & 15u) * 0x11111111u ^ hi * ((0x3457u >> p) & 15u)) | neg;
}
template <bool Q2, uint16_t BID>
__device__ __forceinline__ void frag_mma(float (&acc)[4], const Frag &f, unsigned b0, unsigned b1, unsigned sb) {
  if (Q2) {
    const unsigned L = 0x11111111u, H = 0x88888888u;
    const unsigned a[4] = {q2_nibbles(f.a & L, f.a & H, f.s, BID), q2_nibbles(f.b & L, f.b & H, f.t, BID), q2_nibbles(f.a >> 1 & L, f.a << 1 & H, f.s, BID + 1),
                           q2_nibbles(f.b >> 1 & L, f.b << 1 & H, f.t, BID + 1)};
    mma_mxfp4<BID>(acc, a, b0, b1, (((threadIdx.x & 1) ? f.t : f.s) & 0x3f3f3f3fu) + 0x40404040u, sb);
  } else {
    const unsigned a[4] = {f.a, f.b, f.c, f.d};
    mma_mxfp4<BID>(acc, a, b0, b1, f.s, sb);
  }
}

// acc += 16 rows of W (wq / ws at the first) x the staged columns, this warp's share of the k / 64 chunks. A lane holds rows
// g and g + 8 (g = lane / 4) by columns 2 t4 and 2 t4 + 1; columns past the staged ones repeat the last
template <bool Q2>
__device__ __forceinline__ void ds_dot(float (&acc)[4], const unsigned *wq, const unsigned *ws, int cols, int k, int c0) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3, W = k >> 3, R = Q2 ? k >> 4 : W, S = k >> 7, C = k >> 6;
  const int col = min(g, cols - 1);
  const unsigned *q = wq + (size_t)g * R + t4, *s = ws + (size_t)g * S;
  const unsigned *bq = ds_smem + col * W + t4, *bs = ds_smem + cols * W + col * S;
  if (c0 >= C) return;
  Frag n;
  frag_load<Q2>(n, q, s, R, S, c0);
  for (int c = c0; c < C; c += 8) {
    const Frag f = n;
    if (c + 8 < C) frag_load<Q2>(n, q, s, R, S, c + 8);
    if (c & 1)
      frag_mma<Q2, 2>(acc, f, bq[c * 8], bq[c * 8 + 4], bs[c >> 1]);
    else
      frag_mma<Q2, 0>(acc, f, bq[c * 8], bq[c * 8 + 4], bs[c >> 1]);
  }
}

// y [T][ldy] = W [rows][k] x, W MXFP4. K > k: W is K / k groups of rows, each on its own k of the K inputs. Grid
// ceil(rows / 16), block 256
extern "C" __global__ void __launch_bounds__(256) ds_gemv(const unsigned *wq, const unsigned *ws, const unsigned *xq, const unsigned *xs, float *y, int rows, int k, int T, int K, int ldy) {
  pdl_entry();
  __shared__ float red[8][64];
  const int r0 = blockIdx.x * 16, grp = K > k ? r0 / (rows / (K / k)) : 0, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  ds_stage(xq + (size_t)grp * (k >> 3), xs + (size_t)grp * (k >> 7), 2 * T, k, K >> 3);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  ds_dot<false>(acc, wq + (size_t)r0 * (k >> 3), ws + (size_t)r0 * (k >> 7), 2 * T, k, warp);
  red[warp][lane] = acc[0] + acc[1], red[warp][32 + lane] = acc[2] + acc[3];
  __syncthreads();
  if (threadIdx.x < 64) {
    const int row = r0 + (threadIdx.x >> 2), t = threadIdx.x & 3;
    if (t < T && row < rows) {
      float v = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) v += red[i][threadIdx.x];
      y[(size_t)t * ldy + row] = v;
    }
  }
}

// Deduplicated ds_gate_up: reads each unique expert once across all T <= 4 tokens (reusing m16n8k64 N=8 columns).
// Grid (ceil(rows / 16), 3 * T, 1), block 256.
extern "C" __global__ void __launch_bounds__(256) ds_gate_up_dedup(const unsigned *eq, const unsigned *es, const int *sel, const unsigned *xq, const unsigned *xs, float *gu, int rows, int k, int T) {
  pdl_entry();
  __shared__ float red[8][64];
  const int r0 = blockIdx.x * 16, u = blockIdx.y;
  const int slot = sel[12 + u];
  if (slot < 0) return;
  const int mask = sel[24 + u], warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  ds_stage(xq, xs, 2 * T, k, k >> 3);
  const size_t at = (size_t)slot * rows + r0;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  ds_dot<true>(acc, eq + at * (k >> 4), es + at * (k >> 7), 2 * T, k, warp);
  red[warp][lane] = acc[0] + acc[1], red[warp][32 + lane] = acc[2] + acc[3];
  __syncthreads();
  if (threadIdx.x < 64) {
    const int row = r0 + (threadIdx.x >> 2), t = threadIdx.x & 3;
    if (t < T && row < rows) {
      const int m = (mask >> (t * 3)) & 7;
      if (m) {
        float v = 0.f;
#pragma unroll
        for (int i = 0; i < 8; i++) v += red[i][threadIdx.x];
#pragma unroll
        for (int j = 0; j < 3; j++)
          if (m & (1 << j)) gu[((size_t)t * 4 + j) * rows + row] = v;
      }
    }
  }
}

// Deduplicated ds_down: reads each unique expert once across all picks that selected it, writing per-pick part [3*T][d].
// Grid (ceil(d / 16), 3 * T, 1), block 256.
extern "C" __global__ void __launch_bounds__(256) ds_down_dedup(const unsigned *eq, const unsigned *es, const int *sel, const unsigned *hq, const unsigned *hs, float *part, int d, int k, int T) {
  pdl_entry();
  __shared__ float red[8][64];
  const int r0 = blockIdx.x * 16, u = blockIdx.y;
  const int slot = sel[12 + u];
  if (slot < 0) return;
  const int mask = sel[24 + u], warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int picks[4], m = 0;
#pragma unroll
  for (int p = 0; p < 12; p++)
    if (p < 3 * T && (mask & (1 << p))) picks[m++] = p;
  const int W = k >> 5, S = k >> 7;
  for (int i = threadIdx.x; i < 2 * m * W; i += 256) {
    const int col = i / W, c = col >> 1, sl = col & 1, w = i % W;
    ((uint4 *)ds_smem)[i] = *(const uint4 *)(hq + ((size_t)picks[c] * 2 + sl) * (k >> 3) + 4 * w);
  }
  for (int i = threadIdx.x; i < 2 * m * S; i += 256) {
    const int col = i / S, c = col >> 1, sl = col & 1, s_i = i % S;
    ds_smem[2 * m * W * 4 + i] = hs[((size_t)picks[c] * 2 + sl) * S + s_i];
  }
  __syncthreads();
  const size_t at = (size_t)slot * d + r0;
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  ds_dot<true>(acc, eq + at * (k >> 4), es + at * (k >> 7), 2 * m, k, warp);
  red[warp][lane] = acc[0] + acc[1], red[warp][32 + lane] = acc[2] + acc[3];
  __syncthreads();
  if (threadIdx.x < 64) {
    const int row = r0 + (threadIdx.x >> 2), c = threadIdx.x & 3;
    if (c < m && row < d) {
      float v = 0.f;
#pragma unroll
      for (int i = 0; i < 8; i++) v += red[i][threadIdx.x];
      part[(size_t)picks[c] * d + row] = v;
    }
  }
}

// gu [T][4][rows]: the picks' gate and up rows (2-bit) x their token's columns, the fourth the shared expert's (ds_gemv).
// Grid (ceil(rows / 16), T, 3), block 256
extern "C" __global__ void __launch_bounds__(256) ds_gate_up(const unsigned *eq, const unsigned *es, const int *sel, const unsigned *xq, const unsigned *xs, float *gu, int rows, int k) {
  pdl_entry();
  __shared__ float red[8][16];
  const int r0 = blockIdx.x * 16, t = blockIdx.y, j = blockIdx.z, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const size_t at = (size_t)sel[t * 3 + j] * rows + r0;
  ds_stage(xq + (size_t)t * 2 * (k >> 3), xs + (size_t)t * 2 * (k >> 7), 2, k, k >> 3);
  float acc[4] = {0.f, 0.f, 0.f, 0.f};
  ds_dot<true>(acc, eq + at * (k >> 4), es + at * (k >> 7), 2, k, warp);
  if ((lane & 3) == 0) red[warp][lane >> 2] = acc[0] + acc[1], red[warp][8 + (lane >> 2)] = acc[2] + acc[3];
  __syncthreads();
  if (threadIdx.x < 16 && r0 + threadIdx.x < rows) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) v += red[i][threadIdx.x];
    gu[((size_t)t * 4 + j) * rows + r0 + threadIdx.x] = v;
  }
}

// y [T][d] += the sum of a token's three picks' down products (2-bit). Grid (ceil(d / 16), T), block 256
extern "C" __global__ void __launch_bounds__(256) ds_down(const unsigned *eq, const unsigned *es, const int *sel, const unsigned *hq, const unsigned *hs, float *y, int d, int k) {
  pdl_entry();
  __shared__ float red[8][16];
  const int r0 = blockIdx.x * 16, t = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3;
  ds_stage(hq + (size_t)t * 6 * (k >> 3), hs + (size_t)t * 6 * (k >> 7), 6, k, k >> 3);
  float v0 = 0.f, v1 = 0.f;
#pragma unroll 1
  for (int j = 0; j < 3; j++) {
    // (columns 2j, 2j + 1 are pick j's: lanes t4 = j)
    const size_t at = (size_t)sel[t * 3 + j] * d + r0;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    ds_dot<true>(acc, eq + at * (k >> 4), es + at * (k >> 7), 6, k, warp);
    if (t4 == j) v0 = acc[0] + acc[1], v1 = acc[2] + acc[3];
  }
#pragma unroll
  for (int i = 1; i < 4; i <<= 1) v0 += __shfl_xor_sync(0xffffffffu, v0, i), v1 += __shfl_xor_sync(0xffffffffu, v1, i);
  if (t4 == 0) red[warp][g] = v0, red[warp][8 + g] = v1;
  __syncthreads();
  if (threadIdx.x < 16 && r0 + threadIdx.x < d) {
    float v = 0.f;
#pragma unroll
    for (int i = 0; i < 8; i++) v += red[i][threadIdx.x];
    y[(size_t)t * d + r0 + threadIdx.x] += v;
  }
}
