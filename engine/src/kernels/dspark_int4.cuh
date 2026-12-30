// The draft model's matrix products (gpumodel/dspark.rs) without FP4 tensor cores: integers on the 4-bit tensor cores every GPU
// since compute capability 8.0 has. The weights are sm120a.cu's; the activations are integers of 8 bits with a scale a block of 32.
#pragma once

// What a block of 32 activations keeps beside its nibbles: the products' first accumulator for it, and its scale
struct DsScale {
  int first;
  float scale;
};

// Accumulators start at the bits of 1.5 x 2^23: as a float they are that plus the integer added since (below 2^22 in magnitude)
#define DS_FIRST 0x4b400000
#define DS_ZERO 12582912.f

// Two columns of signed digits: value = (low + 16 high) x 2 scale, both digits in -8 .. 7
__device__ __forceinline__ void slice32(float v, unsigned *q, DsScale *s, int ldq, int lds, int w) {
  const int lane = threadIdx.x & 31;
  float a = fabsf(v);
#pragma unroll
  for (int x = 16; x; x >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, x));
  a = fmaxf(a, 1e-30f);
  const int n = __float2int_rn(v * (119.f / a)), digit[2] = {((n + 8) & 15) - 8, (n + 8) >> 4};
#pragma unroll
  for (int sl = 0; sl < 2; sl++) {
    unsigned word = (digit[sl] & 15u) << 4 * (lane & 7);
    int sum = digit[sl];
#pragma unroll
    for (int x = 4; x; x >>= 1) word |= __shfl_xor_sync(0xffffffffu, word, x);
#pragma unroll
    for (int x = 16; x; x >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, x);
    if ((lane & 7) == 0) q[(size_t)sl * ldq + w * 4 + (lane >> 3)] = word;
    // (MXFP4 weights are two terms, each 8 above its value: e2m1_terms)
    if (lane == 0) s[(size_t)sl * lds + w] = {DS_FIRST - 16 * sum, a * (.5f / 119.f)};
  }
}

#include "dspark.cuh"

#define DS_L 0x11111111u
// Eight E2M1 nibbles, twice their values (0 1 2 3 4 6 8 12, a sign) as the sum of two terms, each a nibble 8 above its value: the
// code itself, and what the value is beyond it (0 0 0 0 0 1 2 5)
__device__ __forceinline__ void e2m1_terms(unsigned n, unsigned &code, unsigned &more) {
  const unsigned neg = (n >> 3) & DS_L, b0 = (n >> 2) & n & DS_L, b1 = (n >> 1) & n & 2 * DS_L;
  code = (n ^ 8 * DS_L ^ neg * 7) + neg;
  more = ((b0 + b1 + (b0 << 1 & b1)) ^ 8 * DS_L ^ neg * 15) + neg;
}
// Eight 2-bit values, +-lo or +-hi (`hi`, `neg`: a bit a nibble), as two signed terms: +-lo and +-(hi - lo) or 0. `pair`: DS_PAIRS'
// 16 bits, from the lowest nibble the power of two that is left out, lo, hi - lo, and the latter ^ its negative
#define DS_PAIRS 0xc212e311e530c211ull  // twice (1, 3) (1.5, 4) (1, 4) (2, 6)
__device__ __forceinline__ void q2_terms(unsigned hi, unsigned neg, unsigned pair, unsigned &code, unsigned &more) {
  code = (pair >> 4 & 15) * DS_L ^ neg * 14;
  more = hi * (pair >> 8 & 15) ^ (hi & neg) * (pair >> 12);
}

// d += a . b: rows g and g + 8 of 64 nibbles (U4: unsigned) x columns 2 t4 and 2 t4 + 1 of signed ones
template <bool U4>
__device__ __forceinline__ void mma_i4(int (&d)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b) {
#define DS_MMA(type)                                                                                                                  \
  asm("mma.sync.aligned.m16n8k64.row.col.s32." type ".s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%8}, {%0,%1,%2,%3};"                   \
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b))
  if (U4)
    DS_MMA("u4");
  else
    DS_MMA("s4");
#undef DS_MMA
}

// A lane's share of a product of 16 rows of W (wq / ws at the first; MXFP4, Q2: 2-bit) with up to four rows of activations:
// sum[i] += row g + 8 i (g = lane / 4) x row t4 (= lane % 4), over the warp's share of the blocks. A product is one block of
// weights: its first term in the tensor core's first 32 inputs, its second in the others, the block's activations in both.
// x: the words of the lane's column (g: low digits of activation row g / 2, or its high ones); xs: row t4's scales, its high
// digits' `lds` behind the low ones'
template <bool Q2>
__device__ __forceinline__ void ds_dot(float (&sum)[2], const unsigned *wq, const unsigned *ws, const unsigned *x, const DsScale *xs, int lds, int k) {
  const int lane = threadIdx.x & 31, g = lane >> 2, t4 = lane & 3, R = Q2 ? k >> 4 : k >> 3, S = k >> 7, C = k >> 6;
  const unsigned *q[2] = {wq + (size_t)g * R + t4, wq + (size_t)(g + 8) * R + t4}, *s[2] = {ws + (size_t)g * S, ws + (size_t)(g + 8) * S};
  x += t4;
  for (int c = threadIdx.x >> 5; c < C; c += 8) {
    const unsigned sw[2] = {s[0][c >> 1] >> 16 * (c & 1), s[1][c >> 1] >> 16 * (c & 1)};
    unsigned w[2][2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
      w[i][0] = q[i][c * (Q2 ? 4 : 8)];
      if (!Q2) w[i][1] = q[i][c * 8 + 4];
    }
#pragma unroll
    for (int b = 0; b < 2; b++) {
      unsigned a[4], e[2];
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const unsigned byte = sw[i] >> 8 * b & 255u;
        if (Q2) {
          const unsigned pair = (unsigned)(DS_PAIRS >> (byte >> 6) * 16) & 0xffffu, v = w[i][0];
          q2_terms((b ? v >> 1 : v) & DS_L, (b ? v >> 2 : v >> 3) & DS_L, pair, a[i], a[2 + i]);
          e[i] = (byte & 63u) + 64u + (pair & 15u);
        } else {
          e2m1_terms(w[i][b], a[i], a[2 + i]);
          e[i] = byte;
        }
      }
      const DsScale l = xs[2 * c + b];
      const int f0 = Q2 ? DS_FIRST : l.first, f1 = Q2 ? DS_FIRST : xs[lds + 2 * c + b].first;
      int d[4] = {f0, f1, f0, f1};
      mma_i4<!Q2>(d, a[0], a[1], a[2], a[3], x[(2 * c + b) * 4]);
#pragma unroll
      for (int i = 0; i < 2; i++) {
        const float v = fmaf(__int_as_float(d[2 * i + 1]) - DS_ZERO, 16.f, __int_as_float(d[2 * i]) - DS_ZERO);
        sum[i] = fmaf(v * l.scale, __uint_as_float(e[i] << 23), sum[i]);
      }
    }
  }
}
// the eight warps' shares together: a thread below 64 gets row threadIdx.x / 4 x activation row threadIdx.x % 4
__device__ __forceinline__ float ds_reduce(const float (&sum)[2], float (&red)[8][64]) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  red[warp][lane] = sum[0], red[warp][32 + lane] = sum[1];
  __syncthreads();
  float v = 0.f;
  if (threadIdx.x < 64)
#pragma unroll
    for (int i = 0; i < 8; i++) v += red[i][threadIdx.x];
  return v;
}

// (the kernels below: as sm120a.cu's)
// y [T][ldy] = W [rows][k] x, W MXFP4. K > k: W is K / k groups of rows, each on its own k of the K inputs. Grid
// ceil(rows / 16), block 256
extern "C" __global__ void __launch_bounds__(256) ds_gemv(const unsigned *wq, const unsigned *ws, const unsigned *xq, const DsScale *xs, float *y, int rows, int k, int T, int K, int ldy) {
  pdl_entry();
  __shared__ float red[8][64];
  const int r0 = blockIdx.x * 16, grp = K > k ? r0 / (rows / (K / k)) : 0, lane = threadIdx.x & 31, t = lane & 3;
  xq += (size_t)grp * (k >> 3), xs += (size_t)grp * (k >> 5);
  const DsScale *s = xs + (size_t)min(t, T - 1) * 2 * (K >> 5);
  float sum[2] = {0.f, 0.f};
  ds_dot<false>(sum, wq + (size_t)r0 * (k >> 3), ws + (size_t)r0 * (k >> 7), xq + (size_t)min(lane >> 2, 2 * T - 1) * (K >> 3), s, K >> 5, k);
  const float v = ds_reduce(sum, red);
  const int row = r0 + (threadIdx.x >> 2);
  if (threadIdx.x < 64 && t < T && row < rows) y[(size_t)t * ldy + row] = v;
}

// Each expert of the plan (ds_route_plan) once: its gate and up rows (2-bit) x every token's columns -> gu [T][4][rows], where a
// token picked it. Grid (ceil(rows / 16), 3 T), block 256
extern "C" __global__ void __launch_bounds__(256) ds_gate_up_dedup(const unsigned *eq, const unsigned *es, const int *sel, const unsigned *xq, const DsScale *xs, float *gu, int rows, int k, int T) {
  pdl_entry();
  __shared__ float red[8][64];
  const int r0 = blockIdx.x * 16, u = blockIdx.y, slot = sel[12 + u], lane = threadIdx.x & 31, t = lane & 3;
  if (slot < 0) return;
  const size_t at = (size_t)slot * rows + r0;
  const DsScale *s = xs + (size_t)min(t, T - 1) * 2 * (k >> 5);
  float sum[2] = {0.f, 0.f};
  ds_dot<true>(sum, eq + at * (k >> 4), es + at * (k >> 7), xq + (size_t)min(lane >> 2, 2 * T - 1) * (k >> 3), s, k >> 5, k);
  const float v = ds_reduce(sum, red);
  const int row = r0 + (threadIdx.x >> 2);
  if (threadIdx.x >= 64 || t >= T || row >= rows) return;
  const int m = sel[24 + u] >> t * 3;
#pragma unroll
  for (int j = 0; j < 3; j++)
    if (m >> j & 1) gu[((size_t)t * 4 + j) * rows + row] = v;
}

// Each expert of the plan once: its down rows (2-bit) x the columns of the picks (at most four, a token each) that took it -> part
// [3 T][d]. Grid (ceil(d / 16), 3 T), block 256
extern "C" __global__ void __launch_bounds__(256, 4) ds_down_dedup(const unsigned *eq, const unsigned *es, const int *sel, const unsigned *hq, const DsScale *hs, float *part, int d, int k, int T) {
  pdl_entry();
  __shared__ float red[8][64];
  const int r0 = blockIdx.x * 16, u = blockIdx.y, slot = sel[12 + u], lane = threadIdx.x & 31;
  if (slot < 0) return;
  // the lane's column is of pick `col`, its results are pick `res`'s: the n-th that took the expert, or the last
  const int mask = sel[24 + u];
  int col = 0, res = 0;
  for (int p = 0, n = 0; p < 3 * T; p++)
    if (mask >> p & 1) {
      if (n <= lane >> 3) col = p;
      if (n <= (lane & 3)) res = p;
      n++;
    }
  const size_t at = (size_t)slot * d + r0;
  const DsScale *s = hs + (size_t)res * 2 * (k >> 5);
  float sum[2] = {0.f, 0.f};
  ds_dot<true>(sum, eq + at * (k >> 4), es + at * (k >> 7), hq + ((size_t)col * 2 + (lane >> 2 & 1)) * (k >> 3), s, k >> 5, k);
  const float v = ds_reduce(sum, red);
  const int row = r0 + (threadIdx.x >> 2);
  if (threadIdx.x < 64 && row < d) part[(size_t)res * d + row] = v;  // (lanes past the picks repeat the last)
}
