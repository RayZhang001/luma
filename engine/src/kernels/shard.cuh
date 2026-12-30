// LUMA_SPLIT (gpumodel/shard.rs): every GPU writes its partial sum of a sublayer's output to mapped host memory and raises its
// flag; the sublayer's tail on every GPU waits for all flags, adds the sums in the GPUs' order (the same bits everywhere) and
// goes on as the unsplit tail does. One block a row: over PCIe more blocks were slower.

// GPU f's flag at flags + 16 f
__device__ __forceinline__ void split_wait(const volatile uint32_t *flags, int n, uint32_t seq) {
  if (threadIdx.x == 0) {
    for (int f = 0; f < n; f++)
      while (flags[16 * f] < seq) __nanosleep(100);
    __threadfence_system();
  }
  __syncthreads();
}

// value i of the sum of n (2 - 4) bf16 rows `stride` values apart, all asked for before the first is added
__device__ __forceinline__ float split_sum(const __nv_bfloat16 *__restrict__ y, size_t stride, int n, int i) {
  const __nv_bfloat16 z = __float2bfloat16(0.f), a = y[i], b = y[stride + i], c = n > 2 ? y[2 * stride + i] : z, d = n > 3 ? y[3 * stride + i] : z;
  return ((hv(a) + hv(b)) + hv(c)) + hv(d);
}

// dst = a (+ b) as bf16, n values (a multiple of 4) to mapped host memory, then *flag = seq. Grid 1, block 512.
extern "C" __global__ void split_publish(uint2 *__restrict__ dst, const float4 *__restrict__ a, const float4 *__restrict__ b, int n,
                                         volatile uint32_t *flag, uint32_t seq) {
  pdl_entry();
  for (int i = threadIdx.x; i < n / 4; i += blockDim.x) {
    float4 v = a[i];
    if (b) {
      const float4 u = b[i];
      v.x += u.x, v.y += u.y, v.z += u.z, v.w += u.w;
    }
    const uint32_t x = __bfloat16_as_ushort(__float2bfloat16(v.x)), y = __bfloat16_as_ushort(__float2bfloat16(v.y));
    const uint32_t z = __bfloat16_as_ushort(__float2bfloat16(v.z)), w = __bfloat16_as_ushort(__float2bfloat16(v.w));
    dst[i] = make_uint2(x | y << 16, z | w << 16);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence_system();
    *flag = seq;
  }
}

// ablate_post_pre_norm_rows on the sum of the GPUs' attention outputs, y [n][`stride`]. Grid (rows), block 1024.
extern "C" __global__ __launch_bounds__(1024) void split_attn_tail(
    const __nv_bfloat16 *__restrict__ y, int stride, const volatile uint32_t *flags, int n, uint32_t seq, float *__restrict__ h,
    const float *__restrict__ v, const float *__restrict__ mixes, const float *__restrict__ w, float *__restrict__ x,
    float *__restrict__ hx, int d, float eps) {
  pdl_entry();
  split_wait(flags, n, seq);
  y += (size_t)blockIdx.x * d;
  attn_tail_of([=](int i) { return split_sum(y, stride, n, i); }, h, v, mixes, w, x, hx, d, eps);
}

// combine_post_pre_norm_rows on the sum of the GPUs' shared and routed experts, y [n][`stride`], and the CPU's (xch, its flag).
// Grid (rows), block 1024.
extern "C" __global__ __launch_bounds__(1024) void split_moe_tail(
    const __nv_bfloat16 *__restrict__ y, int stride, const volatile uint32_t *flags, int n, uint32_t seq, const uint8_t *__restrict__ xch,
    int d, float *__restrict__ h, const float *__restrict__ mixes, const float *__restrict__ w, float *__restrict__ x, float eps,
    int round, int collapse) {
  pdl_entry();
  split_wait(flags, n, seq);
  split_wait((const volatile uint32_t *)(xch + 64), 1, seq);
  const size_t at = (size_t)blockIdx.x * d;
  const float *yc = (const float *)(xch + XCH_X + 32 * d) + at;
  y += at;
  moe_tail_of([=](int i) {
    const float c = yc[i];
    return split_sum(y, stride, n, i) + c;
  }, d, h, mixes, w, x, eps, round, collapse);
}
