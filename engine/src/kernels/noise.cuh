// noise.rs on the GPU: sampling as a race. The noise of a token is -ln E, E exponential, from a hash of the row's key and the
// token's id; the largest logit / T + noise is a draw from the softmax. The bits are noise.rs's.
#pragma once
#include <stdint.h>

__device__ __forceinline__ float race_noise(uint64_t key, int id) {
  uint64_t z = key + (uint64_t)(id + 1) * 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  const float u = fminf((float)(z | 1u) * 0x1p-64f, 0x1.fffffep-1f);
  return -logf(-log1pf(-u));
}
