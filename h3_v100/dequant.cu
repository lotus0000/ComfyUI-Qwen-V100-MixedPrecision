// GGUF Q4_K -> FP16 weights for sm_70, optionally adding an FP32 delta (merged LoRA) before the single FP16 rounding.
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <cuda_fp16.h>
constexpr int TB = 128;                       // threads per block; one thread writes 2 values of a 256-value super-block
// exact == 1 reproduces ComfyUI-GGUF's FP16 arithmetic bit for bit (every product rounded to FP16)
__global__ void dq4k(const uint8_t* __restrict__ src, half* __restrict__ dst, const float* __restrict__ delta, float ds, int64_t nblk, int exact) {
  const int64_t b = (int64_t)blockIdx.y * gridDim.x + blockIdx.x;
  __shared__ uint8_t s[144]; __shared__ float dg[8], mg[8];
  for (int64_t sb = b; sb < nblk; sb += (int64_t)gridDim.x * gridDim.y) {
    const int t = threadIdx.x;
    if (t < 36) ((uint32_t*)s)[t] = ((const uint32_t*)(src + sb * 144))[t];
    __syncthreads();
    if (t < 8) {
      const float d = __half2float(*(half*)s), dm = __half2float(*(half*)(s + 2));
      const uint8_t* q = s + 4; int sc, mn;
      if (t < 4) { sc = q[t] & 0x3F; mn = q[4 + t] & 0x3F; }
      else { const int i = t - 4; sc = (q[8 + i] & 0x0F) | ((q[i] >> 2) & 0x30); mn = (q[8 + i] >> 4) | ((q[4 + i] >> 2) & 0x30); }
      float a = d * sc, c = dm * mn;
      if (exact) { a = __half2float(__float2half_rn(a)); c = __half2float(__float2half_rn(c)); }
      dg[t] = a; mg[t] = c;
    }
    __syncthreads();
    const int i0 = t * 2, g = i0 >> 5, j = i0 & 31;
    const uint8_t* qs = s + 16 + (g >> 1) * 32; const int sh = (g & 1) * 4;
    float v0 = dg[g] * ((qs[j] >> sh) & 15), v1 = dg[g] * ((qs[j + 1] >> sh) & 15);
    if (exact) { v0 = __half2float(__float2half_rn(v0)); v1 = __half2float(__float2half_rn(v1)); }
    v0 -= mg[g]; v1 -= mg[g];
    if (exact && delta) { v0 = __half2float(__float2half_rn(v0)); v1 = __half2float(__float2half_rn(v1)); }
    if (delta) { const float2 dl = ((const float2*)(delta + sb * 256))[t]; v0 += dl.x * ds; v1 += dl.y * ds; }
    ((half2*)(dst + sb * 256))[t] = __floats2half2_rn(v0, v1);
  }
}
extern "C" int h3_dq4k(const void* src, void* dst, const float* delta, float ds, int64_t nblk, int exact, void* stream) {
  dq4k<<<dim3(80 * 16), TB, 0, (cudaStream_t)stream>>>((const uint8_t*)src, (half*)dst, delta, ds, nblk, exact);
  return cudaGetLastError();
}
