// Fused elementwise kernels for the MiniMax-H3 DiT block (FP32 maths, FP16 outputs for the tensor cores).
// Each reports the largest |value| it converted, so the caller can detect FP16 overflow and take the rescaled path.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
constexpr int MAXSEG = 64;
struct Segs { int n; int end[MAXSEG]; int row[MAXSEG]; };
__device__ __forceinline__ int seg_row(const Segs& s, int r) { int i = 0; while (i < s.n - 1 && r >= s.end[i]) i++; return s.row[i]; }
__device__ __forceinline__ void fmaxa(float* p, float v) { atomicMax((unsigned int*)p, __float_as_uint(v)); }  // v >= 0
constexpr int NT = 256;
__device__ __forceinline__ float reduce_sum(float v, float* sh) {   // block-wide sum, NT threads
  const int t = threadIdx.x; sh[t] = v;
  for (int h = NT / 2; h > 0; h >>= 1) { __syncthreads(); if (t < h) sh[t] += sh[t + h]; }
  __syncthreads(); return sh[0];
}
__device__ __forceinline__ float reduce_max(float v, float* sh) {
  const int t = threadIdx.x; sh[t] = v;
  for (int h = NT / 2; h > 0; h >>= 1) { __syncthreads(); if (t < h) sh[t] = fmaxf(sh[t], sh[t + h]); }
  __syncthreads(); return sh[0];
}
// out = rms_norm(x) * w * (1 + scale[row]) + shift[row]
__global__ void norm_mod(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ shift, const float* __restrict__ scale,
                         half* __restrict__ out, float* amax, int N, int C, float eps, Segs s) {
  __shared__ float sh[NT];
  const int r = blockIdx.x, t = threadIdx.x; const float* xr = x + (int64_t)r * C;
  float a = 0; for (int c = t; c < C; c += NT) a += xr[c] * xr[c];
  const float n = 1.f / sqrtf(reduce_sum(a, sh) / C + eps);
  const int m = seg_row(s, r); const float* sc = scale + (int64_t)m * C; const float* sf = shift + (int64_t)m * C;
  float mx = 0; half* o = out + (int64_t)r * C;
  for (int c = t; c < C; c += NT) { const float v = xr[c] * n * w[c] * (1.f + sc[c]) + sf[c]; mx = fmaxf(mx, fabsf(v)); o[c] = __float2half_rn(v); }
  mx = reduce_max(mx, sh); if (t == 0) fmaxa(amax, mx);
}
// x += (y * ys + bias) * gate[row]
__global__ void gate_add(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ bias, const float* __restrict__ gate, float ys, int N, int C, Segs s) {
  const int r = blockIdx.x; const float* g = gate + (int64_t)seg_row(s, r) * C; float* xr = x + (int64_t)r * C; const float* yr = y + (int64_t)r * C;
  for (int c = threadIdx.x; c < C; c += NT) xr[c] = fmaf(yr[c] * ys + (bias ? bias[c] : 0.f), g[c], xr[c]);
}
// h = silu(g + bg) * (u + bu), [N, 2F] -> [N, F]
__global__ void swiglu(const float* __restrict__ in, const float* __restrict__ bias, half* __restrict__ out, float* amax, int N, int F) {
  __shared__ float sh[NT];
  const int r = blockIdx.x; const float* g = in + (int64_t)r * 2 * F; const float* u = g + F; half* o = out + (int64_t)r * F; float mx = 0;
  for (int c = threadIdx.x; c < F; c += NT) {
    float a = g[c], b = u[c]; if (bias) { a += bias[c]; b += bias[F + c]; }
    const float v = a / (1.f + expf(-a)) * b; mx = fmaxf(mx, fabsf(v)); o[c] = __float2half_rn(v);
  }
  mx = reduce_max(mx, sh); if (threadIdx.x == 0) fmaxa(amax, mx);
}
struct Qkv {
  const float *in, *bias, *qw, *kw, *rope; half *q, *k, *v; float *qn, *kmax, *vmax;
  int64_t row_len, part, head;     // floats: input row, q->k->v distance, head->head distance
  int S, H, half_rot; float eps;   // S rows per batch
};
// qkv FP32 -> q,k (rms norm + partial split-half rope), v : FP16 [B, H, S, D]; per-row |q| and per-head max |k|
template <int D>
__global__ void qkv_split(Qkv a) {
  __shared__ float sq[2][D], sr[2][D];
  const int S = a.S, H = a.H, half_rot = a.half_rot;
  const int r = blockIdx.x, b = r / S, rr = r % S, h = blockIdx.y, t = threadIdx.x % D, w = threadIdx.x / D;    // D threads for q, D for k
  const int64_t c = w * a.part + h * a.head + t; const float* row = a.in + (int64_t)r * a.row_len; const float* wt = w ? a.kw : a.qw;
  float x = row[c]; if (a.bias) x += a.bias[c];
  sr[w][t] = x * x;
  for (int s = D / 2; s > 0; s >>= 1) { __syncthreads(); if (t < s) sr[w][t] += sr[w][t + s]; }
  __syncthreads();
  x = x / sqrtf(sr[w][0] / D + a.eps); if (wt) x *= wt[t];
  sq[w][t] = x; __syncthreads();
  if (a.rope && t < 2 * half_rot) {
    const int i = t % half_rot; const float* f = a.rope + ((int64_t)rr * half_rot + i) * 4;   // [[c,-s],[s,c]]
    const float p = sq[w][i], q = sq[w][i + half_rot];
    x = t < half_rot ? f[0] * p + f[1] * q : f[2] * p + f[3] * q;
  }
  const int64_t bh = (int64_t)b * H + h, o = (bh * S + rr) * D + t; (w ? a.k : a.q)[o] = __float2half_rn(x);
  float mv = 0;
  if (!w) { const int64_t cv = 2 * a.part + h * a.head + t; float v = row[cv]; if (a.bias) v += a.bias[cv]; a.v[o] = __float2half_rn(v); mv = fabsf(v); }
  __syncthreads();
  sr[w][t] = x * x; sq[w][t] = mv; __syncthreads();
  for (int s = D / 2; s > 0; s >>= 1) { if (t < s) { sr[w][t] += sr[w][t + s]; sq[w][t] = fmaxf(sq[w][t], sq[w][t + s]); } __syncthreads(); }
  if (t == 0) { const float n = sqrtf(sr[w][0]); if (w) fmaxa(a.kmax + bh, n); else { a.qn[bh * S + rr] = n; fmaxa(a.vmax, sq[0][0]); } }
}
__global__ void row_offsets(float* m, const float* kmax, int S, int64_t n, float scale, float head) {
  for (int64_t i = blockIdx.x * (int64_t)NT + threadIdx.x; i < n; i += (int64_t)gridDim.x * NT) m[i] = m[i] * kmax[i / S] * scale - head;
}
static Segs mk(int n, const int* end, const int* row) { Segs s; s.n = n; for (int i = 0; i < n; i++) { s.end[i] = end[i]; s.row[i] = row[i]; } return s; }
extern "C" {
int h3_norm_mod(const float* x, const float* w, const float* shift, const float* scale, void* out, float* amax, int N, int C, float eps, int ns, const int* end, const int* row, void* st) {
  if (ns > MAXSEG) return -1; norm_mod<<<N, NT, 0, (cudaStream_t)st>>>(x, w, shift, scale, (half*)out, amax, N, C, eps, mk(ns, end, row)); return cudaGetLastError(); }
int h3_gate(float* x, const float* y, const float* bias, const float* gate, float ys, int N, int C, int ns, const int* end, const int* row, void* st) {
  if (ns > MAXSEG) return -1; gate_add<<<N, NT, 0, (cudaStream_t)st>>>(x, y, bias, gate, ys, N, C, mk(ns, end, row)); return cudaGetLastError(); }
int h3_swiglu(const float* in, const float* bias, void* out, float* amax, int N, int F, void* st) { swiglu<<<N, NT, 0, (cudaStream_t)st>>>(in, bias, (half*)out, amax, N, F); return cudaGetLastError(); }
int h3_qkv(const float* in, const float* bias, const float* qw, const float* kw, const float* rope, int half_rot, void* q, void* k, void* v, float* m, float* kmax, float* vmax,
           int64_t row_len, int64_t part, int64_t head_step, int B, int S, int H, int D, float eps, float scale, float head, void* st) {
  Qkv a{in, bias, qw, kw, rope, (half*)q, (half*)k, (half*)v, m, kmax, vmax, row_len, part, head_step, S, H, half_rot, eps};
  if (D == 128) qkv_split<128><<<dim3(B * S, H), 256, 0, (cudaStream_t)st>>>(a);
  else if (D == 64) qkv_split<64><<<dim3(B * S, H), 128, 0, (cudaStream_t)st>>>(a);
  else return -1;
  row_offsets<<<1024, NT, 0, (cudaStream_t)st>>>(m, kmax, S, (int64_t)B * S * H, scale, head); return cudaGetLastError(); }
}
