// Dense attention for Volta (sm_70) tensor cores, head dim 128 or 64, many keys.
//   out = softmax(q k^T * scale) v     FP16 in, FP32 accumulate, FP16 out
// Online softmax with lazy row offsets: a row starts from the maximum of its first keys, and its offset only moves when a
// later logit would push exp() past the FP16 range (HEAD). The check is one warp vote per tile; rescaling is rare.
#include <mma.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
using namespace nvcuda;
constexpr int WR = 32, NW = 8, BR = WR * NW, T = 16, NT = NW * 32;   // 8 warps x 32 query rows
constexpr float LOG2E = 1.4426950408889634f, HEAD = 10.5f * LOG2E;   // exp(10.5) < 65504
using Acc = wmma::fragment<wmma::accumulator, T, T, T, float>;
using FA = wmma::fragment<wmma::matrix_a, T, T, T, half, wmma::row_major>;
using FBc = wmma::fragment<wmma::matrix_b, T, T, T, half, wmma::col_major>;
using FBr = wmma::fragment<wmma::matrix_b, T, T, T, half, wmma::row_major>;

// Shared memory holds 16x16 half tiles in the order the sm_70 fragment registers want them, so that every 64-bit load of a
// warp touches all 32 banks once (a plain row-major tile with a 256 B row stride puts all rows on the same banks).
//   matrix_a (row major) and matrix_b (column major): lane <-> one line of 16 values, line index la / lb; tile = [4 parts][16 lines] x 8 B
//   matrix_b (row major): lane <-> rows (lane & 3) + 4 i, columns 4 cb .. 4 cb + 3; tile = dense [16 rows][16 columns]
using Pack = unsigned long long;
struct LaneMap {
  int la, lb, vb;
  __device__ __forceinline__ LaneMap(int l) {
    la = (l & 3) + ((l >> 2) & 1) * 8 + ((l >> 4) & 1) * 4;
    lb = (l & 3) + ((l >> 3) & 1) * 8 + ((l >> 4) & 1) * 4;
    vb = (l & 3) * 4 + ((l >> 3) & 1) * 2 + ((l >> 4) & 1);
  }
};
template <class F> __device__ __forceinline__ void load_lines(F& f, const Pack* tile, int line) {
  #pragma unroll
  for (int j = 0; j < 4; j++) *(Pack*)&f.x[4 * j] = tile[j * 16 + line];
}
template <class F> __device__ __forceinline__ void load_dense(F& f, const Pack* tile, int vb) {
  #pragma unroll
  for (int i = 0; i < 4; i++) *(Pack*)&f.x[4 * i] = tile[i * 16 + vb];
}

struct Args {
  const char *q, *k, *v; char* o;
  int64_t head_stride, row_stride;                    // bytes, shared by q/k/v
  int64_t o_head_stride, o_row_stride;
  int H, nq, nk; float scale; int64_t batch_stride, o_batch_stride;
};

template <int D, int BC>
__global__ __launch_bounds__(NT, 1) void attn_kernel(Args a) {
  constexpr int ST = BC / T, OT = D / T;
  extern __shared__ __align__(128) char sm[];
  half* sQ = (half*)sm;                     // BR x D
  half* sK = sQ + BR * D;                   // BC x D
  half* sV = sK + BC * D;                   // BC x D
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  half* sP = sV + BC * D + warp * WR * BC;  // WR x BC per warp
  const LaneMap lm(lane);
  constexpr int TW = 64;                    // 8 B words per 16x16 tile
  const int h = blockIdx.y, q0 = blockIdx.x * BR;
  const int64_t bo = blockIdx.z * a.batch_stride;
  const char* gq = a.q + bo + h * a.head_stride; const char* gk = a.k + bo + h * a.head_stride; const char* gv = a.v + bo + h * a.head_stride;
  // layout of a 16x16x16 float accumulator on sm_70: element i of a lane
  const int r0 = (lane & 1) + ((lane >> 2) & 1) * 8 + ((lane >> 4) & 1) * 4;
  const int c0 = ((lane >> 1) & 1) * 2 + ((lane >> 3) & 1) * 8;

  // Q -> shared
  for (int e = tid; e < BR * D / 8; e += NT) {
    const int r = e / (D / 8), c = e % (D / 8);
    uint4 x = make_uint4(0, 0, 0, 0);
    if (q0 + r < a.nq) x = *(const uint4*)(gq + (int64_t)(q0 + r) * a.row_stride + c * 16);
    // [D/16 k-tiles][BR/16 row tiles][4 parts][16 rows]
    Pack* p = (Pack*)sQ + ((c >> 1) * (BR / T) + (r >> 4)) * TW + (c & 1) * 32 + (r & 15);
    p[0] = ((Pack)x.y << 32) | x.x; p[16] = ((Pack)x.w << 32) | x.z;
  }
  // the 4 rows this lane sees (2 tiles x rows r0, r0 + 2): offset (log2 units) and sum of the attention weights
  float mo[4], sum[4];
  #pragma unroll
  for (int i = 0; i < 4; i++) mo[i] = sum[i] = 0.f;
  const float sc = a.scale * LOG2E;
  Acc O[2][OT];
  #pragma unroll
  for (int i = 0; i < 2; i++) for (int t = 0; t < OT; t++) wmma::fill_fragment(O[i][t], 0.f);

  constexpr int PF = BC * D / 8 / NT;       // uint4 per thread per K (or V) block
  static_assert(PF >= 1, "");
  uint4 pk[PF], pv[PF];
  auto fetch = [&](int b0) {
    #pragma unroll
    for (int i = 0; i < PF; i++) {
      const int e = tid + i * NT, r = b0 + e / (D / 8), c = e % (D / 8);
      if (r < a.nk) {
        pk[i] = *(const uint4*)(gk + (int64_t)r * a.row_stride + c * 16);
        pv[i] = *(const uint4*)(gv + (int64_t)r * a.row_stride + c * 16);
      } else { pk[i] = make_uint4(0, 0, 0, 0); pv[i] = pk[i]; }
    }
  };
  fetch(0);
  for (int b0 = 0; b0 < a.nk; b0 += BC) {
    #pragma unroll
    for (int i = 0; i < PF; i++) {
      const int e = tid + i * NT, r = e / (D / 8), c = e % (D / 8);
      Pack* p = (Pack*)sK + ((c >> 1) * ST + (r >> 4)) * TW + (c & 1) * 32 + (r & 15);
      p[0] = ((Pack)pk[i].y << 32) | pk[i].x; p[16] = ((Pack)pk[i].w << 32) | pk[i].z;
      ((uint4*)sV)[((c >> 1) * BC + r) * 2 + (c & 1)] = pv[i];      // [D/16 column tiles][BC rows][16 columns]
    }
    __syncthreads();
    if (b0 + BC < a.nk) fetch(b0 + BC);
    Acc S[2][ST];
    #pragma unroll
    for (int i = 0; i < 2; i++) for (int t = 0; t < ST; t++) wmma::fill_fragment(S[i][t], 0.f);
    #pragma unroll
    for (int k = 0; k < D; k += T) {
      FA qa[2]; FBc kb[ST];
      #pragma unroll
      for (int i = 0; i < 2; i++) load_lines(qa[i], (const Pack*)sQ + (k / T * (BR / T) + warp * 2 + i) * TW, lm.la);
      #pragma unroll
      for (int t = 0; t < ST; t++) load_lines(kb[t], (const Pack*)sK + (k / T * ST + t) * TW, lm.lb);
      #pragma unroll
      for (int i = 0; i < 2; i++) for (int t = 0; t < ST; t++) wmma::mma_sync(S[i][t], qa[i], kb[t], S[i][t]);
    }
    float top = 0.f;                        // largest unnormalised weight of this lane
    #pragma unroll
    for (int i = 0; i < 2; i++) for (int t = 0; t < ST; t++) for (int e = 0; e < 8; e++) S[i][t].x[e] *= sc;
    if (b0 > 0) {
      float d = -1e30f;
      #pragma unroll
      for (int i = 0; i < 2; i++) for (int t = 0; t < ST; t++) for (int e = 0; e < 8; e++) d = fmaxf(d, S[i][t].x[e] - mo[i * 2 + ((e >> 1) & 1)]);
      top = d;
    }
    if (b0 == 0 || __any_sync(0xffffffffu, top > HEAD)) {
      float* ws = (float*)sP;               // free until the weights are written
      #pragma unroll
      for (int ri = 0; ri < 4; ri++) {
        float x = -1e30f;
        #pragma unroll
        for (int t = 0; t < ST; t++) for (int e = 0; e < 4; e++) x = fmaxf(x, S[ri >> 1][t].x[(e & 1) + (e >> 1) * 4 + (ri & 1) * 2]);
        ws[lane * 4 + ri] = x;
      }
      __syncwarp();
      float f[4];
      #pragma unroll
      for (int ri = 0; ri < 4; ri++) {
        const int b = lane & ~10;           // lanes that differ only in bits 1 and 3 hold the same rows
        const float x = fmaxf(fmaxf(ws[b * 4 + ri], ws[(b | 2) * 4 + ri]), fmaxf(ws[(b | 8) * 4 + ri], ws[(b | 10) * 4 + ri]));
        f[ri] = 1.f;
        if (b0 == 0) mo[ri] = x;
        else if (x - mo[ri] > HEAD) { f[ri] = exp2f(mo[ri] - x); mo[ri] = x; }
        sum[ri] *= f[ri];
      }
      __syncwarp();
      if (b0 > 0) {
        #pragma unroll
        for (int i = 0; i < 2; i++) for (int t = 0; t < OT; t++) for (int e = 0; e < 8; e++) O[i][t].x[e] *= f[i * 2 + ((e >> 1) & 1)];
      }
    }
    #pragma unroll
    for (int i = 0; i < 2; i++) {
      #pragma unroll
      for (int t = 0; t < ST; t++) {
        #pragma unroll
        for (int j = 0; j < 4; j++) {       // pairs: rows r0 + 2*(j&1), cols c0 + 4*(j>>1)
          const int ri = i * 2 + (j & 1);
          float p0 = S[i][t].x[2 * j] - mo[ri], p1 = S[i][t].x[2 * j + 1] - mo[ri];
          asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(p0) : "f"(p0));
          asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(p1) : "f"(p1));
          const half2 p = __floats2half2_rn(p0, p1);
          sum[ri] += __low2float(p) + __high2float(p);   // of the rounded weights, so the rounding of a dominant one cancels
          const int c = c0 + 4 * (j >> 1);           // [ST key tiles][2 row tiles][4 parts][16 rows]
          ((half2*)sP)[((t * 2 + i) * TW + (c >> 2) * 16 + r0 + 2 * (j & 1)) * 2 + ((c >> 1) & 1)] = p;
        }
      }
    }
    __syncwarp();
    #pragma unroll
    for (int k = 0; k < BC; k += T) {
      FA pa[2];
      #pragma unroll
      for (int i = 0; i < 2; i++) load_lines(pa[i], (const Pack*)sP + (k / T * 2 + i) * TW, lm.la);
      #pragma unroll
      for (int t = 0; t < OT; t++) {
        FBr vb; load_dense(vb, (const Pack*)sV + (t * ST + k / T) * TW, lm.vb);
        #pragma unroll
        for (int i = 0; i < 2; i++) wmma::mma_sync(O[i][t], pa[i], vb, O[i][t]);
      }
    }
    __syncthreads();
  }
  // row sums: a row is spread over 4 lanes; reduce through the warp's own staging area
  const int padk = (BC - a.nk % BC) % BC;
  float* ws = (float*)sP;                   // 64 floats: [32 rows][...]
  #pragma unroll
  for (int i = 0; i < 4; i++) ws[lane * 4 + i] = sum[i];
  __syncwarp();
  // lanes sharing r0 differ only in bits 1 and 3
  #pragma unroll
  for (int i = 0; i < 4; i++) {
    const int b = lane & ~10;
    float s = ws[b * 4 + i] + ws[(b | 2) * 4 + i] + ws[(b | 8) * 4 + i] + ws[(b | 10) * 4 + i];
    float p0; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(p0) : "f"(-mo[i]));
    if (padk) s -= padk * __half2float(__float2half_rn(p0));
    sum[i] = 1.f / s;
  }
  __syncwarp();
  char* go = a.o + blockIdx.z * a.o_batch_stride + h * a.o_head_stride;
  #pragma unroll
  for (int i = 0; i < 2; i++) for (int t = 0; t < OT; t++) {
    #pragma unroll
    for (int j = 0; j < 4; j++) {
      const int r = q0 + warp * WR + i * T + r0 + 2 * (j & 1);
      const float s = sum[i * 2 + (j & 1)];
      if (r < a.nq) *(half2*)(go + (int64_t)r * a.o_row_stride + (t * T + c0 + 4 * (j >> 1)) * 2) = __floats2half2_rn(O[i][t].x[2 * j] * s, O[i][t].x[2 * j + 1] * s);
    }
  }
}

template <int D, int BC>
static int launch(const Args& a, int B, cudaStream_t st) {
  const size_t smem = (BR * D + 2 * BC * D + NW * WR * BC) * sizeof(half);
  static bool cfg = false;
  if (!cfg) { cudaError_t e = cudaFuncSetAttribute(attn_kernel<D, BC>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); if (e) return e; cfg = true; }
  attn_kernel<D, BC><<<dim3((a.nq + BR - 1) / BR, a.H, B), NT, smem, st>>>(a);
  return cudaGetLastError();
}
// strides in bytes
extern "C" int h3_attn(const void* q, const void* k, const void* v, void* o, int64_t head_stride, int64_t row_stride,
                       int64_t o_head_stride, int64_t o_row_stride, int H, int nq, int nk, float scale, int D, int B, int64_t batch_stride, int64_t o_batch_stride, void* stream) {
  Args a{(const char*)q, (const char*)k, (const char*)v, (char*)o, head_stride, row_stride, o_head_stride, o_row_stride, H, nq, nk, scale, batch_stride, o_batch_stride};
  if (D == 128) return launch<128, 32>(a, B, (cudaStream_t)stream);
  if (D == 64) return launch<64, 64>(a, B, (cudaStream_t)stream);
  return -1;
}
