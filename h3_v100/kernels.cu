// CUDA kernels of the MiniMax-H3 fast path for Volta (sm_70). kernels.py compiles this file with NVRTC, the compiler that
// comes with PyTorch's CUDA wheels, at first use. No CUDA toolkit and no headers are needed: FP16 conversions and the tensor
// core instruction (wmma.mma, see the PTX ISA) are inline PTX.
typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef long long int64_t;
typedef unsigned long long Pack;
typedef unsigned short half;                                          // FP16 bit pattern
struct __align__(4) half2 { half lo, hi; };

__device__ __forceinline__ float h2f(half h) { float f; asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h)); return f; }
__device__ __forceinline__ half f2h(float f) { half h; asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f)); return h; }
__device__ __forceinline__ half2 f2h2(float a, float b) { half2 h; h.lo = f2h(a); h.hi = f2h(b); return h; }
__device__ __forceinline__ unsigned int float_bits(float f) { unsigned int u; asm("mov.b32 %0, %1;" : "=r"(u) : "f"(f)); return u; }
__device__ __forceinline__ bool any_in_warp(bool p) { return __any_sync(0xffffffffu, p); }

// 16x16x16 tile product, accumulated: c += a b. a is row major; b is column major (mma_col) or row major (mma_row).
struct Acc { float x[8]; };
struct Tile { unsigned int x[8]; };
#define H3_MMA(NAME, LAYOUT) \
__device__ __forceinline__ void NAME(Acc& c, const Tile& a, const Tile& b) { \
  asm volatile("wmma.mma.sync.aligned.row." LAYOUT ".m16n16k16.f32.f32 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11,%12,%13,%14,%15}, " \
      "{%16,%17,%18,%19,%20,%21,%22,%23}, {%0,%1,%2,%3,%4,%5,%6,%7};" \
      : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3]), "+f"(c.x[4]), "+f"(c.x[5]), "+f"(c.x[6]), "+f"(c.x[7]) \
      : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(a.x[4]), "r"(a.x[5]), "r"(a.x[6]), "r"(a.x[7]), \
        "r"(b.x[0]), "r"(b.x[1]), "r"(b.x[2]), "r"(b.x[3]), "r"(b.x[4]), "r"(b.x[5]), "r"(b.x[6]), "r"(b.x[7])); }
H3_MMA(mma_col, "col")
H3_MMA(mma_row, "row")
__device__ __forceinline__ void clear(Acc& a) {
  #pragma unroll
  for (int e = 0; e < 8; e++) a.x[e] = 0.f;
}

// Dense attention for Volta (sm_70) tensor cores, head dim 128 or 64, many keys.
//   out = softmax(q k^T * scale) v     FP16 in, FP32 accumulate, FP16 out
// Online softmax with lazy row offsets: a row starts from the maximum of its first keys, and its offset only moves when a
// later logit would push exp() past the FP16 range (HEAD). The check is one warp vote per tile; rescaling is rare.
constexpr int WR = 32, NW = 8, BR = WR * NW, T = 16, NT = 256;   // 8 warps x 32 query rows
constexpr float LOG2E = 1.4426950408889634f, HEAD = 10.5f * LOG2E;   // exp(10.5) < 65504

// Shared memory holds 16x16 half tiles in the order the sm_70 fragment registers want them, so that every 64-bit load of a
// warp touches all 32 banks once (a plain row-major tile with a 256 B row stride puts all rows on the same banks).
//   matrix_a (row major) and matrix_b (column major): lane <-> one line of 16 values, line index la / lb; tile = [4 parts][16 lines] x 8 B
//   matrix_b (row major): lane <-> rows (lane & 3) + 4 i, columns 4 cb .. 4 cb + 3; tile = dense [16 rows][16 columns]
struct LaneMap {
  int la, lb, vb;
  __device__ __forceinline__ LaneMap(int l) {
    la = (l & 3) + ((l >> 2) & 1) * 8 + ((l >> 4) & 1) * 4;
    lb = (l & 3) + ((l >> 3) & 1) * 8 + ((l >> 4) & 1) * 4;
    vb = (l & 3) * 4 + ((l >> 3) & 1) * 2 + ((l >> 4) & 1);
  }
};
__device__ __forceinline__ void load_lines(Tile& f, const Pack* tile, int line) {
  #pragma unroll
  for (int j = 0; j < 4; j++) { const Pack p = tile[j * 16 + line]; f.x[2 * j] = (unsigned int)p; f.x[2 * j + 1] = (unsigned int)(p >> 32); }
}
__device__ __forceinline__ void load_dense(Tile& f, const Pack* tile, int vb) {
  #pragma unroll
  for (int i = 0; i < 4; i++) { const Pack p = tile[i * 16 + vb]; f.x[2 * i] = (unsigned int)p; f.x[2 * i + 1] = (unsigned int)(p >> 32); }
}

struct Args {
  const char *q, *k, *v; char* o;
  int64_t head_stride, row_stride;                    // bytes, shared by q/k/v
  int64_t o_head_stride, o_row_stride;
  int H, nq, nk; float scale; int64_t batch_stride, o_batch_stride;
};

template <int D, int BC>
__device__ __forceinline__ void attention(const Args& a) {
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
  for (int i = 0; i < 2; i++) for (int t = 0; t < OT; t++) clear(O[i][t]);

  constexpr int PF = BC * D / 8 / NT;       // uint4 per thread per K (or V) block
  static_assert(PF >= 1, "block too small");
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
    for (int i = 0; i < 2; i++) for (int t = 0; t < ST; t++) clear(S[i][t]);
    #pragma unroll
    for (int k = 0; k < D; k += T) {
      Tile qa[2], kb[ST];
      #pragma unroll
      for (int i = 0; i < 2; i++) load_lines(qa[i], (const Pack*)sQ + (k / T * (BR / T) + warp * 2 + i) * TW, lm.la);
      #pragma unroll
      for (int t = 0; t < ST; t++) load_lines(kb[t], (const Pack*)sK + (k / T * ST + t) * TW, lm.lb);
      #pragma unroll
      for (int i = 0; i < 2; i++) for (int t = 0; t < ST; t++) mma_col(S[i][t], qa[i], kb[t]);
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
    if (b0 == 0 || any_in_warp(top > HEAD)) {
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
          const half2 p = f2h2(p0, p1);
          sum[ri] += h2f(p.lo) + h2f(p.hi);   // of the rounded weights, so the rounding of a dominant one cancels
          const int c = c0 + 4 * (j >> 1);           // [ST key tiles][2 row tiles][4 parts][16 rows]
          ((half2*)sP)[((t * 2 + i) * TW + (c >> 2) * 16 + r0 + 2 * (j & 1)) * 2 + ((c >> 1) & 1)] = p;
        }
      }
    }
    __syncwarp();
    #pragma unroll
    for (int k = 0; k < BC; k += T) {
      Tile pa[2];
      #pragma unroll
      for (int i = 0; i < 2; i++) load_lines(pa[i], (const Pack*)sP + (k / T * 2 + i) * TW, lm.la);
      #pragma unroll
      for (int t = 0; t < OT; t++) {
        Tile vb; load_dense(vb, (const Pack*)sV + (t * ST + k / T) * TW, lm.vb);
        #pragma unroll
        for (int i = 0; i < 2; i++) mma_row(O[i][t], pa[i], vb);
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
    if (padk) s -= padk * h2f(f2h(p0));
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
      if (r < a.nq) *(half2*)(go + (int64_t)r * a.o_row_stride + (t * T + c0 + 4 * (j >> 1)) * 2) = f2h2(O[i][t].x[2 * j] * s, O[i][t].x[2 * j + 1] * s);
    }
  }
}

// shared memory: (BR D + 2 BC D + NW WR BC) x 2 bytes, as in Kernels.h3_attn
extern "C" __global__ __launch_bounds__(NT, 1) void h3_attn_128(Args a) { attention<128, 32>(a); }
extern "C" __global__ __launch_bounds__(NT, 1) void h3_attn_64(Args a) { attention<64, 64>(a); }

// GGUF Q4_K -> FP16 weights for sm_70, optionally adding an FP32 delta (merged LoRA) before the single FP16 rounding.
constexpr int TB = 128;                       // threads per block; one thread writes 2 values of a 256-value super-block
// exact == 1 reproduces ComfyUI-GGUF's FP16 arithmetic bit for bit (every product rounded to FP16)
extern "C" __global__ void h3_dq4k(const uint8_t* __restrict__ src, half* __restrict__ dst, const float* __restrict__ delta, float ds, int64_t nblk, int exact) {
  const int64_t b = (int64_t)blockIdx.y * gridDim.x + blockIdx.x;
  __shared__ uint8_t s[144]; __shared__ float dg[8], mg[8];
  for (int64_t sb = b; sb < nblk; sb += (int64_t)gridDim.x * gridDim.y) {
    const int t = threadIdx.x;
    if (t < 36) ((uint32_t*)s)[t] = ((const uint32_t*)(src + sb * 144))[t];
    __syncthreads();
    if (t < 8) {
      const float d = h2f(*(half*)s), dm = h2f(*(half*)(s + 2));
      const uint8_t* q = s + 4; int sc, mn;
      if (t < 4) { sc = q[t] & 0x3F; mn = q[4 + t] & 0x3F; }
      else { const int i = t - 4; sc = (q[8 + i] & 0x0F) | ((q[i] >> 2) & 0x30); mn = (q[8 + i] >> 4) | ((q[4 + i] >> 2) & 0x30); }
      float a = d * sc, c = dm * mn;
      if (exact) { a = h2f(f2h(a)); c = h2f(f2h(c)); }
      dg[t] = a; mg[t] = c;
    }
    __syncthreads();
    const int i0 = t * 2, g = i0 >> 5, j = i0 & 31;
    const uint8_t* qs = s + 16 + (g >> 1) * 32; const int sh = (g & 1) * 4;
    float v0 = dg[g] * ((qs[j] >> sh) & 15), v1 = dg[g] * ((qs[j + 1] >> sh) & 15);
    if (exact) { v0 = h2f(f2h(v0)); v1 = h2f(f2h(v1)); }
    v0 -= mg[g]; v1 -= mg[g];
    if (exact && delta) { v0 = h2f(f2h(v0)); v1 = h2f(f2h(v1)); }
    if (delta) { const float2 dl = ((const float2*)(delta + sb * 256))[t]; v0 += dl.x * ds; v1 += dl.y * ds; }
    ((half2*)(dst + sb * 256))[t] = f2h2(v0, v1);
  }
}

// Fused elementwise kernels for the MiniMax-H3 DiT block (FP32 maths, FP16 outputs for the tensor cores).
// Each reports the largest |value| it converted, so the caller can detect FP16 overflow and take the rescaled path.
constexpr int MAXSEG = 64;
struct Segs { int n; int end[MAXSEG]; int row[MAXSEG]; };
__device__ __forceinline__ int seg_row(const Segs& s, int r) { int i = 0; while (i < s.n - 1 && r >= s.end[i]) i++; return s.row[i]; }
__device__ __forceinline__ void fmaxa(float* p, float v) { atomicMax((unsigned int*)p, float_bits(v)); }  // v >= 0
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
extern "C" __global__ void h3_norm_mod(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ shift, const float* __restrict__ scale,
                         half* __restrict__ out, float* amax, int N, int C, float eps, Segs s) {
  __shared__ float sh[NT];
  const int r = blockIdx.x, t = threadIdx.x; const float* xr = x + (int64_t)r * C;
  float a = 0; for (int c = t; c < C; c += NT) a += xr[c] * xr[c];
  const float n = 1.f / sqrtf(reduce_sum(a, sh) / C + eps);
  const int m = seg_row(s, r); const float* sc = scale + (int64_t)m * C; const float* sf = shift + (int64_t)m * C;
  float mx = 0; half* o = out + (int64_t)r * C;
  for (int c = t; c < C; c += NT) { const float v = xr[c] * n * w[c] * (1.f + sc[c]) + sf[c]; mx = fmaxf(mx, fabsf(v)); o[c] = f2h(v); }
  mx = reduce_max(mx, sh); if (t == 0) fmaxa(amax, mx);
}
// x += (y * ys + bias) * gate[row]
extern "C" __global__ void h3_gate(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ bias, const float* __restrict__ gate, float ys, int N, int C, Segs s) {
  const int r = blockIdx.x; const float* g = gate + (int64_t)seg_row(s, r) * C; float* xr = x + (int64_t)r * C; const float* yr = y + (int64_t)r * C;
  for (int c = threadIdx.x; c < C; c += NT) xr[c] = fmaf(yr[c] * ys + (bias ? bias[c] : 0.f), g[c], xr[c]);
}
// h = silu(g + bg) * (u + bu), [N, 2F] -> [N, F]
extern "C" __global__ void h3_swiglu(const float* __restrict__ in, const float* __restrict__ bias, half* __restrict__ out, float* amax, int N, int F) {
  __shared__ float sh[NT];
  const int r = blockIdx.x; const float* g = in + (int64_t)r * 2 * F; const float* u = g + F; half* o = out + (int64_t)r * F; float mx = 0;
  for (int c = threadIdx.x; c < F; c += NT) {
    float a = g[c], b = u[c]; if (bias) { a += bias[c]; b += bias[F + c]; }
    const float v = a / (1.f + expf(-a)) * b; mx = fmaxf(mx, fabsf(v)); o[c] = f2h(v);
  }
  mx = reduce_max(mx, sh); if (threadIdx.x == 0) fmaxa(amax, mx);
}
struct Qkv {
  const float *in, *bias, *qw, *kw, *rope; half *q, *k, *v; float* vmax;
  int64_t row_len, part, head;     // floats: input row, q->k->v distance, head->head distance
  int S, H, half_rot; float eps;   // S rows per batch
};
// qkv FP32 -> q,k (rms norm + partial split-half rope), v : FP16 [B, H, S, D]
template <int D>
__device__ __forceinline__ void qkv_split(const Qkv& a) {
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
  const int64_t bh = (int64_t)b * H + h, o = (bh * S + rr) * D + t; (w ? a.k : a.q)[o] = f2h(x);
  float mv = 0;
  if (!w) { const int64_t cv = 2 * a.part + h * a.head + t; float v = row[cv]; if (a.bias) v += a.bias[cv]; a.v[o] = f2h(v); mv = fabsf(v); }
  __syncthreads();
  if (w) return;
  sr[0][t] = mv;
  const int l = threadIdx.x & 31;
  for (int s = 16; s > 0; s >>= 1) { __syncwarp(); if (l < s) sr[0][t] = fmaxf(sr[0][t], sr[0][t + s]); }
  if (l == 0) fmaxa(a.vmax, sr[0][t]);
}
extern "C" __global__ void h3_qkv_128(Qkv a) { qkv_split<128>(a); }
extern "C" __global__ void h3_qkv_64(Qkv a) { qkv_split<64>(a); }
