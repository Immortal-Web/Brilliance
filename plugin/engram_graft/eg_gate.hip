// SPDX-License-Identifier: Apache-2.0
/* eg_gate.hip -- the graft's device kernels (gfx12, any HIP target).
 *
 * engram_graft_stage  copies what the host rows op needs out of the step's device arrays into a
 *                     host-domain buffer (the host arena is mapped; the stores cross the link):
 *                     meta[r] = { tok, pos, sequence index, KV block of pos, KV block of pos-1 }.
 * engram_graft_gate   the graft's gate on the residual, one workgroup a row:
 *                       h, v = vk[:, :n], k = vk[:, n:]                        (bf16)
 *                       hn = bf16(bf16(h * rsqrt(mean(h^2) + eps)) * bf16(w_h))
 *                       kn = bf16(bf16(k * rsqrt(mean(k^2) + eps)) * bf16(w_k))
 *                       z  = sum(hn * kn) * f32(1/sqrt(n)) + bias               (f32)
 *                       g  = max(sigmoid(z) - tau, 0)
 *                       c  = bf16(f32(alpha) * gamma * g)
 *                       h  = bf16(h + bf16(c * v))        an addend of +-0 leaves h untouched
 *                     which is Layer1EngramGraftHook's arithmetic in bf16 (eg_core.h). gp holds
 *                     { gate_bias, gamma, tau, unused } as f32. */
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "rad_abi.h"
#include "rad_plugin.h"

namespace {

__device__ __forceinline__ float b2f(uint16_t h) { return __uint_as_float((uint32_t)h << 16); }

__device__ __forceinline__ uint16_t f2b(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu)) return (uint16_t)((u >> 16) | 0x40);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ float rb(float f) { return b2f(f2b(f)); }

constexpr int kThr = 256;

__device__ float block_sum(float v, float* sh) {
    for (int o = warpSize / 2; o > 0; o >>= 1) v += __shfl_down(v, o);
    const int lane = threadIdx.x % warpSize, w = threadIdx.x / warpSize;
    __syncthreads();
    if (lane == 0) sh[w] = v;
    __syncthreads();
    float t = 0.0f;
    const int nw = (blockDim.x + warpSize - 1) / warpSize;
    if (threadIdx.x == 0) {
        for (int i = 0; i < nw; ++i) t += sh[i];
        sh[32] = t;
    }
    __syncthreads();
    return sh[32];
}

__global__ void eg_stage_kernel(const int32_t* tok, const int32_t* pos, const int32_t* cu, int n_seq,
                                const int32_t* bt, long long bt_pitch, int block_size, int M,
                                int32_t* meta) {
    const int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;
    int lo = 0, hi = n_seq - 1, s = 0;
    while (lo <= hi) {   /* the last s with cu[s] <= r */
        const int mid = (lo + hi) >> 1;
        if (cu[mid] <= r) { s = mid; lo = mid + 1; }
        else hi = mid - 1;
    }
    const int p = pos[r];
    int blk = -1, prev = -1;
    if (bt && block_size > 0) {
        const long long b0 = p / block_size;
        if (b0 >= 0 && b0 < bt_pitch) blk = bt[(long long)s * bt_pitch + b0];
        if (p > 0) {
            const long long b1 = (p - 1) / block_size;
            if (b1 < bt_pitch) prev = bt[(long long)s * bt_pitch + b1];
        }
    }
    int32_t* m = meta + (long long)r * 5;
    m[0] = tok[r];
    m[1] = p;
    m[2] = s;
    m[3] = blk;
    m[4] = prev;
}

__global__ void eg_gate_kernel(uint16_t* x, long long x_ld, const uint16_t* vk, long long vk_ld,
                               const float* w_h, const float* w_k, const float* gp, int n,
                               float alpha, float eps, float inv, float* gates) {
    __shared__ float sh[33];
    const int m = blockIdx.x;
    uint16_t* h = x + (long long)m * x_ld;
    const uint16_t* v = vk + (long long)m * vk_ld;
    const uint16_t* k = v + n;
    float sh2 = 0.0f, sk2 = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float a = b2f(h[i]), b = b2f(k[i]);
        sh2 += a * a;
        sk2 += b * b;
    }
    sh2 = block_sum(sh2, sh);
    sk2 = block_sum(sk2, sh);
    const float rh = 1.0f / __fsqrt_rn(sh2 / (float)n + eps);
    const float rk = 1.0f / __fsqrt_rn(sk2 / (float)n + eps);
    float dot = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float hn = rb(rb(b2f(h[i]) * rh) * rb(w_h[i]));
        const float kn = rb(rb(b2f(k[i]) * rk) * rb(w_k[i]));
        dot += hn * kn;
    }
    dot = block_sum(dot, sh);
    const float z = dot * inv + gp[0];   /* inv: f32(1/sqrt(n)) from the host, as torch's scalar */
    const float sig = 1.0f / (1.0f + expf(-z));   /* the accurate exp, as torch.sigmoid */
    const float g = fmaxf(sig - gp[2], 0.0f);
    const float c = rb(alpha * gp[1] * g);
    if (threadIdx.x == 0 && gates) gates[m] = g;
    if (c == 0.0f) return;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float add = rb(c * b2f(v[i]));
        if (add != 0.0f) h[i] = f2b(b2f(h[i]) + add);
    }
}

long long rows_of(const RadTensor* t) { return t->rank >= 1 ? t->shape[0] : 0; }

}  /* namespace */

extern "C" int eg_launch_stage_dev(const RadArgs* a, RadStream stream) {
    const RadTensor* tok = rad_arg_in(a, 0);
    const RadTensor* pos = rad_arg_in(a, 1);
    const RadTensor* cu = rad_arg_in(a, 2);
    const RadTensor* bt = rad_arg_in(a, 3);
    const RadTensor* meta = rad_arg_in(a, 4);
    if (!tok || !pos || !cu || !meta) return RAD_E_INVAL;
    const long long M = rows_of(meta);
    const long long S = rows_of(cu) - 1;
    if (M <= 0) return RAD_OK;
    if (S < 1) return RAD_E_SHAPE;
    long long bs = 0;
    rad_args_geti(a, "block_size", &bs);
    const long long pitch = bt ? (bt->rank == 2 ? bt->shape[1] : 0) : 0;
    eg_stage_kernel<<<dim3((unsigned)((M + 127) / 128)), dim3(128), 0, (hipStream_t)stream>>>(
        (const int32_t*)tok->data, (const int32_t*)pos->data, (const int32_t*)cu->data, (int)S,
        bt ? (const int32_t*)bt->data : nullptr, pitch, (int)bs, (int)M, (int32_t*)meta->data);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}

extern "C" int eg_launch_gate_dev(const RadArgs* a, RadStream stream) {
    const RadTensor* x = rad_arg_in(a, 0);
    const RadTensor* vk = rad_arg_in(a, 1);
    const RadTensor* wh = rad_arg_in(a, 2);
    const RadTensor* wk = rad_arg_in(a, 3);
    const RadTensor* gp = rad_arg_in(a, 4);
    const RadTensor* gates = rad_arg_in(a, 5);
    if (!x || !vk || !wh || !wk || !gp) return RAD_E_INVAL;
    long long n = 0;
    rad_args_geti(a, "n", &n);
    const long long M = rows_of(x);
    if (M <= 0) return RAD_OK;
    if (n <= 0 || x->rank != 2 || vk->rank != 2 || x->shape[1] != n || vk->shape[1] != 2 * n ||
        rows_of(vk) < M)
        return RAD_E_SHAPE;
    if (x->dtype != RAD_BF16 || vk->dtype != RAD_BF16 || wh->dtype != RAD_F32 ||
        wk->dtype != RAD_F32 || gp->dtype != RAD_F32)
        return RAD_E_DTYPE;
    const double alpha = rad_param_getf(a->p, a->n_p, "alpha", 1.0);
    const double eps = rad_param_getf(a->p, a->n_p, "eps", 1e-5);
    eg_gate_kernel<<<dim3((unsigned)M), dim3(kThr), 0, (hipStream_t)stream>>>(
        (uint16_t*)x->data, x->stride[0], (const uint16_t*)vk->data, vk->stride[0],
        (const float*)wh->data, (const float*)wk->data, (const float*)gp->data, (int)n,
        (float)alpha, (float)eps, (float)(1.0 / std::sqrt((double)n)),
        gates ? (float*)gates->data : nullptr);
    return hipGetLastError() == hipSuccess ? RAD_OK : RAD_E_DEVICE;
}
