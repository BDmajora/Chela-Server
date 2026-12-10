// SPDX-License-Identifier: MIT
#include "dsv4-hc.cuh"

#include <cstdint>
#include <type_traits>

// Fused DeepSeek-V4 hyper-connection kernels, ported from vcruz305/llama.cpp@5210c7c (dsv4-hc.cu).
// The plain-op graph spends one tiny kernel per add/div/sum_rows on 4x4 matrices; these do a whole
// Sinkhorn or a whole expansion per token (comb), a whole reduction per output element (pre) or a
// whole expansion per output element (post). The gated reduction and the identity expansion follow
// llama.cpp 2e0d86bebc.

#define CUDA_DSV4_HC_BLOCK_SIZE 256

static constexpr int DSV4_HC = 4;
static constexpr int64_t DSV4_HC_MAX_GRID_YZ = 65535;

static inline int dsv4_hc_pick_block_size(int64_t total_work) {
    // 64 is a multiple of both 32-lane (NVIDIA/RDNA) and 64-lane (CDNA/GCN) warps/waves
    // while launching enough blocks to utilize SMs on small single-token decode shapes.
    return total_work > 8192 ? 128 : 64;
}

static inline unsigned int dsv4_hc_grid_yz(int64_t n) {
    return (unsigned int) (n < DSV4_HC_MAX_GRID_YZ ? n : DSV4_HC_MAX_GRID_YZ);
}

static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (it >= n_tokens) {
        return;
    }

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

// Per-batch n_embd-major layout. Each (block.y, thread block on x) pair
// owns one batch and a slice of n_embd. The h4 specialization keeps the
// 4 weights in registers.
static __global__ void dsv4_hc_pre_h4_vec4_f32(
        const float4 * __restrict__ x,
        const char   * __restrict__ w,
        float4       * __restrict__ dst,
        const int64_t n_vec,
        const int64_t n_tokens,
        const int64_t sx1_4,
        const int64_t sx2_4,
        const int64_t nbw0,
        const int64_t nbw1,
        const int64_t sd1_4) {
    const int64_t iv0    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;

    for (int64_t b = blockIdx.y; b < n_tokens; b += gridDim.y) {
        const float4 * xb = x + b * sx2_4;
        const char   * wb = w + b * nbw1;
        float4       * db = dst + b * sd1_4;

        const float w0 = *(const float *) (wb + 0*nbw0);
        const float w1 = *(const float *) (wb + 1*nbw0);
        const float w2 = *(const float *) (wb + 2*nbw0);
        const float w3 = *(const float *) (wb + 3*nbw0);

        for (int64_t iv = iv0; iv < n_vec; iv += stride) {
            const float4 v0 = xb[0 * sx1_4 + iv];
            const float4 v1 = xb[1 * sx1_4 + iv];
            const float4 v2 = xb[2 * sx1_4 + iv];
            const float4 v3 = xb[3 * sx1_4 + iv];
            db[iv] = make_float4(
                v0.x * w0 + v1.x * w1 + v2.x * w2 + v3.x * w3,
                v0.y * w0 + v1.y * w1 + v2.y * w2 + v3.y * w3,
                v0.z * w0 + v1.z * w1 + v2.z * w2 + v3.z * w3,
                v0.w * w0 + v1.w * w1 + v2.w * w2 + v3.w * w3);
        }
    }
}

static __global__ void dsv4_hc_pre_h4_f32(
        const char * __restrict__ x,
        const char * __restrict__ w,
        float      * __restrict__ dst,
        const int64_t n_embd,
        const int64_t n_tokens,
        const int64_t nbx0,
        const int64_t nbx1,
        const int64_t nbx2,
        const int64_t nbw0,
        const int64_t nbw1,
        const int64_t nbd0,
        const int64_t nbd1) {
    const int64_t tid    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;

    for (int64_t b = blockIdx.y; b < n_tokens; b += gridDim.y) {
        const char * xb = x + b*nbx2;
        const char * wb = w + b*nbw1;
        char       * db = ((char *) dst) + b*nbd1;

        const float w0 = *(const float *) (wb + 0*nbw0);
        const float w1 = *(const float *) (wb + 1*nbw0);
        const float w2 = *(const float *) (wb + 2*nbw0);
        const float w3 = *(const float *) (wb + 3*nbw0);

        for (int64_t e = tid; e < n_embd; e += stride) {
            const char * xe = xb + e*nbx0;
            const float v = *(const float *) (xe + 0*nbx1) * w0
                          + *(const float *) (xe + 1*nbx1) * w1
                          + *(const float *) (xe + 2*nbx1) * w2
                          + *(const float *) (xe + 3*nbx1) * w3;
            *(float *) (db + e*nbd0) = v;
        }
    }
}

static __global__ void dsv4_hc_pre_f32(
        const char * __restrict__ x,
        const char * __restrict__ w,
        float      * __restrict__ dst,
        const int64_t n_embd,
        const int64_t hc,
        const int64_t n_tokens,
        const int64_t nbx0,
        const int64_t nbx1,
        const int64_t nbx2,
        const int64_t nbw0,
        const int64_t nbw1,
        const int64_t nbd0,
        const int64_t nbd1) {
    const int64_t tid    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;

    for (int64_t b = blockIdx.y; b < n_tokens; b += gridDim.y) {
        const char * xb = x + b*nbx2;
        const char * wb = w + b*nbw1;
        char       * db = ((char *) dst) + b*nbd1;

        for (int64_t e = tid; e < n_embd; e += stride) {
            const char * xe = xb + e*nbx0;
            float sum = 0.0f;
            for (int64_t h = 0; h < hc; ++h) {
                sum += *(const float *) (xe + h*nbx1) * *(const float *) (wb + h*nbw0);
            }
            *(float *) (db + e*nbd0) = sum;
        }
    }
}

// result[i, t] = scale*sum_h x[i, h, t]*sigmoid(gate[i, h, t])
template <int c_hc>
static __global__ void dsv4_hc_pre_gated_vec4_f32(
        const float4 * __restrict__ x,
        const float4 * __restrict__ gate,
        float4       * __restrict__ dst,
        int64_t n_vec,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1_4,
        int64_t sx2_4,
        int64_t sg1_4,
        int64_t sg2_4,
        int64_t sd1_4,
        float   scale) {
    const int64_t iv0    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;

    for (int64_t it = blockIdx.y; it < n_tokens; it += gridDim.y) {
        const float4 * xt = x    + it * sx2_4;
        const float4 * gt = gate + it * sg2_4;
        float4       * dt = dst  + it * sd1_4;

        for (int64_t iv = iv0; iv < n_vec; iv += stride) {
            float sum0 = 0.0f;
            float sum1 = 0.0f;
            float sum2 = 0.0f;
            float sum3 = 0.0f;
            if constexpr (c_hc > 0) {
                (void) hc;
#pragma unroll
                for (int ih = 0; ih < c_hc; ++ih) {
                    const float4 xv = xt[ih * sx1_4 + iv];
                    const float4 gv = gt[ih * sg1_4 + iv];
                    sum0 += xv.x * (1.0f / (1.0f + expf(-gv.x)));
                    sum1 += xv.y * (1.0f / (1.0f + expf(-gv.y)));
                    sum2 += xv.z * (1.0f / (1.0f + expf(-gv.z)));
                    sum3 += xv.w * (1.0f / (1.0f + expf(-gv.w)));
                }
            } else {
                for (int64_t ih = 0; ih < hc; ++ih) {
                    const float4 xv = xt[ih * sx1_4 + iv];
                    const float4 gv = gt[ih * sg1_4 + iv];
                    sum0 += xv.x * (1.0f / (1.0f + expf(-gv.x)));
                    sum1 += xv.y * (1.0f / (1.0f + expf(-gv.y)));
                    sum2 += xv.z * (1.0f / (1.0f + expf(-gv.z)));
                    sum3 += xv.w * (1.0f / (1.0f + expf(-gv.w)));
                }
            }
            dt[iv] = make_float4(scale * sum0, scale * sum1, scale * sum2, scale * sum3);
        }
    }
}

static __global__ void dsv4_hc_pre_gated_f32(
        const float * __restrict__ x,
        const float * __restrict__ gate,
        float       * __restrict__ dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sg0,
        int64_t sg1,
        int64_t sg2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    const int64_t i0_start = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride   = (int64_t) blockDim.x * gridDim.x;

    for (int64_t it = blockIdx.y; it < n_tokens; it += gridDim.y) {
        const float * xt = x    + it * sx2;
        const float * gt = gate + it * sg2;
        float       * dt = dst  + it * sd1;

        for (int64_t i0 = i0_start; i0 < n_embd; i0 += stride) {
            float sum = 0.0f;
            for (int64_t ih = 0; ih < hc; ++ih) {
                const float xv = xt[i0 * sx0 + ih * sx1];
                const float wv = 1.0f / (1.0f + expf(-gt[i0 * sg0 + ih * sg1]));
                sum += xv * wv;
            }
            dt[i0 * sd0] = scale * sum;
        }
    }
}

template <bool has_comb, int c_hc, bool fused_post_act = false>
static __global__ void dsv4_hc_post_vec4_f32(
        const float4 * x,
        const float4 * residual,
        const float  * post,
        const float  * comb,
        float4       * dst,
        int64_t n_vec,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx1_4,
        int64_t sr1_4,
        int64_t sr2_4,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd1_4,
        int64_t sd2_4,
        float   post_pre_scale  = 1.0f,
        float   post_post_scale = 1.0f) {
    const int64_t iv0    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;

    for (int64_t it = blockIdx.z; it < n_tokens; it += gridDim.z) {
        const float4 * xt = x        + it * sx1_4;
        const float4 * rt = residual + it * sr2_4;
        float4       * dt = dst      + it * sd2_4;

        for (int64_t idst = blockIdx.y; idst < hc; idst += gridDim.y) {
            float post_w = post[idst * sp0 + it * sp1];
            if constexpr (fused_post_act) {
                post_w = post_post_scale * (1.0f / (1.0f + expf(-(post_pre_scale * post_w))));
            } else {
                (void) post_pre_scale;
                (void) post_post_scale;
            }
            float4 * dtd = dt + idst * sd1_4;

            if constexpr (has_comb) {
                if constexpr (c_hc > 0) {
                    float cw[c_hc > 0 ? c_hc : 1];
#pragma unroll
                    for (int isrc = 0; isrc < c_hc; ++isrc) {
                        cw[isrc] = comb[idst * sc0 + isrc * sc1 + it * sc2];
                    }
                    for (int64_t iv = iv0; iv < n_vec; iv += stride) {
                        const float4 xv = xt[iv];
                        float sum0 = xv.x * post_w;
                        float sum1 = xv.y * post_w;
                        float sum2 = xv.z * post_w;
                        float sum3 = xv.w * post_w;
#pragma unroll
                        for (int isrc = 0; isrc < c_hc; ++isrc) {
                            const float4 rv = rt[isrc * sr1_4 + iv];
                            const float c = cw[isrc];
                            sum0 += rv.x * c;
                            sum1 += rv.y * c;
                            sum2 += rv.z * c;
                            sum3 += rv.w * c;
                        }
                        dtd[iv] = make_float4(sum0, sum1, sum2, sum3);
                    }
                } else {
                    for (int64_t iv = iv0; iv < n_vec; iv += stride) {
                        const float4 xv = xt[iv];
                        float sum0 = xv.x * post_w;
                        float sum1 = xv.y * post_w;
                        float sum2 = xv.z * post_w;
                        float sum3 = xv.w * post_w;
                        for (int64_t isrc = 0; isrc < hc; ++isrc) {
                            const float4 rv = rt[isrc * sr1_4 + iv];
                            const float c = comb[idst * sc0 + isrc * sc1 + it * sc2];
                            sum0 += rv.x * c;
                            sum1 += rv.y * c;
                            sum2 += rv.z * c;
                            sum3 += rv.w * c;
                        }
                        dtd[iv] = make_float4(sum0, sum1, sum2, sum3);
                    }
                }
            } else {
                (void) comb;
                (void) sc0;
                (void) sc1;
                (void) sc2;
                const float4 * rtd = rt + idst * sr1_4;
                for (int64_t iv = iv0; iv < n_vec; iv += stride) {
                    const float4 xv = xt[iv];
                    const float4 rv = rtd[iv];
                    dtd[iv] = make_float4(
                        xv.x * post_w + rv.x,
                        xv.y * post_w + rv.y,
                        xv.z * post_w + rv.z,
                        xv.w * post_w + rv.w);
                }
            }
        }
    }
}

template <bool has_comb, bool fused_post_act = false>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float   post_pre_scale  = 1.0f,
        float   post_post_scale = 1.0f) {
    const int64_t i0_start = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride   = (int64_t) blockDim.x * gridDim.x;

    for (int64_t it = blockIdx.z; it < n_tokens; it += gridDim.z) {
        const float * xt = x        + it * sx1;
        const float * rt = residual + it * sr2;
        float       * dt = dst      + it * sd2;

        for (int64_t idst = blockIdx.y; idst < hc; idst += gridDim.y) {
            float post_w = post[idst * sp0 + it * sp1];
            if constexpr (fused_post_act) {
                post_w = post_post_scale * (1.0f / (1.0f + expf(-(post_pre_scale * post_w))));
            } else {
                (void) post_pre_scale;
                (void) post_post_scale;
            }
            float * dtd = dt + idst * sd1;

            for (int64_t i0 = i0_start; i0 < n_embd; i0 += stride) {
                float sum = xt[i0 * sx0] * post_w;
                if constexpr (has_comb) {
                    for (int64_t isrc = 0; isrc < hc; ++isrc) {
                        sum += rt[i0 * sr0 + isrc * sr1] * comb[idst * sc0 + isrc * sc1 + it * sc2];
                    }
                } else {
                    sum += rt[i0 * sr0 + idst * sr1];
                }
                dtd[i0 * sd0] = sum;
            }
        }
    }
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    const int64_t n_tokens = mixes->ne[1];
    const float   eps      = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter   = ggml_get_op_params_i32(dst, 1);

    const dim3 block_dims(CUDA_DSV4_HC_BLOCK_SIZE, 1, 1);
    const dim3 block_nums((unsigned int) ((n_tokens + CUDA_DSV4_HC_BLOCK_SIZE - 1) / CUDA_DSV4_HC_BLOCK_SIZE), 1, 1);

    dsv4_hc_comb_f32<<<block_nums, block_dims, 0, ctx.stream()>>>(
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            mixes->nb[0] / sizeof(float), mixes->nb[1] / sizeof(float),
            scale->nb[0] / sizeof(float),
            base->nb[0] / sizeof(float),
            dst->nb[0] / sizeof(float), dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    if (n_embd <= 0 || n_tokens <= 0) {
        return;
    }

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;
    const unsigned int grid_y = dsv4_hc_grid_yz(n_tokens);

    if (gated) {
        const bool can_vec4 =
            (n_embd % 4 == 0) &&
            (x->nb[0] == sizeof(float)) &&
            (weights->nb[0] == sizeof(float)) &&
            (dst->nb[0] == sizeof(float)) &&
            (x->nb[1] % sizeof(float4) == 0) &&
            (x->nb[2] % sizeof(float4) == 0) &&
            (weights->nb[1] % sizeof(float4) == 0) &&
            (weights->nb[2] % sizeof(float4) == 0) &&
            (dst->nb[1] % sizeof(float4) == 0) &&
            (((uintptr_t) x->data & 15u) == 0) &&
            (((uintptr_t) weights->data & 15u) == 0) &&
            (((uintptr_t) dst->data & 15u) == 0);

        if (can_vec4) {
            const int64_t n_vec = n_embd / 4;
            const int block_size = dsv4_hc_pick_block_size(n_vec * n_tokens);
            const dim3 block_dims((unsigned int) block_size, 1, 1);
            const dim3 block_nums((unsigned int) ((n_vec + block_size - 1) / block_size), grid_y, 1);
            const auto launch_pre_gated_vec4 = [&](auto tag) {
                constexpr int c_hc = decltype(tag)::value;
                dsv4_hc_pre_gated_vec4_f32<c_hc><<<block_nums, block_dims, 0, ctx.stream()>>>(
                        (const float4 *) x->data, (const float4 *) weights->data, (float4 *) dst->data,
                        n_vec, hc, n_tokens,
                        (int64_t) (x->nb[1] / sizeof(float4)), (int64_t) (x->nb[2] / sizeof(float4)),
                        (int64_t) (weights->nb[1] / sizeof(float4)), (int64_t) (weights->nb[2] / sizeof(float4)),
                        (int64_t) (dst->nb[1] / sizeof(float4)),
                        scale);
            };
            if (hc == DSV4_HC) {
                launch_pre_gated_vec4(std::integral_constant<int, DSV4_HC>{});
            } else {
                launch_pre_gated_vec4(std::integral_constant<int, 0>{});
            }
            return;
        }

        const int block_size = dsv4_hc_pick_block_size(n_embd * n_tokens);
        const dim3 block_dims((unsigned int) block_size, 1, 1);
        const dim3 block_nums((unsigned int) ((n_embd + block_size - 1) / block_size), grid_y, 1);

        dsv4_hc_pre_gated_f32<<<block_nums, block_dims, 0, ctx.stream()>>>(
                (const float *) x->data, (const float *) weights->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                x->nb[0] / sizeof(float), x->nb[1] / sizeof(float), x->nb[2] / sizeof(float),
                weights->nb[0] / sizeof(float), weights->nb[1] / sizeof(float), weights->nb[2] / sizeof(float),
                dst->nb[0] / sizeof(float), dst->nb[1] / sizeof(float),
                scale);
        return;
    }

    // the plain reduction has a unit scale
    const char * x_d = (const char *) x->data;
    const char * w_d = (const char *) weights->data;
    float * dst_d = (float *) dst->data;

    if (hc == DSV4_HC) {
        const bool can_vec4 =
            (n_embd % 4 == 0) &&
            (x->nb[0] == sizeof(float)) &&
            (dst->nb[0] == sizeof(float)) &&
            (x->nb[1] % sizeof(float4) == 0) &&
            (x->nb[2] % sizeof(float4) == 0) &&
            (dst->nb[1] % sizeof(float4) == 0) &&
            (((uintptr_t) x->data & 15u) == 0) &&
            (((uintptr_t) dst->data & 15u) == 0);
        if (can_vec4) {
            const int64_t n_vec = n_embd / 4;
            const int block_size = dsv4_hc_pick_block_size(n_vec * n_tokens);
            const dim3 block_dims((unsigned int) block_size, 1, 1);
            const dim3 block_nums((unsigned int) ((n_vec + block_size - 1) / block_size), grid_y, 1);
            dsv4_hc_pre_h4_vec4_f32<<<block_nums, block_dims, 0, ctx.stream()>>>(
                    (const float4 *) x->data, w_d, (float4 *) dst->data,
                    n_vec, n_tokens,
                    (int64_t) (x->nb[1] / sizeof(float4)), (int64_t) (x->nb[2] / sizeof(float4)),
                    weights->nb[0], weights->nb[1],
                    (int64_t) (dst->nb[1] / sizeof(float4)));
            return;
        }

        const int block_size = dsv4_hc_pick_block_size(n_embd * n_tokens);
        const dim3 block_dims((unsigned int) block_size, 1, 1);
        const dim3 block_nums((unsigned int) ((n_embd + block_size - 1) / block_size), grid_y, 1);
        dsv4_hc_pre_h4_f32<<<block_nums, block_dims, 0, ctx.stream()>>>(
                x_d, w_d, dst_d, n_embd, n_tokens,
                x->nb[0], x->nb[1], x->nb[2],
                weights->nb[0], weights->nb[1],
                dst->nb[0], dst->nb[1]);
    } else {
        const int block_size = dsv4_hc_pick_block_size(n_embd * n_tokens);
        const dim3 block_dims((unsigned int) block_size, 1, 1);
        const dim3 block_nums((unsigned int) ((n_embd + block_size - 1) / block_size), grid_y, 1);
        dsv4_hc_pre_f32<<<block_nums, block_dims, 0, ctx.stream()>>>(
                x_d, w_d, dst_d, n_embd, hc, n_tokens,
                x->nb[0], x->nb[1], x->nb[2],
                weights->nb[0], weights->nb[1],
                dst->nb[0], dst->nb[1]);
    }
}

template <bool fused_post_act>
static void dsv4_hc_post_launch(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x,
        const ggml_tensor * residual,
        const ggml_tensor * post,
        const ggml_tensor * comb,
        ggml_tensor * dst,
        float post_pre_scale,
        float post_post_scale) {
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    if (n_embd <= 0 || n_tokens <= 0 || hc <= 0) {
        return;
    }

    const int64_t sc0 = comb ? comb->nb[0] / sizeof(float) : 0;
    const int64_t sc1 = comb ? comb->nb[1] / sizeof(float) : 0;
    const int64_t sc2 = comb ? comb->nb[2] / sizeof(float) : 0;
    const unsigned int grid_y = dsv4_hc_grid_yz(hc);
    const unsigned int grid_z = dsv4_hc_grid_yz(n_tokens);

    const bool can_vec4 =
        (n_embd % 4 == 0) &&
        (x->nb[0] == sizeof(float)) &&
        (residual->nb[0] == sizeof(float)) &&
        (dst->nb[0] == sizeof(float)) &&
        (x->nb[1] % sizeof(float4) == 0) &&
        (residual->nb[1] % sizeof(float4) == 0) &&
        (residual->nb[2] % sizeof(float4) == 0) &&
        (dst->nb[1] % sizeof(float4) == 0) &&
        (dst->nb[2] % sizeof(float4) == 0) &&
        (((uintptr_t) x->data & 15u) == 0) &&
        (((uintptr_t) residual->data & 15u) == 0) &&
        (((uintptr_t) dst->data & 15u) == 0);

    if (can_vec4) {
        const int64_t n_vec = n_embd / 4;
        const int block_size = dsv4_hc_pick_block_size(n_vec * hc * n_tokens);
        const dim3 block_dims((unsigned int) block_size, 1, 1);
        const dim3 block_nums((unsigned int) ((n_vec + block_size - 1) / block_size), grid_y, grid_z);
        const auto launch_post_vec4 = [&](auto has_comb_tag, auto hc_tag) {
            constexpr bool has_comb = decltype(has_comb_tag)::value;
            constexpr int  c_hc     = decltype(hc_tag)::value;
            dsv4_hc_post_vec4_f32<has_comb, c_hc, fused_post_act><<<block_nums, block_dims, 0, ctx.stream()>>>(
                    (const float4 *) x->data, (const float4 *) residual->data,
                    (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float4 *) dst->data,
                    n_vec, hc, n_tokens,
                    (int64_t) (x->nb[1] / sizeof(float4)),
                    (int64_t) (residual->nb[1] / sizeof(float4)), (int64_t) (residual->nb[2] / sizeof(float4)),
                    post->nb[0] / sizeof(float), post->nb[1] / sizeof(float),
                    sc0, sc1, sc2,
                    (int64_t) (dst->nb[1] / sizeof(float4)), (int64_t) (dst->nb[2] / sizeof(float4)),
                    post_pre_scale, post_post_scale);
        };
        if (comb) {
            if (hc == DSV4_HC) {
                launch_post_vec4(std::true_type{}, std::integral_constant<int, DSV4_HC>{});
            } else {
                launch_post_vec4(std::true_type{}, std::integral_constant<int, 0>{});
            }
        } else {
            launch_post_vec4(std::false_type{}, std::integral_constant<int, 0>{});
        }
        return;
    }

    const int block_size = dsv4_hc_pick_block_size(n_embd * hc * n_tokens);
    const dim3 block_dims((unsigned int) block_size, 1, 1);
    const dim3 block_nums((unsigned int) ((n_embd + block_size - 1) / block_size), grid_y, grid_z);

    if (comb) {
        dsv4_hc_post_f32<true, fused_post_act><<<block_nums, block_dims, 0, ctx.stream()>>>(
                (const float *) x->data, (const float *) residual->data,
                (const float *) post->data, (const float *) comb->data, (float *) dst->data,
                n_embd, hc, n_tokens,
                x->nb[0] / sizeof(float), x->nb[1] / sizeof(float),
                residual->nb[0] / sizeof(float), residual->nb[1] / sizeof(float), residual->nb[2] / sizeof(float),
                post->nb[0] / sizeof(float), post->nb[1] / sizeof(float),
                sc0, sc1, sc2,
                dst->nb[0] / sizeof(float), dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float),
                post_pre_scale, post_post_scale);
    } else {
        dsv4_hc_post_f32<false, fused_post_act><<<block_nums, block_dims, 0, ctx.stream()>>>(
                (const float *) x->data, (const float *) residual->data,
                (const float *) post->data, nullptr, (float *) dst->data,
                n_embd, hc, n_tokens,
                x->nb[0] / sizeof(float), x->nb[1] / sizeof(float),
                residual->nb[0] / sizeof(float), residual->nb[1] / sizeof(float), residual->nb[2] / sizeof(float),
                post->nb[0] / sizeof(float), post->nb[1] / sizeof(float),
                sc0, sc1, sc2,
                dst->nb[0] / sizeof(float), dst->nb[1] / sizeof(float), dst->nb[2] / sizeof(float),
                post_pre_scale, post_post_scale);
    }
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    dsv4_hc_post_launch<false>(
        ctx, dst->src[0], dst->src[1], dst->src[2], dst->src[3], dst, 1.0f, 1.0f);
}

void ggml_cuda_op_dsv4_hc_post_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * scale1,
        const ggml_tensor * scale2,
        ggml_tensor * dst) {
    GGML_ASSERT(scale1 != nullptr && scale2 != nullptr && dst != nullptr);
    GGML_ASSERT(scale1->src[0] != nullptr);
    GGML_ASSERT(dst->src[2] == scale2);
    GGML_ASSERT(ggml_get_op_params_f32(scale1, 1) == 0.0f);
    GGML_ASSERT(ggml_get_op_params_f32(scale2, 1) == 0.0f);

    const float pre_scale  = ggml_get_op_params_f32(scale1, 0);
    const float post_scale = ggml_get_op_params_f32(scale2, 0);
    dsv4_hc_post_launch<true>(
        ctx, dst->src[0], dst->src[1], scale1->src[0], dst->src[3], dst, pre_scale, post_scale);
}
