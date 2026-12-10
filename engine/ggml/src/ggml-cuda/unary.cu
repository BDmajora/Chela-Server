#include "unary.cuh"
#include "convert.cuh"

static __device__ __forceinline__ float op_abs(float x) {
    return fabsf(x);
}

static __device__ __forceinline__ float op_sgn(float x) {
    return (x > 0.f ? 1.f : ((x < 0.f ? -1.f : 0.f)));
}

static __device__ __forceinline__ float op_neg(float x) {
    return -x;
}

static __device__ __forceinline__ float op_step(float x) {
    return x > 0.0f;
}

static __device__ __forceinline__ float op_gelu(float x) {
    return ggml_cuda_op_gelu_single(x);
}

static __device__ __forceinline__ float op_gelu_erf(float x) {
    const float SQRT_2_INV = 0.70710678118654752440084436210484f;

    return 0.5f*x*(1.0f + erff(x*SQRT_2_INV));
}

static __device__ __forceinline__ float op_gelu_quick(float x) {
    const float GELU_QUICK_COEF = -1.702f;

    return x * (1.0f / (1.0f + expf(GELU_QUICK_COEF * x)));
}

static __device__ __forceinline__ float op_silu(float x) {
    return ggml_cuda_op_silu_single(x);
}

static __device__ __forceinline__ float op_tanh(float x) {
    return tanhf(x);
}

static __device__ __forceinline__ float op_relu(float x) {
    return fmaxf(x, 0);
}

static __device__ __forceinline__ float op_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float op_hardsigmoid(float x) {
    return fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static __device__ __forceinline__ float op_hardswish(float x) {
    return x * fminf(1.0f, fmaxf(0.0f, (x + 3.0f) / 6.0f));
}

static __device__ __forceinline__ float op_exp(float x) {
    return expf(x);
}

static __device__ __forceinline__ float op_sqr(float x) {
    return x * x;
}

static __device__ __forceinline__ float op_relu_sqr(float x) {
    const float r = fmaxf(x, 0.0f);
    return r * r;
}

static __device__ __forceinline__ float op_sqrt(float x) {
    return sqrtf(x);
}

static __device__ __forceinline__ float op_sin(float x) {
    return sinf(x);
}

static __device__ __forceinline__ float op_cos(float x) {
    return cosf(x);
}

static __device__ __forceinline__ float op_log(float x) {
    return logf(x);
}

static __device__ __forceinline__ float op_expm1(float x) {
    return expm1f(x);
}

static __device__ __forceinline__ float op_softplus(float x) {
    return (x > 20.0f) ? x : logf(1.0f + expf(x));
}

static __device__ __forceinline__ float op_elu(float x) {
    return (x > 0.f) ? x : expm1f(x);
}

static __device__ __forceinline__ float op_floor(float x) {
    return floorf(x);
}

static __device__ __forceinline__ float op_ceil(float x) {
    return ceilf(x);
}

static __device__ __forceinline__ float op_round(float x) {
    return round(x);
}

static __device__ __forceinline__ float op_trunc(float x) {
    return trunc(x);
}

static __device__ __forceinline__ float act_quant_pow2_scale(float amax, float max_inv, float min_amax) {
    const float scaled = fmaxf(amax, min_amax) * max_inv;
    return exp2f(ceilf(log2f(scaled)));
}

static __device__ __forceinline__ uint8_t fp32_to_fp8_e4m3fn(float x) {
    if (isnan(x)) {
        return 0x7F;
    }

    const uint8_t sign = signbit(x) ? 0x80 : 0x00;
    const float ax = fabsf(x);

    if (ax == 0.0f) {
        return sign;
    }

    if (ax < 0x1p-6f) {
        const int man = (int) roundf(ax * 512.0f);
        if (man <= 0) {
            return sign;
        }
        if (man >= 8) {
            return sign | 0x08;
        }
        return sign | (uint8_t) man;
    }

    int exp_unbiased;
    const float fr = frexpf(ax, &exp_unbiased);
    exp_unbiased -= 1;

    int exp = exp_unbiased + 7;
    int man = (int) roundf((2.0f * fr - 1.0f) * 8.0f);
    if (man == 8) {
        man = 0;
        exp++;
    }

    if (exp > 15 || (exp == 15 && man > 6)) {
        return sign | 0x7E;
    }

    return sign | (uint8_t) ((exp << 3) | man);
}

static __device__ __forceinline__ float fp8_e4m3fn_to_fp32(uint8_t x) {
    if ((x & 0x7F) == 0) {
        return 0.0f;
    }
    if ((x & 0x7F) == 0x7F) {
        return NAN;
    }

    const int sign = x >> 7;
    const int exp  = (x >> 3) & 0x0F;
    const int man  = x & 0x07;
    const float val = exp == 0 ? ldexpf((float) man, -9) : ldexpf(1.0f + (float) man * 0.125f, exp - 7);

    return sign ? -val : val;
}

static __device__ __forceinline__ float quant_dequant_fp8_e4m3(float x) {
    return fp8_e4m3fn_to_fp32(fp32_to_fp8_e4m3fn(fminf(fmaxf(x, -448.0f), 448.0f)));
}

static __device__ __forceinline__ float quant_dequant_fp4_e2m1(float x) {
    const float xc = fminf(fmaxf(x, -6.0f), 6.0f);
    const float values[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f,
    };

    int best = 0;
    float best_err = fabsf(values[0] - xc);
#pragma unroll
    for (int i = 1; i < 16; ++i) {
        const float err = fabsf(values[i] - xc);
        if (err < best_err) {
            best = i;
            best_err = err;
        }
    }

    return values[best];
}

template <int mode>
static __device__ __forceinline__ float act_quant_max_value() {
    if constexpr (mode == 4) {
        return 6.0f;
    } else {
        return 448.0f;
    }
}

template <int mode>
static __device__ __forceinline__ float act_quant_min_amax() {
    if constexpr (mode == 4) {
        return 0x1.8p-124f;
    } else {
        return 1.0e-4f;
    }
}

template <int mode>
static __device__ __forceinline__ float act_quant_dequant(float x) {
    if constexpr (mode == 4) {
        return quant_dequant_fp4_e2m1(x);
    } else {
        return quant_dequant_fp8_e4m3(x);
    }
}

template <typename T>
static __device__ __forceinline__ float act_quant_to_float(T x) {
    return (float) x;
}

template <>
__device__ __forceinline__ float act_quant_to_float<half>(half x) {
    return __half2float(x);
}

template <typename T>
static __device__ __forceinline__ T act_quant_from_float(float x) {
    return (T) x;
}

template <>
__device__ __forceinline__ half act_quant_from_float<half>(float x) {
    return __float2half(x);
}

template <float (*op)(float), typename T>
static __global__ void unary_op_kernel(const T * x, T * dst, const int k) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = (T)op((float)x[i]);
}

template <int block_size, int mode, typename T>
static __global__ void act_quant_kernel(const T * x, T * dst, const int64_t ne0, const int64_t nrows) {
    const int64_t groups_per_row = ne0 / block_size;
    const int64_t group_idx = (int64_t) blockIdx.x;
    const int64_t row = group_idx / groups_per_row;
    const int64_t group = group_idx - row * groups_per_row;
    const int64_t base = row * ne0 + group * block_size;
    const int tid = threadIdx.x;

    __shared__ float amax_s[64];
    float amax = 0.0f;
    if (tid < block_size && row < nrows) {
        const float v = fabsf(act_quant_to_float(x[base + tid]));
        amax = isfinite(v) ? v : 0.0f;
    }
    amax_s[tid] = amax;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            amax_s[tid] = fmaxf(amax_s[tid], amax_s[tid + stride]);
        }
        __syncthreads();
    }

    const float scale = act_quant_pow2_scale(amax_s[0], 1.0f / act_quant_max_value<mode>(), act_quant_min_amax<mode>());
    const float iscale = 1.0f / scale;
    if (tid < block_size && row < nrows) {
        dst[base + tid] = act_quant_from_float<T>(act_quant_dequant<mode>(act_quant_to_float(x[base + tid]) * iscale) * scale);
    }
}

template <float (*op)(float), typename T>
static void unary_cuda(const T * x, T * dst, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_NEG_BLOCK_SIZE - 1) / CUDA_NEG_BLOCK_SIZE;
    unary_op_kernel<op><<<num_blocks, CUDA_NEG_BLOCK_SIZE, 0, stream>>>(x, dst, k);
}

template <int block_size, int mode, typename T>
static void act_quant_cuda(const T * x, T * dst, const int64_t ne0, const int64_t nrows, cudaStream_t stream) {
    GGML_ASSERT(ne0 % block_size == 0);
    const int64_t num_groups = nrows * (ne0 / block_size);
    act_quant_kernel<block_size, mode><<<num_groups, 64, 0, stream>>>(x, dst, ne0, nrows);
}

template <float (*op)(float)>
void ggml_cuda_op_unary(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);

    if (src0->type == GGML_TYPE_F16) {
        unary_cuda<op>((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), stream);
    } else {
        unary_cuda<op>((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), stream);
    }
}

template <int block_size, int mode>
void ggml_cuda_op_act_quant(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(src0->ne[0] % block_size == 0);

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);

    if (src0->type == GGML_TYPE_F16) {
        act_quant_cuda<block_size, mode>((const half *)src0_d, (half *)dst_d, src0->ne[0], ggml_nrows(src0), stream);
    } else {
        act_quant_cuda<block_size, mode>((const float *)src0_d, (float *)dst_d, src0->ne[0], ggml_nrows(src0), stream);
    }
}

static __global__ void sinkhorn_4x4_kernel(const float * src, float * dst, const int64_t n_batch) {
    const int64_t b = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_batch) {
        return;
    }
    src += 16 * b;
    dst += 16 * b;
    float x[4][4];

    for (int r = 0; r < 4; ++r) {
        float maxv = src[4*r + 0];
#pragma unroll
        for (int c = 1; c < 4; ++c) {
            maxv = fmaxf(maxv, src[4*r + c]);
        }

        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            x[r][c] = expf(src[4*r + c] - maxv);
            sum += x[r][c];
        }

        const float inv_sum = 1.0f / sum;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            x[r][c] = fmaxf(x[r][c] * inv_sum, 1e-6f);
        }
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float sum = 0.0f;
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            sum += x[r][c];
        }
        const float inv_sum = 1.0f / fmaxf(sum, 1e-6f);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            x[r][c] *= inv_sum;
        }
    }

#pragma unroll
    for (int it = 1; it < 20; ++it) {
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                sum += x[r][c];
            }
            const float inv_sum = 1.0f / fmaxf(sum, 1e-6f);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                x[r][c] *= inv_sum;
            }
        }

#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float sum = 0.0f;
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                sum += x[r][c];
            }
            const float inv_sum = 1.0f / fmaxf(sum, 1e-6f);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                x[r][c] *= inv_sum;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < 4; ++r) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            dst[4*r + c] = x[r][c];
        }
    }
}

void ggml_cuda_op_sinkhorn_4x4(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->ne[0] == 4 && src0->ne[1] == 4 && src0->ne[3] == 1);
    GGML_ASSERT(ggml_are_same_shape(src0, dst));
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst));

    const int64_t n_batch = src0->ne[2];
    constexpr int block_size = 64;
    const int64_t num_blocks = (n_batch + block_size - 1) / block_size;
    sinkhorn_4x4_kernel<<<(unsigned int) num_blocks, block_size, 0, ctx.stream()>>>(
            (const float *) src0->data, (float *) dst->data, n_batch);
}

void ggml_cuda_op_abs(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_abs>(ctx, dst);
}

void ggml_cuda_op_sgn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sgn>(ctx, dst);
}

void ggml_cuda_op_neg(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_neg>(ctx, dst);
}

void ggml_cuda_op_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_step>(ctx, dst);
}

void ggml_cuda_op_gelu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu>(ctx, dst);
}

void ggml_cuda_op_gelu_erf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu_erf>(ctx, dst);
}

void ggml_cuda_op_gelu_quick(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_gelu_quick>(ctx, dst);
}

void ggml_cuda_op_silu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_silu>(ctx, dst);
}

void ggml_cuda_op_tanh(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_tanh>(ctx, dst);
}

void ggml_cuda_op_relu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_relu>(ctx, dst);
}

void ggml_cuda_op_sigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sigmoid>(ctx, dst);
}

void ggml_cuda_op_hardsigmoid(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_hardsigmoid>(ctx, dst);
}

void ggml_cuda_op_hardswish(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_hardswish>(ctx, dst);
}

void ggml_cuda_op_exp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_exp>(ctx, dst);
}

void ggml_cuda_op_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sqr>(ctx, dst);
}

void ggml_cuda_op_sqrt(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sqrt>(ctx, dst);
}

void ggml_cuda_op_sin(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_sin>(ctx, dst);
}

void ggml_cuda_op_cos(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_cos>(ctx, dst);
}

void ggml_cuda_op_log(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_log>(ctx, dst);
}

void ggml_cuda_op_elu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_elu>(ctx, dst);
}

void ggml_cuda_op_floor(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_floor>(ctx, dst);
}

void ggml_cuda_op_ceil(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_ceil>(ctx, dst);
}

void ggml_cuda_op_round(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_round>(ctx, dst);
}

void ggml_cuda_op_trunc(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_trunc>(ctx, dst);
}

void ggml_cuda_op_fp4_act_quant(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_act_quant<32, 4>(ctx, dst);
}

void ggml_cuda_op_fp8_act_quant(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_act_quant<64, 8>(ctx, dst);
}

void ggml_cuda_op_expm1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_expm1>(ctx, dst);
}

void ggml_cuda_op_softplus(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary<op_softplus>(ctx, dst);
}
/* gated ops */

template <float (*op)(float), typename T>
static __global__ void unary_gated_op_kernel(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    // perform base op and multiply with gate (either offset in same tensor or a separate one)
    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    dst[i] = (T)(op((float)x[j0]) * (float)g[j1]);
}

template <float (*op)(float), typename T>
static void unary_gated_cuda(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    unary_gated_op_kernel<op><<<num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(x, g, dst, k, n, o0, o1);
}

template <float (*op)(float)>
void ggml_cuda_op_unary_gated(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = ((const int32_t *) dst->op_params)[1];

    if (src0->type == GGML_TYPE_F16) {
        half * src0_p = (half *) src0_d;
        half * src1_p = (half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (half *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(half), src1_o / sizeof(half), stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        unary_gated_cuda<op>(src0_p, src1_p, (float *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), stream);
    }
}

void ggml_cuda_op_reglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_relu>(ctx, dst);
}

void ggml_cuda_op_geglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu>(ctx, dst);
}

void ggml_cuda_op_swiglu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_silu>(ctx, dst);
}

void ggml_cuda_op_geglu_erf(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu_erf>(ctx, dst);
}

void ggml_cuda_op_geglu_quick(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_op_unary_gated<op_gelu_quick>(ctx, dst);
}

// swiglu_oai

template <typename T>
static __global__ void swiglu_oai_kernel(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, float alpha, float limit) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    // perform base op and multiply with gate (either offset in same tensor or a separate one)
    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    float xi = x[j0];
    float gi = g[j1];

    dst[i] = ggml_cuda_op_swiglu_oai_single(xi, gi, alpha, limit);
}

template <typename T>
static void swiglu_oai_cuda(const T * x, const T * g, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, const float alpha, const float limit, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    swiglu_oai_kernel<<<num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(x, g, dst, k, n, o0, o1, alpha, limit);
}

void ggml_cuda_op_swiglu_oai(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    //const int32_t swapped = ((const int32_t *) dst->op_params)[1];
    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float alpha = ggml_get_op_params_f32(dst, 2);
    const float limit = ggml_get_op_params_f32(dst, 3);

    float * src0_p = (float *) src0_d;
    float * src1_p = (float *) src1_d;

    if (!src1) {
        src0_p += swapped ? nc : 0;
        src1_p += swapped ? 0 : nc;
    }

    swiglu_oai_cuda(src0_p, src1_p, (float *)dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), alpha, limit, stream);
}

// swiglu_clamp

template <typename T>
static __global__ void swiglu_clamp_kernel(const T * gate, const T * up, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, float limit) {
    const int64_t i = int64_t(blockDim.x)*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const int64_t j0 = (i / n) * o0 + (i % n);
    const int64_t j1 = o0 == o1 ? j0 : (i / n) * o1 + (i % n);

    dst[i] = (T) ggml_cuda_op_swiglu_clamp_single((float) gate[j0], (float) up[j1], limit);
}

template <typename T>
static void swiglu_clamp_cuda(const T * gate, const T * up, T * dst, const int64_t k, const int64_t n, const int64_t o0, const int64_t o1, const float limit, cudaStream_t stream) {
    const int64_t num_blocks = (k + CUDA_GLU_BLOCK_SIZE - 1) / CUDA_GLU_BLOCK_SIZE;
    swiglu_clamp_kernel<<<num_blocks, CUDA_GLU_BLOCK_SIZE, 0, stream>>>(gate, up, dst, k, n, o0, o1, limit);
}

void ggml_cuda_op_swiglu_clamp(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    void * src0_d = src0->data;
    void * src1_d = src1 ? src1->data : src0->data;
    const int64_t src0_o = src0->nb[1];
    const int64_t src1_o = src1 ? src1->nb[1] : src0->nb[1];
    void * dst_d = dst->data;
    const int64_t nc = src1 ? src0->ne[0] : src0->ne[0] / 2;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous_1(src0));
    GGML_ASSERT(src0->nb[0] == ggml_element_size(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);
    GGML_ASSERT(dst->ne[0] == nc);
    GGML_ASSERT(ggml_nrows(dst) == ggml_nrows(src0));

    if (src1) {
        GGML_ASSERT(ggml_is_contiguous_1(src1));
        GGML_ASSERT(src1->nb[0] == ggml_element_size(src1));
        GGML_ASSERT(src1->ne[0] == nc);
        GGML_ASSERT(src0->type == src1->type);
    }

    const int32_t swapped = ggml_get_op_params_i32(dst, 1);
    const float limit = ggml_get_op_params_f32(dst, 3);

    if (src0->type == GGML_TYPE_F16) {
        half * src0_p = (half *) src0_d;
        half * src1_p = (half *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_cuda(src0_p, src1_p, (half *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(half), src1_o / sizeof(half), limit, stream);
    } else {
        float * src0_p = (float *) src0_d;
        float * src1_p = (float *) src1_d;

        if (!src1) {
            src0_p += swapped ? nc : 0;
            src1_p += swapped ? 0 : nc;
        }

        swiglu_clamp_cuda(src0_p, src1_p, (float *) dst_d, ggml_nelements(dst), nc, src0_o / sizeof(float), src1_o / sizeof(float), limit, stream);
    }
}

/* CUDA kernel + launcher for xIELU */

template <typename T>
static __global__ void xielu_kernel(const T * x, T * dst, const int k, float alpha_n, float alpha_p, float beta, float eps) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    const float xi = ggml_cuda_cast<float>(x[i]);

    const float gate_pos = (xi > 0.0f);
    const float y_pos = alpha_p * xi * xi + beta * xi;
    const float min_v_eps = fminf(xi, eps);
    const float y_neg = (expm1f(min_v_eps) - xi) * alpha_n + beta * xi;
    const float out = gate_pos * y_pos + (1.0f - gate_pos) * y_neg;

    dst[i] = ggml_cuda_cast<T>(out);
}

template <typename T>
static void xielu_cuda(const T * x, T * dst, const int k, float alpha_n, float alpha_p, float beta, float eps, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_XIELU_BLOCK_SIZE) / CUDA_XIELU_BLOCK_SIZE;
    xielu_kernel<<<num_blocks, CUDA_XIELU_BLOCK_SIZE, 0, stream>>>(x, dst, k, alpha_n, alpha_p, beta, eps);
}

void ggml_cuda_op_xielu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);

    const float alpha_n = ggml_get_op_params_f32(dst, 1);
    const float alpha_p = ggml_get_op_params_f32(dst, 2);
    const float beta    = ggml_get_op_params_f32(dst, 3);
    const float eps     = ggml_get_op_params_f32(dst, 4);

    if (src0->type == GGML_TYPE_F16) {
        xielu_cuda((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    } else {
        xielu_cuda((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), alpha_n, alpha_p, beta, eps, stream);
    }
}



/* silu_back */

static __device__ __forceinline__ float op_silu_back(float grad, float x) {
    const float s = 1.0f / (1.0f + expf(-x));
    return grad * s * (1.0f + x * (1.0f - s));
}

template <class T>
static __global__ void silu_back_kernel(const T * grad, const T * xf, T * dst, const int k) {
    const int i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = (T)op_silu_back((float)grad[i], (float)xf[i]);
}

template <class T>
static void silu_back_cuda(const T * grad, const T * x, T * dst, const int k, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_SILU_BACK_BLOCK_SIZE - 1) / CUDA_SILU_BLOCK_SIZE;
    silu_back_kernel<<<num_blocks, CUDA_SILU_BACK_BLOCK_SIZE, 0, stream>>>(grad, x, dst, k);
}

void ggml_cuda_op_silu_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0]; // input from forward pass
    const ggml_tensor * src1 = dst->src[1]; // grads of forward pass output

    const float * src0_d = (const float *) src0->data;
    const float * src1_d = (const float *) src1->data;
    float       * dst_d  = (float       *) dst->data;

    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);

    if (src0->type == GGML_TYPE_F16) {
        silu_back_cuda((const half *)src0_d, (const half *)src1_d, (half *)dst_d, ggml_nelements(src0), stream);
    } else {
        silu_back_cuda((const float*)src0_d, (const float*)src1_d, (float *)dst_d, ggml_nelements(src0), stream);
    }
}

/* leaky relu */

static __device__ __forceinline__ float op_leaky_relu(float x, const float negative_slope) {
    return fmaxf(x, 0) + fminf(x, 0.0f) * negative_slope;
}

template <class T>
static __global__ void leaky_relu_kernel(const T * x, T * dst, const int k, const float negative_slope) {
    const int i  = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= k) {
        return;
    }

    dst[i] = (T)op_leaky_relu((float)x[i], negative_slope);
}

template <class T>
static void leaky_relu_cuda(const T * x, T * dst, const int k, const float negative_slope, cudaStream_t stream) {
    const int num_blocks = (k + CUDA_RELU_BLOCK_SIZE - 1) / CUDA_RELU_BLOCK_SIZE;
    leaky_relu_kernel<<<num_blocks, CUDA_RELU_BLOCK_SIZE, 0, stream>>>(x, dst, k, negative_slope);
}

void ggml_cuda_op_leaky_relu(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const void * src0_d = src0->data;
    void * dst_d = dst->data;
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src0));

    GGML_ASSERT(src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16);
    GGML_ASSERT( dst->type == GGML_TYPE_F32 ||  dst->type == GGML_TYPE_F16);
    GGML_ASSERT(src0->type == dst->type);

    float negative_slope;
    memcpy(&negative_slope, dst->op_params, sizeof(float));

    if (src0->type == GGML_TYPE_F16) {
        leaky_relu_cuda((const half *)src0_d, (half *)dst_d, ggml_nelements(src0), negative_slope, stream);
    } else {
        leaky_relu_cuda((const float *)src0_d, (float *)dst_d, ggml_nelements(src0), negative_slope, stream);
    }
}

/* fused unary + mul [+ add] (same-shape and contiguous F32 broadcast) */

// Note: pointers omit __restrict__ to permit exact in-place destinations when matching dst shape.
template <float (*op)(float), bool has_add>
static __global__ void unary_mul_add_flat_f32_kernel(
        const float * u, const float * o, const float * a, float * dst, const int64_t k) {
    const int64_t tid    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;

    for (int64_t i = tid; i < k; i += stride) {
        float v = op(u[i]) * o[i];
        if constexpr (has_add) {
            v += a[i];
        } else {
            (void) a;
        }
        dst[i] = v;
    }
}

template <float (*op)(float), bool has_add>
static __global__ void unary_mul_add_broadcast_f32_kernel(
        const float * u,
        const float * o,
        const float * a,
        float *       dst,
        const int64_t ne0,
        const int64_t ne1,
        const int64_t ne2,
        const int64_t ne23,
        const uint3   u_ne0, const uint3 u_ne1, const uint3 u_ne2, const uint3 u_ne3,
        const int64_t su1,   const int64_t su2, const int64_t su3,
        const uint3   o_ne0, const uint3 o_ne1, const uint3 o_ne2, const uint3 o_ne3,
        const int64_t so1,   const int64_t so2, const int64_t so3) {
    const int64_t i0_start = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride0  = (int64_t) blockDim.x * gridDim.x;
    const uint32_t ne0_u   = (uint32_t) ne0;

    for (int64_t i23 = blockIdx.z; i23 < ne23; i23 += gridDim.z) {
        const uint32_t i3 = (uint32_t) (i23 / ne2);
        const uint32_t i2 = (uint32_t) (i23 - (int64_t) i3 * ne2);

        const uint32_t ui3 = u_ne3.z == 1u ? 0u : fastmodulo(i3, u_ne3);
        const uint32_t ui2 = u_ne2.z == 1u ? 0u : fastmodulo(i2, u_ne2);
        const uint32_t oi3 = o_ne3.z == 1u ? 0u : fastmodulo(i3, o_ne3);
        const uint32_t oi2 = o_ne2.z == 1u ? 0u : fastmodulo(i2, o_ne2);

        const float * u2 = u + (int64_t) ui3 * su3 + (int64_t) ui2 * su2;
        const float * o2 = o + (int64_t) oi3 * so3 + (int64_t) oi2 * so2;

        for (int64_t i1 = blockIdx.y; i1 < ne1; i1 += gridDim.y) {
            const uint32_t i1_u = (uint32_t) i1;
            const uint32_t ui1  = u_ne1.z == 1u ? 0u : fastmodulo(i1_u, u_ne1);
            const uint32_t oi1  = o_ne1.z == 1u ? 0u : fastmodulo(i1_u, o_ne1);

            const float * u_row = u2 + (int64_t) ui1 * su1;
            const float * o_row = o2 + (int64_t) oi1 * so1;
            const int64_t row_off = (i23 * ne1 + i1) * ne0;
            float *       d_row = dst + row_off;
            const float * a_row = has_add ? (a + row_off) : nullptr;

            if (u_ne0.z == 1u) {
                const float uv = op(u_row[0]);
                if (o_ne0.z == ne0_u) {
                    for (int64_t i0 = i0_start; i0 < ne0; i0 += stride0) {
                        float v = uv * o_row[i0];
                        if constexpr (has_add) {
                            v += a_row[i0];
                        }
                        d_row[i0] = v;
                    }
                } else {
                    for (int64_t i0 = i0_start; i0 < ne0; i0 += stride0) {
                        float v = uv * o_row[fastmodulo((uint32_t) i0, o_ne0)];
                        if constexpr (has_add) {
                            v += a_row[i0];
                        }
                        d_row[i0] = v;
                    }
                }
            } else if (u_ne0.z == ne0_u && o_ne0.z == ne0_u) {
                for (int64_t i0 = i0_start; i0 < ne0; i0 += stride0) {
                    float v = op(u_row[i0]) * o_row[i0];
                    if constexpr (has_add) {
                        v += a_row[i0];
                    }
                    d_row[i0] = v;
                }
            } else {
                for (int64_t i0 = i0_start; i0 < ne0; i0 += stride0) {
                    const uint32_t ui0 = (u_ne0.z == ne0_u) ? (uint32_t) i0 : fastmodulo((uint32_t) i0, u_ne0);
                    const uint32_t oi0 = (o_ne0.z == ne0_u) ? (uint32_t) i0 : fastmodulo((uint32_t) i0, o_ne0);
                    float v = op(u_row[ui0]) * o_row[oi0];
                    if constexpr (has_add) {
                        v += a_row[i0];
                    }
                    d_row[i0] = v;
                }
            }
        }
    }
    if constexpr (!has_add) {
        (void) a;
    }
}

template <float (*op)(float)>
static void ggml_cuda_op_unary_mul_impl(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * unary_node,
        ggml_tensor * mul_node,
        ggml_tensor * add_node) {
    // unary_node: UNARY op applied to unary_node->src[0]
    // mul_node:   MUL(a, b) where one of a/b is unary_node
    // add_node:   optional trailing ADD(mul_node, bias_or_acc), same shape contiguous F32
    const ggml_tensor * unary_src = unary_node->src[0];
    const ggml_tensor * other_src = (mul_node->src[0] == unary_node) ? mul_node->src[1] : mul_node->src[0];
    const ggml_tensor * add_src   = nullptr;
    ggml_tensor *       dst       = add_node ? add_node : mul_node;
    if (add_node) {
        add_src = (add_node->src[0] == mul_node) ? add_node->src[1] : add_node->src[0];
        GGML_ASSERT(add_src != nullptr);
    }

    const int64_t k = ggml_nelements(dst);
    if (k <= 0) {
        return;
    }

    cudaStream_t stream = ctx.stream();
    const bool same_shape = ggml_are_same_shape(unary_src, other_src) && ggml_are_same_shape(unary_src, mul_node);

    if (!add_node && same_shape &&
        (unary_src->type == GGML_TYPE_F16 || !ggml_is_contiguous(unary_src) || !ggml_is_contiguous(other_src))) {
        GGML_ASSERT(ggml_is_contiguous_1(unary_src));
        GGML_ASSERT(unary_src->nb[0] == ggml_element_size(unary_src));
        GGML_ASSERT(ggml_is_contiguous_1(other_src));
        GGML_ASSERT(other_src->nb[0] == ggml_element_size(other_src));
        GGML_ASSERT(ggml_is_contiguous(mul_node));
        GGML_ASSERT(unary_src->type == GGML_TYPE_F32 || unary_src->type == GGML_TYPE_F16);
        GGML_ASSERT(unary_src->type == other_src->type);
        GGML_ASSERT(unary_src->type == mul_node->type);

        const int64_t nc = unary_src->ne[0];
        const int64_t unary_stride = unary_src->nb[1];
        const int64_t other_stride = other_src->nb[1];

        if (unary_src->type == GGML_TYPE_F16) {
            unary_gated_cuda<op>((const half *) unary_src->data, (const half *) other_src->data,
                                 (half *) mul_node->data, k, nc,
                                 unary_stride / sizeof(half), other_stride / sizeof(half), stream);
        } else {
            unary_gated_cuda<op>((const float *) unary_src->data, (const float *) other_src->data,
                                 (float *) mul_node->data, k, nc,
                                 unary_stride / sizeof(float), other_stride / sizeof(float), stream);
        }
        return;
    }

    GGML_ASSERT(unary_src->type == GGML_TYPE_F32 && other_src->type == GGML_TYPE_F32 &&
                mul_node->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(unary_src) && ggml_is_contiguous(other_src) && ggml_is_contiguous(dst));
    GGML_ASSERT(!add_src || (add_src->type == GGML_TYPE_F32 && ggml_is_contiguous(add_src) &&
                             ggml_are_same_shape(add_src, dst)));

    const float * u_d = (const float *) unary_src->data;
    const float * o_d = (const float *) other_src->data;
    const float * a_d = add_src ? (const float *) add_src->data : nullptr;
    float *       d_d = (float *) dst->data;

    if (same_shape) {
        const int block_size = k <= 256 ? 64 : CUDA_GLU_BLOCK_SIZE;
        const int64_t max_grid = 0x7FFFFFFF;
        const int64_t num_blocks = (k + block_size - 1) / block_size;
        const unsigned int grid_x = (unsigned int) (num_blocks < max_grid ? num_blocks : max_grid);
        if (add_src) {
            unary_mul_add_flat_f32_kernel<op, true><<<grid_x, block_size, 0, stream>>>(u_d, o_d, a_d, d_d, k);
        } else {
            unary_mul_add_flat_f32_kernel<op, false><<<grid_x, block_size, 0, stream>>>(u_d, o_d, nullptr, d_d, k);
        }
        return;
    }

    GGML_ASSERT(ggml_can_repeat(unary_src, dst) && ggml_can_repeat(other_src, dst));

    const int64_t ne0  = dst->ne[0];
    const int64_t ne1  = dst->ne[1];
    const int64_t ne2  = dst->ne[2];
    const int64_t ne3  = dst->ne[3];
    const int64_t ne23 = ne2 * ne3;

    const int block_size = ne0 <= 64 ? 64 : (ne0 <= 128 ? 128 : CUDA_GLU_BLOCK_SIZE);
    const int64_t max_grid_x = 0x7FFFFFFF;
    const int64_t max_grid_yz = 65535;
    const int64_t nb_x = (ne0 + block_size - 1) / block_size;
    const dim3 block_dims((unsigned int) block_size, 1u, 1u);
    const dim3 block_nums(
        (unsigned int) (nb_x < max_grid_x ? nb_x : max_grid_x),
        (unsigned int) (ne1  < max_grid_yz ? ne1  : max_grid_yz),
        (unsigned int) (ne23 < max_grid_yz ? ne23 : max_grid_yz));

    const uint3 u_ne0 = init_fastdiv_values((uint64_t) unary_src->ne[0]);
    const uint3 u_ne1 = init_fastdiv_values((uint64_t) unary_src->ne[1]);
    const uint3 u_ne2 = init_fastdiv_values((uint64_t) unary_src->ne[2]);
    const uint3 u_ne3 = init_fastdiv_values((uint64_t) unary_src->ne[3]);
    const int64_t su1 = (int64_t) (unary_src->nb[1] / sizeof(float));
    const int64_t su2 = (int64_t) (unary_src->nb[2] / sizeof(float));
    const int64_t su3 = (int64_t) (unary_src->nb[3] / sizeof(float));

    const uint3 o_ne0 = init_fastdiv_values((uint64_t) other_src->ne[0]);
    const uint3 o_ne1 = init_fastdiv_values((uint64_t) other_src->ne[1]);
    const uint3 o_ne2 = init_fastdiv_values((uint64_t) other_src->ne[2]);
    const uint3 o_ne3 = init_fastdiv_values((uint64_t) other_src->ne[3]);
    const int64_t so1 = (int64_t) (other_src->nb[1] / sizeof(float));
    const int64_t so2 = (int64_t) (other_src->nb[2] / sizeof(float));
    const int64_t so3 = (int64_t) (other_src->nb[3] / sizeof(float));

    if (add_src) {
        unary_mul_add_broadcast_f32_kernel<op, true><<<block_nums, block_dims, 0, stream>>>(
            u_d, o_d, a_d, d_d, ne0, ne1, ne2, ne23,
            u_ne0, u_ne1, u_ne2, u_ne3, su1, su2, su3,
            o_ne0, o_ne1, o_ne2, o_ne3, so1, so2, so3);
    } else {
        unary_mul_add_broadcast_f32_kernel<op, false><<<block_nums, block_dims, 0, stream>>>(
            u_d, o_d, nullptr, d_d, ne0, ne1, ne2, ne23,
            u_ne0, u_ne1, u_ne2, u_ne3, su1, su2, su3,
            o_ne0, o_ne1, o_ne2, o_ne3, so1, so2, so3);
    }
}

void ggml_cuda_op_unary_mul(ggml_backend_cuda_context & ctx, ggml_tensor * unary_node, ggml_tensor * mul_node, ggml_tensor * add_node) {
    switch (ggml_get_unary_op(unary_node)) {
        case GGML_UNARY_OP_SILU:
            ggml_cuda_op_unary_mul_impl<op_silu>(ctx, unary_node, mul_node, add_node);
            break;
        case GGML_UNARY_OP_SIGMOID:
            ggml_cuda_op_unary_mul_impl<op_sigmoid>(ctx, unary_node, mul_node, add_node);
            break;
        case GGML_UNARY_OP_SOFTPLUS:
            ggml_cuda_op_unary_mul_impl<op_softplus>(ctx, unary_node, mul_node, add_node);
            break;
        default:
            GGML_ABORT("Unsupported unary op for fused unary+mul");
    }
}

/* fused relu + sqr */

void ggml_cuda_op_relu_sqr(ggml_backend_cuda_context & ctx, ggml_tensor * relu_node, ggml_tensor * sqr_node) {
    const ggml_tensor * src = relu_node->src[0];
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(ggml_is_contiguous(src));
    GGML_ASSERT(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);
    GGML_ASSERT(src->type == sqr_node->type);

    const int k = ggml_nelements(src);
    if (src->type == GGML_TYPE_F16) {
        unary_cuda<op_relu_sqr>((const half *)src->data, (half *)sqr_node->data, k, stream);
    } else {
        unary_cuda<op_relu_sqr>((const float *)src->data, (float *)sqr_node->data, k, stream);
    }
}

/* fused scale + unary [+ scale] */

template <float (*op)(float), bool has_post_scale>
static __global__ void scale_unary_f32_kernel(
        const float * x, float * dst, const float pre_scale, const float post_scale, const int64_t k) {
    const int64_t tid    = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t stride = (int64_t) blockDim.x * gridDim.x;

    for (int64_t i = tid; i < k; i += stride) {
        float v = op(pre_scale * x[i]);
        if constexpr (has_post_scale) {
            v *= post_scale;
        } else {
            (void) post_scale;
        }
        dst[i] = v;
    }
}

template <float (*op)(float)>
static void scale_unary_f32_cuda(
        const float * x, float * dst, const float pre_scale, const bool has_post_scale,
        const float post_scale, const int64_t k, cudaStream_t stream) {
    if (k <= 0) {
        return;
    }
    const int block_size = k <= 256 ? 64 : CUDA_NEG_BLOCK_SIZE;
    const int64_t max_grid = 0x7FFFFFFF;
    const int64_t num_blocks = (k + block_size - 1) / block_size;
    const unsigned int grid_x = (unsigned int) (num_blocks < max_grid ? num_blocks : max_grid);
    if (has_post_scale) {
        scale_unary_f32_kernel<op, true><<<grid_x, block_size, 0, stream>>>(x, dst, pre_scale, post_scale, k);
    } else {
        scale_unary_f32_kernel<op, false><<<grid_x, block_size, 0, stream>>>(x, dst, pre_scale, 1.0f, k);
    }
}

void ggml_cuda_op_scale_unary(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * scale_node,
        ggml_tensor * unary_node,
        ggml_tensor * post_scale_node) {
    const ggml_tensor * src0 = scale_node->src[0];
    ggml_tensor * dst = post_scale_node ? post_scale_node : unary_node;

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(dst));

    const float pre_scale  = ggml_get_op_params_f32(scale_node, 0);
    const bool  has_post   = post_scale_node != nullptr;
    const float post_scale = has_post ? ggml_get_op_params_f32(post_scale_node, 0) : 1.0f;
    const int64_t k        = ggml_nelements(src0);
    cudaStream_t stream    = ctx.stream();

    switch (ggml_get_unary_op(unary_node)) {
        case GGML_UNARY_OP_SILU:
            scale_unary_f32_cuda<op_silu>((const float *) src0->data, (float *) dst->data, pre_scale, has_post, post_scale, k, stream);
            break;
        case GGML_UNARY_OP_SIGMOID:
            scale_unary_f32_cuda<op_sigmoid>((const float *) src0->data, (float *) dst->data, pre_scale, has_post, post_scale, k, stream);
            break;
        default:
            GGML_ABORT("Unsupported unary op for fused scale+unary");
    }
}
