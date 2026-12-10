#include "mmvq.cuh"
#include "activation-quant-reuse.cuh"
#include "moe-fusion.h"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static bool ggml_cuda_q4k_mmvq_row_pack_enabled() {
    return false; // Frozen production profile: historical unset default.
}

template <bool stream = false>
static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1<stream>;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1<stream>;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1<stream>;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1<stream>;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1<stream>;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1<stream>;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1<stream>;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1<stream>;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1<stream>;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1<stream>;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1<stream>;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1<stream>;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1<stream>;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1<stream>;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1<stream>;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1<stream>;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1<stream>;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1<stream>;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1<stream>;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1<stream>;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1<stream>;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1<stream>;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1<stream>;
        default:                return nullptr;
    }
}

static constexpr __device__ bool mmvq_supports_hoisted_ncols(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            return true;
        default:
            return false;
    }
}

template <ggml_type type, int ncols_dst, bool stream>
static __device__ __forceinline__ void vec_dot_q_cuda_ncols(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ y, const int kby,
        const uint32_t stride_col_y, const int kbx, const int iqs, float (&acc)[ncols_dst]) {
    if constexpr (type == GGML_TYPE_Q4_K) {
        vec_dot_q4_K_q8_1_ncols<ncols_dst, stream>(vbq, y, kby, stride_col_y, kbx, iqs, acc);
    } else if constexpr (type == GGML_TYPE_Q5_K) {
        vec_dot_q5_K_q8_1_ncols<ncols_dst, stream>(vbq, y, kby, stride_col_y, kbx, iqs, acc);
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA2) || defined(RDNA3_5)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        if (cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id) {
    if (table_id == MMVQ_PARAMETERS_GENERIC) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    return 1;
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                if (type == GGML_TYPE_IQ4_XS && !small_k) {
                    return 2;
                }
                return small_k ? nwarps : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id())*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids, const ggml_cuda_mm_fusion_args_device fusion, float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id);
    constexpr int rows_per_cuda_block = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const uint32_t channel_dst = blockIdx.y;

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    sample_dst = blockIdx.z;

    if constexpr (ncols_dst == 1) {
        if (ids) {
            const int32_t raw_id = ids[channel_dst];
            if (raw_id < 0) {
                // Uniform across the entire thread block (channel_dst == blockIdx.y): safe to return before __syncthreads().
                if (threadIdx.y == 0 && threadIdx.x < rows_per_cuda_block &&
                        (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
                    dst[sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0 + threadIdx.x] = 0.0f;
                }
                return;
            }
            channel_x = (uint32_t) raw_id;
            channel_y = fastmodulo(channel_dst, nchannels_y);
        } else {
            channel_x = fastdiv(channel_dst, channel_ratio);
            channel_y = channel_dst;
        }
    } else {
        channel_x = fastdiv(channel_dst, channel_ratio);
        channel_y = channel_dst;
    }

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    ggml_glu_op active_glu;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
    }


    float x_biases[ncols_dst]    = { 0.0f };
    float gate_biases[ncols_dst] = { 0.0f };
    if constexpr (has_fusion) {
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (use_bias) {
            x_bias = x_bias + sample_dst*stride_sample_dst + channel_bias*stride_channel_dst + row0;
            // 1. Hide latency by prefetching bias and gate here
            // 2. load only on threads that won't die after partial sum calculation
            if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
                (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
        }
        if (use_gate_bias) {
            gate_bias = gate_bias + sample_dst*stride_sample_dst + channel_bias*stride_channel_dst + row0;
            if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
                (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[rows_per_cuda_block][ncols_dst] = {{0.0f}};
    float tmp_gate[rows_per_cuda_block][ncols_dst] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;
    constexpr bool use_hoisted_ncols = ncols_dst > 1 && !has_fusion && mmvq_supports_hoisted_ncols(type);

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

        if constexpr (use_hoisted_ncols) {
            // Hoist weight loads and unpacking outside the column loop so each weight block is
            // fetched once per row and can stream with evict-first loads without DRAM refetches.
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                vec_dot_q_cuda_ncols<type, ncols_dst, true>(
                    vx, y, kby, stride_col_y, kbx_offset + i*stride_row_x + kbx, kqs, tmp[i]);
            }
        } else {
            // Stream single-token quantized weights with evict-first loads so they do not
            // evict hot KV-cache / activation lines or force dirty L2 writebacks.
            constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda<ncols_dst == 1>(type);
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    tmp[i][j] += vec_dot_q_cuda(
                        vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[i][j] += vec_dot_q_cuda(
                                vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                        }
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    if constexpr (!has_fusion) {
        (void) tmp_shared_gate;
    } else if (!use_gate) {
        (void) tmp_shared_gate;
    }

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[i][j];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[i][j];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[i][j] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[i][j] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }
            tmp[i][j] = warp_reduce_sum<warp_size>(tmp[i][j]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i][j] = warp_reduce_sum<warp_size>(tmp_gate[i][j]);
                }
            }
        }

        if (threadIdx.x < rows_per_cuda_block && (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
            float result;
            if constexpr (rows_per_cuda_block == 1) {
                result = tmp[0][j];
            } else if constexpr (ncols_dst > 1 && rows_per_cuda_block == 2) {
                // Avoid dynamic indexing into tmp so multi-column accumulators stay in registers.
                result = threadIdx.x == 0 ? tmp[0][j] : tmp[1][j];
            } else {
                result = tmp[threadIdx.x][j];
            }
            if constexpr (has_fusion) {
                if (use_bias) {
                    result += x_biases[j];
                }
                if (use_gate) {
                    float gate_value = tmp_gate[threadIdx.x][j];
                    if (use_gate_bias) {
                        gate_value += gate_biases[j];
                    }
                    switch (active_glu) {
                        case GGML_GLU_OP_SWIGLU:
                            result *= ggml_cuda_op_silu_single(gate_value);
                            break;
                        case GGML_GLU_OP_GEGLU:
                            result *= ggml_cuda_op_gelu_single(gate_value);
                            break;
                        case GGML_GLU_OP_SWIGLU_OAI: {
                            result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                            break;
                        }
                        default:
                            result = result * gate_value;
                            break;
                    }
                }
            }
            dst[j*stride_col_dst + threadIdx.x] = result;
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, active_glu, gate_bias, x_bias, tmp_gate);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / (c_rows_per_block * blockDim.z)), nchannels_dst)
// Block: (warp_size, ncols_dst, row_warps) - each warp handles one (token, row-group) independently.
// Packing multiple row-groups per block when ncols_dst is small avoids max-blocks-per-SM
// occupancy limits while still needing no shared memory reduction or block barrier.
template <ggml_type type, int c_rows_per_block, bool stream = false>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * __restrict__ vx, const void * __restrict__ vy, const int32_t * __restrict__ ids,
        float * __restrict__ dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda<stream>(type);

    const uint32_t token_idx        = threadIdx.y;
    const uint32_t row0_u           = (uint32_t) c_rows_per_block * (blockIdx.x * blockDim.z + threadIdx.z);
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = blockIdx.y;

    if (token_idx >= ncols_dst || row0_u >= nrows_x) {
        return;
    }
    const int row0 = (int) row0_u;

    const int32_t channel_x_i = ids[channel_dst + token_idx * ids_stride];
    if (channel_x_i < 0) {
        if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || row0_u + threadIdx.x < nrows_x)) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = 0.0f;
        }
        return;
    }
    const uint32_t channel_x = (uint32_t) channel_x_i;
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            if (i == 0 || row0_u + (uint32_t) i < nrows_x) {
                tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            }
        }
    }

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = warp_reduce_sum<warp_size>(tmp[i]);
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || row0_u + threadIdx.x < nrows_x)) {
        float result;
        if constexpr (c_rows_per_block == 2) {
            result = threadIdx.x == 0 ? tmp[0] : tmp[1];
        } else {
            result = tmp[threadIdx.x];
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }
}

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            mul_mat_vec_q<type, c_ncols_dst, true, small_k><<<block_nums, block_dims, nbytes_shared, stream>>>
                (vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    mul_mat_vec_q<type, c_ncols_dst, false, small_k><<<block_nums, block_dims, nbytes_shared, stream>>>
        (vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template<ggml_type type, int c_ncols_dst, bool small_k = false>
static void mul_mat_vec_q_switch_fusion_runtime(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    mul_mat_vec_q_switch_fusion<type, c_ncols_dst, small_k>(
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio,
        stride_sample_x, stride_sample_y, stride_sample_dst, block_nums, block_dims, nbytes_shared,
        ids_stride, stream);
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int cc, const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_warp = 2; // 2 gives best perf based on tuning
    // get_mmvq_mmid_max_batch* is >= 4 for every supported arch and quant type,
    // so packing up to 4 warps/block always respects __launch_bounds__.
    const int max_warps = get_mmvq_mmid_max_batch(type, cc);
    const int64_t total_row_warps = ((int64_t) nrows_x + rows_per_warp - 1) / rows_per_warp * nchannels_dst;
    uint32_t row_warps = 1;
    if (ncols_dst > 0 && ncols_dst <= 2 && total_row_warps >= 512) {
        const uint32_t target_warps = (uint32_t) (max_warps < 4 ? max_warps : 4);
        const uint32_t q = target_warps / ncols_dst;
        row_warps = q > 1u ? q : 1u;
    }
    const int64_t rows_per_block = (int64_t) rows_per_warp * row_warps;
    const int64_t nblocks_rows = ((int64_t) nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums((unsigned int) nblocks_rows, (unsigned int) nchannels_dst, 1);
    const dim3 block_dims((unsigned int) warp_size, (unsigned int) ncols_dst, (unsigned int) row_warps);

    // Stream single-token MoE expert weights with evict-first loads (top-k without replacement reads each
    // expert once); keep caching enabled when ncols_dst > 1 to preserve cross-token expert reuse.
    if (ncols_dst == 1) {
        mul_mat_vec_q_moe<type, rows_per_warp, true><<<block_nums, block_dims, 0, stream>>>(
            vx, vy, ids, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    } else {
        mul_mat_vec_q_moe<type, rows_per_warp, false><<<block_nums, block_dims, 0, stream>>>(
            vx, vy, ids, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    }
}

// Fused MoE MUL_MAT_ID(down) + [MUL(probs)] + k-expert sum reduction [+ ADD(prior)].
// Accumulates w_e * dot_e per lane across experts and performs a single warp_reduce_sum<warp_size>
// outside the expert loop. Uses deterministic intra-block split (e_warps = 2, zero atomics) when
// ncols_dst == 1, nrows_x <= 2048, and n_expert_used >= 4 to keep high-SM GPUs saturated.
// Note: `prior` and `dst` intentionally omit __restrict__ to permit exact in-place ADD(prior, moe_out).
template <ggml_type type, bool stream, int e_warps>
__launch_bounds__((stream ? 4 : MMVQ_MAX_BATCH_SIZE) * ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_reduce(
        const void * __restrict__    vx,
        const void * __restrict__    vy,
        const int32_t * __restrict__ ids,
        const float * __restrict__   probs,
        const float *                prior,
        float *                      dst,
        const uint32_t               ncols_x,
        const uint32_t               nrows_x,
        const uint32_t               n_experts,
        const uint32_t               n_expert_used,
        const uint32_t               nchannels_y,
        const uint32_t               ncols_dst,
        const uint32_t               stride_row_x,
        const size_t                 stride_channel_x_bytes,
        const uint32_t               stride_channel_y,
        const uint32_t               stride_col_y,
        const uint32_t               ids_stride,
        const uint32_t               probs_stride_e,
        const uint32_t               probs_stride_t,
        const uint32_t               stride_col_prior,
        const uint32_t               stride_col_dst) {
    static_assert(e_warps == 1 || e_warps == 2, "unsupported e_warps");

    constexpr int qk              = ggml_cuda_type_traits<type>::qk;
    constexpr int qi              = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr             = get_vdr_mmvq(type);
    constexpr int warp_size       = ggml_cuda_get_physical_warp_size();
    constexpr int blocks_per_iter = vdr * warp_size / qi;

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda<stream>(type);

    const uint32_t token_idx = (e_warps > 1) ? 0u : threadIdx.y;
    const uint32_t e_start   = (e_warps > 1) ? threadIdx.y : 0u;
    const uint32_t row0      = blockIdx.x * blockDim.z + threadIdx.z;
    const bool     active    = (row0 < nrows_x) && (token_idx < ncols_dst);

    float acc = 0.0f;
    if (active) {
        const int blocks_per_row_x = (int) (ncols_x / qk);
        const int row_kbx_offset   = (int) (row0 * stride_row_x);
        const int lane_kbx0        = (int) threadIdx.x / (qi / vdr);
        const int lane_kqs         = vdr * ((int) threadIdx.x % (qi / vdr));

        const block_q8_1 * y_tok     = ((const block_q8_1 *) vy) + (size_t) token_idx * stride_col_y;
        const int32_t *    ids_tok   = ids + (size_t) token_idx * ids_stride;
        const float *      probs_tok = probs ? (probs + (size_t) token_idx * probs_stride_t) : nullptr;

        for (uint32_t e = e_start; e < n_expert_used; e += (uint32_t) e_warps) {
            const int32_t channel_x = ids_tok[e];
            if (channel_x < 0 || (uint32_t) channel_x >= n_experts) {
                continue;
            }
            const uint32_t     channel_y = (nchannels_y == 1u) ? 0u : e;
            const block_q8_1 * y         = y_tok + (size_t) channel_y * stride_channel_y;
            const char *       vx_e      = ((const char *) vx) + (size_t) channel_x * stride_channel_x_bytes;

            float dot_e = 0.0f;
            for (int kbx = lane_kbx0; kbx < blocks_per_row_x; kbx += blocks_per_iter) {
                const int kby = kbx * (qk / QK8_1);
                dot_e += vec_dot_q_cuda(vx_e, &y[kby], row_kbx_offset + kbx, lane_kqs);
            }
            acc += probs_tok ? (probs_tok[(size_t) e * probs_stride_e] * dot_e) : dot_e;
        }

        // Uniform across the warp: `active` depends only on (row0, token_idx).
        acc = warp_reduce_sum<warp_size>(acc);
    }

    if constexpr (e_warps > 1) {
        // Every thread in the block participates unconditionally in __syncthreads() (safe for odd nrows_x).
        __shared__ float smem[2][e_warps];
        if (threadIdx.x == 0) {
            smem[threadIdx.z][threadIdx.y] = acc;
        }
        __syncthreads();
        if (active && threadIdx.y == 0 && threadIdx.x == 0) {
            float total = smem[threadIdx.z][0];
#pragma unroll
            for (int w = 1; w < e_warps; ++w) {
                total += smem[threadIdx.z][w];
            }
            if (prior) {
                total += prior[(size_t) token_idx * stride_col_prior + row0];
            }
            dst[(size_t) token_idx * stride_col_dst + row0] = total;
        }
    } else {
        if (active && threadIdx.x == 0) {
            if (prior) {
                acc += prior[(size_t) token_idx * stride_col_prior + row0];
            }
            dst[(size_t) token_idx * stride_col_dst + row0] = acc;
        }
    }
}

template <ggml_type type>
static void mul_mat_vec_q_moe_reduce_launch(
        const void * vx, const void * vy, const int32_t * ids,
        const float * probs, const float * prior, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t n_experts, const uint32_t n_expert_used,
        const uint32_t nchannels_y, const uint32_t ncols_dst,
        const uint32_t stride_row_x, const size_t stride_channel_x_bytes,
        const uint32_t stride_channel_y, const uint32_t stride_col_y,
        const uint32_t ids_stride,
        const uint32_t probs_stride_e, const uint32_t probs_stride_t,
        const uint32_t stride_col_prior, const uint32_t stride_col_dst,
        const int warp_size, cudaStream_t stream) {
    if (ncols_dst == 1u) {
        if (nrows_x <= 2048u && n_expert_used >= 4u) {
            constexpr uint32_t row_warps = 2u;
            constexpr int      e_warps   = 2;
            const uint32_t nblocks = (nrows_x + row_warps - 1u) / row_warps;
            const dim3 block_nums(nblocks, 1u, 1u);
            const dim3 block_dims((unsigned int) warp_size, (unsigned int) e_warps, row_warps);
            GGML_ASSERT(block_dims.x * block_dims.y * block_dims.z <= 512u);
            mul_mat_vec_q_moe_reduce<type, true, e_warps><<<block_nums, block_dims, 0, stream>>>(
                vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used,
                nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes,
                stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t,
                stride_col_prior, stride_col_dst);
        } else {
            constexpr uint32_t row_warps = 4u;
            constexpr int      e_warps   = 1;
            const uint32_t nblocks = (nrows_x + row_warps - 1u) / row_warps;
            const dim3 block_nums(nblocks, 1u, 1u);
            const dim3 block_dims((unsigned int) warp_size, 1u, row_warps);
            GGML_ASSERT(block_dims.x * block_dims.y * block_dims.z <= 512u);
            mul_mat_vec_q_moe_reduce<type, true, e_warps><<<block_nums, block_dims, 0, stream>>>(
                vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used,
                nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes,
                stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t,
                stride_col_prior, stride_col_dst);
        }
    } else {
        constexpr int e_warps = 1;
        const uint32_t row_warps = ncols_dst < 4u ? (4u / ncols_dst) : 1u;
        const uint32_t nblocks = (nrows_x + row_warps - 1u) / row_warps;
        const dim3 block_nums(nblocks, 1u, 1u);
        const dim3 block_dims((unsigned int) warp_size, ncols_dst, row_warps);
        GGML_ASSERT(block_dims.x * block_dims.y * block_dims.z <= 512u);
        mul_mat_vec_q_moe_reduce<type, false, e_warps><<<block_nums, block_dims, 0, stream>>>(
            vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used,
            nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes,
            stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t,
            stride_col_prior, stride_col_dst);
    }
}

static void mul_mat_vec_q_moe_reduce_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids,
        const float * probs, const float * prior, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x,
        const uint32_t n_experts, const uint32_t n_expert_used,
        const uint32_t nchannels_y, const uint32_t ncols_dst,
        const uint32_t stride_row_x, const size_t stride_channel_x_bytes,
        const uint32_t stride_channel_y, const uint32_t stride_col_y,
        const uint32_t ids_stride,
        const uint32_t probs_stride_e, const uint32_t probs_stride_t,
        const uint32_t stride_col_prior, const uint32_t stride_col_dst,
        const int warp_size, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q1_0>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q2_0>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q4_0>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q4_1>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q5_0>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q5_1>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q8_0>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_MXFP4>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_NVFP4>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q2_K>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q3_K>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q4_K>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q5_K>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_Q6_K>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_IQ2_XXS>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_IQ2_XS>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_IQ2_S>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_IQ3_XXS>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_IQ1_S>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_IQ1_M>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_IQ4_NL>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_IQ4_XS>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_moe_reduce_launch<GGML_TYPE_IQ3_S>(vx, vy, ids, probs, prior, dst, ncols_x, nrows_x, n_experts, n_expert_used, nchannels_y, ncols_dst, stride_row_x, stride_channel_x_bytes, stride_channel_y, stride_col_y, ids_stride, probs_stride_e, probs_stride_t, stride_col_prior, stride_col_dst, warp_size, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

static void mmvq_clear_src0_padding(const ggml_tensor * src0, cudaStream_t stream) {
    if (src0->buffer && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }
}

static char * mmvq_quantize_src1_q8_1(
        ggml_backend_cuda_context &  ctx,
        const ggml_type              src0_type,
        const ggml_tensor *          src1,
        ggml_cuda_pool_alloc<char> & local_alloc,
        cudaStream_t                 stream) {
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    const size_t  src1_q8_1_size = (size_t) ne13 * (size_t) ne12 * (size_t) ne11 *
                                   (size_t) ne10_padded * sizeof(block_q8_1) / QK8_1;

    const bool req_need_sum = ggml_cuda_q8_1_type_needs_sum(src0_type);
    bool reuse_hit = false;
    bool quantize_with_sum = req_need_sum;
    char * src1_q8_1 = nullptr;

    if (ne11 >= 1 && ne11 <= MMVQ_MAX_BATCH_SIZE &&
        ne12 >= 1 && ne12 <= MMVQ_MAX_BATCH_SIZE &&
        ne13 >= 1 && ne13 <= MMVQ_MAX_BATCH_SIZE &&
        ne11 * ne12 * ne13 <= MMVQ_MAX_BATCH_SIZE) {
        src1_q8_1 = (char *) ggml_cuda_activation_quant_reuse_acquire(
            ctx, src1, GGML_CUDA_ACTIVATION_QUANT_Q8_1, src1_q8_1_size,
            req_need_sum, reuse_hit, quantize_with_sum);
    }
    if (src1_q8_1 == nullptr) {
        src1_q8_1 = local_alloc.alloc(src1_q8_1_size);
        quantize_with_sum = req_need_sum;
    }
    if (!reuse_hit) {
        const size_t  ts_src1 = ggml_type_size(src1->type);
        const int64_t s11     = src1->nb[1] / ts_src1;
        const int64_t s12     = src1->nb[2] / ts_src1;
        const int64_t s13     = src1->nb[3] / ts_src1;
        const ggml_type quant_type = quantize_with_sum ? GGML_TYPE_Q8_0 : src0_type;
        quantize_row_q8_1_cuda((const float *) src1->data, nullptr, src1_q8_1, quant_type,
            ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
    } else {
        static std::atomic<bool> reuse_logged{false};
        if (!reuse_logged.exchange(true)) {
            GGML_LOG_DEBUG("ggml_cuda: byte-exact Q8_1 activation quantization reuse active for %s\n", src1->name);
        }
    }
    return src1_q8_1;
}

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr;
    const bool has_ids = ids != nullptr;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
        constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
        constexpr int vdr                   = get_vdr_mmvq(type);
        const int     blocks_per_row_x      = ncols_x / qk;
        const int     blocks_per_iter_1warp = vdr * warp_size / qi;
        const int     nwarps                = calc_nwarps(type, c_ncols_dst, table_id);
        bool          use                   = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // The dedicated MoE kernel does not consume fusion arguments. Preserve
    // gate/activation/bias work by using the generic fused kernel when needed.
    if (has_ids && !has_fusion) {
        // MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, cc, warp_size, nchannels_dst, stream);
        return;
    }

    switch (ncols_dst) {
        case 1: {
            constexpr int c_ncols_dst = 1;

            bool use_small_k = should_use_small_k(c_ncols_dst);
            if constexpr (type == GGML_TYPE_Q4_K) {
                if (!use_small_k && ggml_cuda_q4k_mmvq_row_pack_enabled()) {
                    use_small_k = true;
                    static std::atomic<bool> logged{false};
                    if (!logged.exchange(true)) {
                        std::fprintf(stderr, "ggml_cuda: Q4_K MMVQ row packing active\n");
                    }
                }
            }

            if (use_small_k) {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                        nsamples_dst, warp_size, table_id, true);
                mul_mat_vec_q_switch_fusion_runtime<type, c_ncols_dst, true>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            } else {
                std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst,
                                                                        nsamples_dst, warp_size, table_id);
                mul_mat_vec_q_switch_fusion_runtime<type, c_ncols_dst>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion_runtime<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                  channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                  sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                  dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion_runtime<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                  channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                  sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                  dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion_runtime<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                  channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                  sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                  dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion_runtime<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                  channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                  sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                  dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion_runtime<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                  channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                  sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                  dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion_runtime<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                  channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                  sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                  dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion_runtime<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                  channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                  sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                  dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
            break;
    }

    GGML_UNUSED(has_fusion);
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream);
            break;
        default:
            GGML_ABORT("fatal error");
            break;
    }
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        GGML_ASSERT( !ids || dst->ne[2] == 1);
        GGML_ASSERT(  ids || dst->ne[1] == 1);

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        fusion_local.glu_op = fusion->glu_op;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    mmvq_clear_src0_padding(src0, stream);

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1_local(ctx.pool());
    char * src1_q8_1 = mmvq_quantize_src1_q8_1(ctx, src0->type, src1, src1_q8_1_local, stream);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream);
}

void ggml_cuda_mul_mat_vec_q_moe_reduce(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * ids,
        const ggml_tensor * probs,
        const ggml_tensor * prior,
        ggml_tensor * dst) {
    GGML_ASSERT(src0 != nullptr && src1 != nullptr && ids != nullptr && dst != nullptr);
    GGML_ASSERT(ggml_cuda_mmvq_type_supported(src0->type));
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type  == GGML_TYPE_I32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!probs || probs->type == GGML_TYPE_F32);
    GGML_ASSERT(!prior || prior->type == GGML_TYPE_F32);

    const size_t ts_src0 = ggml_type_size(src0->type);
    GGML_ASSERT(src0->nb[0] == ts_src0);
    GGML_ASSERT(src1->nb[0] == sizeof(float));
    GGML_ASSERT(ids->nb[0]  == sizeof(int32_t));
    GGML_ASSERT(dst->nb[0]  == sizeof(float));
    GGML_ASSERT(!probs || probs->nb[0] == sizeof(float));
    GGML_ASSERT(!prior || prior->nb[0] == sizeof(float));

    const int64_t ncols_x       = src0->ne[0];
    const int64_t nrows_x       = src0->ne[1];
    const int64_t n_experts     = src0->ne[2];
    const int64_t n_expert_used = ids->ne[0];
    const int64_t ncols_dst     = ids->ne[1];
    const int64_t nchannels_y   = src1->ne[1];

    GGML_ASSERT(ncols_x > 0 && ncols_x % ggml_blck_size(src0->type) == 0);
    GGML_ASSERT(nrows_x > 0 && dst->ne[0] == nrows_x && dst->ne[1] == ncols_dst);
    GGML_ASSERT(src0->ne[3] == 1 && src1->ne[3] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1);
    GGML_ASSERT(n_experts > 0 && n_expert_used >= 2 && n_expert_used <= GGML_CUDA_MOE_REDUCE_MAX_EXPERTS);
    GGML_ASSERT(ncols_dst >= 1 && ncols_dst <= MMVQ_MAX_BATCH_SIZE);
    GGML_ASSERT(nchannels_y == 1 || nchannels_y == n_expert_used);

    cudaStream_t stream = ctx.stream();
    mmvq_clear_src0_padding(src0, stream);

    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    ggml_cuda_pool_alloc<char> src1_q8_1_local(ctx.pool());
    char * src1_q8_1 = mmvq_quantize_src1_q8_1(ctx, src0->type, src1, src1_q8_1_local, stream);

    const uint32_t stride_row_x           = (uint32_t) (src0->nb[1] / ts_src0);
    const size_t   stride_channel_x_bytes = src0->nb[2];
    const uint32_t stride_channel_y       = (uint32_t) (ne10_padded / QK8_1);
    const uint32_t stride_col_y           = (uint32_t) (nchannels_y * stride_channel_y);
    const uint32_t ids_stride             = (uint32_t) (ids->nb[1] / sizeof(int32_t));
    const uint32_t probs_stride_e         = probs ? (uint32_t) (probs->nb[1] / sizeof(float)) : 0u;
    const uint32_t probs_stride_t         = probs ? (uint32_t) (probs->nb[2] / sizeof(float)) : 0u;
    const uint32_t stride_col_prior       = prior ? (uint32_t) (prior->nb[1] / sizeof(float)) : 0u;
    const uint32_t stride_col_dst         = (uint32_t) (dst->nb[1] / sizeof(float));

    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    mul_mat_vec_q_moe_reduce_switch_type(
        src0->data, src0->type, src1_q8_1,
        (const int32_t *) ids->data,
        probs ? (const float *) probs->data : nullptr,
        prior ? (const float *) prior->data : nullptr,
        (float *) dst->data,
        (uint32_t) ncols_x, (uint32_t) nrows_x,
        (uint32_t) n_experts, (uint32_t) n_expert_used,
        (uint32_t) nchannels_y, (uint32_t) ncols_dst,
        stride_row_x, stride_channel_x_bytes,
        stride_channel_y, stride_col_y,
        ids_stride, probs_stride_e, probs_stride_t,
        stride_col_prior, stride_col_dst,
        warp_size, stream);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}

#ifdef GGML_SSD_CUDA_EXECUTOR
extern "C" bool ggml_cuda_moe_stream_mmvf_dev(
    int, const void *, int64_t, int64_t, size_t, const float *, float *, int64_t, cudaStream_t);
// n rows of ne00 floats, one after another, quantized to Q8_1 as a product against src0_type weights takes them: each
// row padded to MATRIX_ROW_PADDING.
extern "C" bool ggml_cuda_moe_stream_mmvq_quantize_dev(
    int src0_type_int,
    const float *d_src1_f32,
    int64_t ne00,
    int64_t n,
    void *d_src1_q8,
    cudaStream_t stream) {
    if (!d_src1_f32 || !d_src1_q8 || ne00 <= 0 || n <= 0) {
        return false;
    }
    quantize_row_q8_1_cuda(d_src1_f32, nullptr, d_src1_q8, (ggml_type) src0_type_int,
            ne00, ne00, n * ne00, n * ne00, GGML_PAD(ne00, MATRIX_ROW_PADDING), n, 1, 1, stream);
    return cudaGetLastError() == cudaSuccess;
}

// d_dst (ne01 floats) = d_src0 (ne01 rows of ne00 values, nb01 bytes apart) times one row that
// ggml_cuda_moe_stream_mmvq_quantize_dev quantized.
extern "C" bool ggml_cuda_moe_stream_mmvq_q8_dev(
    int src0_type_int,
    const void *d_src0,
    int64_t ne01,
    int64_t ne00,
    size_t nb01,
    const void *d_src1_q8,
    float *d_dst,
    cudaStream_t stream) {
    const ggml_type t0 = (ggml_type) src0_type_int;
    if (!d_src0 || !d_src1_q8 || !d_dst || ne01 <= 0 || ne00 <= 0) {
        return false;
    }

    ggml_cuda_mm_fusion_args_device fusion_local{};
    const int stride_row_x = nb01 / ggml_type_size(t0);
    const int stride_col_y = GGML_PAD(ne00, MATRIX_ROW_PADDING) / QK8_1;

    mul_mat_vec_q_switch_type(
        d_src0, t0, (const char *) d_src1_q8, nullptr, fusion_local, d_dst,
        ne00, ne01, 1, stride_row_x, stride_col_y, ne01,
        1, 1, 1, 1, 1, 1,
        1, 1, 1, 1, 1, 0, stream);

    return cudaGetLastError() == cudaSuccess;
}

extern "C" bool ggml_cuda_moe_stream_mmvq_dev(
    int src0_type_int,
    const void *d_src0,
    int64_t ne01,
    int64_t ne00,
    size_t nb01,
    const float *d_src1_f32,
    void *d_src1_q8,
    float *d_dst,
    cudaStream_t stream) {
    const ggml_type t0 = (ggml_type) src0_type_int;
    if (t0 == GGML_TYPE_BF16 || t0 == GGML_TYPE_F16) {
        return ggml_cuda_moe_stream_mmvf_dev(src0_type_int, d_src0, ne01, ne00, nb01, d_src1_f32, d_dst, 1, stream);
    }
    return ggml_cuda_moe_stream_mmvq_quantize_dev(src0_type_int, d_src1_f32, ne00, 1, d_src1_q8, stream) &&
        ggml_cuda_moe_stream_mmvq_q8_dev(src0_type_int, d_src0, ne01, ne00, nb01, d_src1_q8, d_dst, stream);
}

// The weight types ggml_cuda_moe_stream_mmvq_dev computes: the quantized ones of mul_mat_vec_q_switch_type (against
// a Q8_1 input) and the floating ones it hands to mmvf.  Keep in step with that switch.
extern "C" bool ggml_cuda_moe_stream_mmvq_supports(int src0_type_int) {
    switch ((ggml_type) src0_type_int) {
        case GGML_TYPE_BF16:    case GGML_TYPE_F16:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q1_0:    case GGML_TYPE_Q4_0:    case GGML_TYPE_Q4_1:    case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:    case GGML_TYPE_Q8_0:    case GGML_TYPE_MXFP4:   case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:    case GGML_TYPE_Q3_K:    case GGML_TYPE_Q4_K:    case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:    case GGML_TYPE_IQ2_XXS: case GGML_TYPE_IQ2_XS:  case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS: case GGML_TYPE_IQ1_S:   case GGML_TYPE_IQ1_M:   case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:  case GGML_TYPE_IQ3_S:
            return true;
        default:
            return false;
    }
}

void ggml_cuda_moe_stream_mmvq(
        ggml_type type, const void * x, int64_t ncols, int64_t nrows, int64_t stride_row_x,
        const void * y, int64_t n, float * dst, cudaStream_t stream) {
    // the operand's layout is that of ggml_cuda_mul_mat_vec_q without ids: n rows of padded Q8_1 blocks
    const int64_t s11 = GGML_PAD(ncols, MATRIX_ROW_PADDING) / QK8_1;
    const int64_t s01 = stride_row_x;
    const int64_t s02 = s01 * nrows, s12 = n * s11, s2 = n * nrows;
    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        x, type, y, nullptr, fusion_local, dst, ncols,
        nrows, n, s01, s11, nrows,
        1, 1, 1, s02, s12, s2,
        1, 1, s02, s12, s2, 0, stream);
}

extern "C" bool ggml_cuda_moe_stream_mmvq_rows_dev(
    int src0_type_int,
    const void *d_src0,
    int64_t ne01,
    int64_t ne00,
    size_t nb01,
    const float *d_src1_f32,
    void *d_src1_q8,
    const int32_t *d_x_ids,
    int64_t cne1,
    float *d_dst,
    cudaStream_t stream) {
    const ggml_type t0 = (ggml_type) src0_type_int;
    if (!d_src0 || !d_src1_f32 || !d_src1_q8 || !d_x_ids || !d_dst || ne01 <= 0 || ne00 <= 0 || cne1 <= 0 || cne1 > MMVQ_MAX_BATCH_SIZE) {
        return false;
    }

    const int64_t src1_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    quantize_row_q8_1_cuda(d_src1_f32, nullptr, d_src1_q8, t0,
            ne00, ne00, ne00 * cne1, ne00 * cne1, src1_padded, cne1, 1, 1, stream);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    ggml_cuda_mm_fusion_args_device fusion_local{};
    const int stride_row_x = nb01 / ggml_type_size(t0);
    const int stride_col_y = src1_padded / QK8_1;
    const int stride_col_dst = ne01;

    mul_mat_vec_q_switch_type(
        d_src0, t0, (const char *) d_src1_q8, d_x_ids, fusion_local, d_dst,
        ne00, ne01, cne1, stride_row_x, stride_col_y, stride_col_dst,
        1, 1, 1, 1, stride_col_y, ne01,
        1, 1, 1, 1, 1, 1, stream);

    return cudaGetLastError() == cudaSuccess;
}

extern "C" bool ggml_cuda_moe_stream_mmvq_batch_dev(
    int src0_type_int,
    const void *d_src0,
    int64_t ne01,
    int64_t ne00,
    const float *d_src1_f32,
    void *d_src1_q8,
    float *d_dst,
    const int32_t *d_x_ids,
    int64_t n_active,
    int64_t src0_stride,
    cudaStream_t stream) {
    if (n_active <= 0) {
        return false;
    }
    if (src0_stride <= 0) {
        return false;
    }

    const int64_t src1_padded = GGML_PAD(ne00, MATRIX_ROW_PADDING);
    const int64_t src1_q8_row_bytes = src1_padded * (int64_t) sizeof(block_q8_1) / QK8_1;
    std::vector<int32_t> h_x_ids(n_active);
    if (cudaMemcpyAsync(h_x_ids.data(), d_x_ids, (size_t) n_active * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        return false;
    }

    for (int64_t k = 0; k < n_active; ++k) {
        if (h_x_ids[k] < 0) {
            return false;
        }
        const void *d_src0_row = (const char *) d_src0 + (size_t) h_x_ids[k] * (size_t) src0_stride;
        const float *d_src1_row = d_src1_f32 + k * ne00;
        void *d_src1_q8_row = (char *) d_src1_q8 + (size_t) k * src1_q8_row_bytes;
        float *d_dst_row = d_dst + k * ne01;
        const size_t nb01 = (size_t) ne00 * ggml_type_size((ggml_type) src0_type_int) / ggml_blck_size((ggml_type) src0_type_int);
        if (!ggml_cuda_moe_stream_mmvq_dev(src0_type_int, d_src0_row, ne01, ne00, nb01, d_src1_row, d_src1_q8_row, d_dst_row, stream)) {
            return false;
        }
    }
    return true;
}
#endif // GGML_SSD_CUDA_EXECUTOR

size_t ggml_cuda_mul_mat_vec_q_pool_size(const ggml_tensor * src1) {
    const int64_t ne10_padded = GGML_PAD(src1->ne[0], MATRIX_ROW_PADDING);
    return ggml_cuda_pool_alloc_size(src1->ne[3] * src1->ne[2] * src1->ne[1] * ne10_padded * sizeof(block_q8_1) / QK8_1);
}
