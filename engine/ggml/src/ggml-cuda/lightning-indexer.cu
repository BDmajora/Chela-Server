// SPDX-License-Identifier: Apache-2.0
#include "lightning-indexer.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>

// K_TYPE: 0=F32, 1=F16, 2=BF16, 3=Q8_0
template <int K_TYPE>
static __device__ __forceinline__ float li_load_k1(const char * k_row, int d) {
    if constexpr (K_TYPE == 0) {
        return ((const float *) k_row)[d];
    } else if constexpr (K_TYPE == 1) {
        return __half2float(((const half *) k_row)[d]);
    } else if constexpr (K_TYPE == 2) {
        const uint16_t bits = ((const uint16_t *) k_row)[d];
        return __uint_as_float(uint32_t(bits) << 16);
    } else {
        const block_q8_0 * blk = (const block_q8_0 *) k_row + (d >> 5);
        return __half2float(blk->d) * float(blk->qs[d & 31]);
    }
}

template <int K_TYPE>
static __device__ __forceinline__ float4 li_load_k4(const char * k_row, int d) {
    if constexpr (K_TYPE == 0) {
        const float * p = (const float *) k_row + d;
        return make_float4(p[0], p[1], p[2], p[3]);
    } else if constexpr (K_TYPE == 1) {
        const half * p = (const half *) k_row + d;
        return make_float4(__half2float(p[0]), __half2float(p[1]), __half2float(p[2]), __half2float(p[3]));
    } else if constexpr (K_TYPE == 2) {
        const uint16_t * p = (const uint16_t *) k_row + d;
        return make_float4(
            __uint_as_float(uint32_t(p[0]) << 16),
            __uint_as_float(uint32_t(p[1]) << 16),
            __uint_as_float(uint32_t(p[2]) << 16),
            __uint_as_float(uint32_t(p[3]) << 16));
    } else {
        const block_q8_0 * blk = (const block_q8_0 *) k_row + (d >> 5);
        const int iq = d & 31;
        const float sc = __half2float(blk->d);
        return make_float4(
            float(blk->qs[iq + 0]) * sc,
            float(blk->qs[iq + 1]) * sc,
            float(blk->qs[iq + 2]) * sc,
            float(blk->qs[iq + 3]) * sc);
    }
}

template <int K_TYPE, int NWARPS>
static __global__ void lightning_indexer_vec_kernel(
        const char * __restrict__ q,
        const char * __restrict__ k,
        const char * __restrict__ w,
        const char * __restrict__ m,
              char * __restrict__ dst,
        const int n_embd,
        const int n_head,
        const int n_tokens,
        const int n_kv,
        const int n_stream,
        const int nem3,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk2, const size_t nbk3,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3,
        const size_t nbd1, const size_t nbd3) {
    const int ik = (int) blockIdx.x;
    if (ik >= n_kv) {
        return;
    }

    const int lane = (int) threadIdx.x;
    const int warp = (int) threadIdx.y;
    const int64_t n_ts = (int64_t) n_tokens * n_stream;

    __shared__ float s_sum[NWARPS];

    for (int64_t ts = blockIdx.y; ts < n_ts; ts += gridDim.y) {
        const int t  = (int) (ts % n_tokens);
        const int s  = (int) (ts / n_tokens);
        const int sm = s % nem3;

        const half * m_row = (const half *) (m + (size_t) t * nbm1 + (size_t) sm * nbm3);
        const float m_val = __half2float(m_row[ik]);
        if (m_val == -INFINITY) {
            if (warp == 0 && lane == 0) {
                ((float *) (dst + (size_t) t * nbd1 + (size_t) s * nbd3))[ik] = -INFINITY;
            }
            continue;
        }

        const char  * k_row    = k + (size_t) ik * nbk2 + (size_t) s * nbk3;
        const char  * q_t_base = q + (size_t) t  * nbq2 + (size_t) s * nbq3;
        const float * w_row    = (const float *) (w + (size_t) t * nbw1 + (size_t) s * nbw3);

        float score = 0.0f;

        if (n_embd == 128) {
            const int d4 = lane * 4;
            const float4 k4 = li_load_k4<K_TYPE>(k_row, d4);
            for (int h = warp; h < n_head; h += NWARPS) {
                const float * qf = (const float *) (q_t_base + (size_t) h * nbq1) + d4;
                float qk = qf[0] * k4.x + qf[1] * k4.y + qf[2] * k4.z + qf[3] * k4.w;
                qk = warp_reduce_sum<WARP_SIZE>(qk);
                if (lane == 0) {
                    score += fmaxf(qk, 0.0f) * w_row[h];
                }
            }
        } else {
            for (int h = warp; h < n_head; h += NWARPS) {
                const float * qf = (const float *) (q_t_base + (size_t) h * nbq1);
                float partial = 0.0f;
                for (int d = lane; d < n_embd; d += WARP_SIZE) {
                    partial += qf[d] * li_load_k1<K_TYPE>(k_row, d);
                }
                const float qk = warp_reduce_sum<WARP_SIZE>(partial);
                if (lane == 0) {
                    score += fmaxf(qk, 0.0f) * w_row[h];
                }
            }
        }

        if constexpr (NWARPS == 1) {
            if (lane == 0) {
                ((float *) (dst + (size_t) t * nbd1 + (size_t) s * nbd3))[ik] = score + m_val;
            }
        } else {
            if (lane == 0) {
                s_sum[warp] = score;
            }
            __syncthreads();
            if (warp == 0 && lane == 0) {
                float total = 0.0f;
#pragma unroll
                for (int i = 0; i < NWARPS; ++i) {
                    total += s_sum[i];
                }
                ((float *) (dst + (size_t) t * nbd1 + (size_t) s * nbd3))[ik] = total + m_val;
            }
            __syncthreads();
        }
    }
}

// Tiled prefill kernel: 64 threads (8x8) compute a 32-token x 32-key tile (4x4 outputs per thread).
// Keeps K[32, n_embd] resident in shared memory across all heads. Requires n_embd <= 128 && (n_embd % 4) == 0.
template <int K_TYPE>
static __global__ void lightning_indexer_tile_kernel(
        const char * __restrict__ q,
        const char * __restrict__ k,
        const char * __restrict__ w,
        const char * __restrict__ m,
              char * __restrict__ dst,
        const int n_embd,
        const int n_head,
        const int n_tokens,
        const int n_kv,
        const int n_stream,
        const int nem3,
        const size_t nbq1, const size_t nbq2, const size_t nbq3,
        const size_t nbk2, const size_t nbk3,
        const size_t nbw1, const size_t nbw3,
        const size_t nbm1, const size_t nbm3,
        const size_t nbd1, const size_t nbd3) {
    __shared__ float s_k[32][132];
    __shared__ float s_q[32][36];
    __shared__ int   s_active;

    const int tx  = (int) threadIdx.x; // 0..7 -> 4 keys each
    const int ty  = (int) threadIdx.y; // 0..7 -> 4 tokens each
    const int tid = ty * 8 + tx;       // 0..63

    const int ik0 = (int) blockIdx.x * 32;
    const int64_t n_t_blk  = (n_tokens + 31) / 32;
    const int64_t n_ts_blk = n_t_blk * n_stream;
    const int n_embd4 = n_embd >> 2;

    for (int64_t tsb = blockIdx.y; tsb < n_ts_blk; tsb += gridDim.y) {
        const int t0 = (int) (tsb % n_t_blk) * 32;
        const int s  = (int) (tsb / n_t_blk);
        const int sm = s % nem3;

        float mv[4][4];
        bool local_active = false;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int t_g = t0 + ty * 4 + it;
            if (t_g < n_tokens) {
                const half * m_row = (const half *) (m + (size_t) t_g * nbm1 + (size_t) sm * nbm3);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ik_g = ik0 + tx * 4 + j;
                    const float v = (ik_g < n_kv) ? __half2float(m_row[ik_g]) : -INFINITY;
                    mv[it][j] = v;
                    if (v != -INFINITY) {
                        local_active = true;
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mv[it][j] = -INFINITY;
                }
            }
        }

        if (tid == 0) {
            s_active = 0;
        }
        __syncthreads();
        if (local_active) {
            atomicOr(&s_active, 1);
        }
        __syncthreads();

        if (s_active == 0) {
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int t_g = t0 + ty * 4 + it;
                if (t_g < n_tokens) {
                    float * d_row = (float *) (dst + (size_t) t_g * nbd1 + (size_t) s * nbd3);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int ik_g = ik0 + tx * 4 + j;
                        if (ik_g < n_kv) {
                            d_row[ik_g] = -INFINITY;
                        }
                    }
                }
            }
            __syncthreads();
            continue;
        }

        // Load K[32, n_embd] into s_k once for all heads
        const int total_k4 = 32 * n_embd4;
        for (int idx = tid; idx < total_k4; idx += 64) {
            const int kr  = idx / n_embd4;
            const int kc4 = idx % n_embd4;
            const int d   = kc4 << 2;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (ik0 + kr < n_kv) {
                const char * k_row = k + (size_t) (ik0 + kr) * nbk2 + (size_t) s * nbk3;
                v = li_load_k4<K_TYPE>(k_row, d);
            }
            *(float4 *) (&s_k[kr][d]) = v;
        }
        __syncthreads();

        float acc[4][4];
#pragma unroll
        for (int it = 0; it < 4; ++it) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc[it][j] = 0.0f;
            }
        }

        const char * q_s_base = q + (size_t) s * nbq3;
        const char * w_s_base = w + (size_t) s * nbw3;

        for (int h = 0; h < n_head; ++h) {
            float qk[4][4];
#pragma unroll
            for (int it = 0; it < 4; ++it) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    qk[it][j] = 0.0f;
                }
            }

            const char * q_hs_base = q_s_base + (size_t) h * nbq1;

            for (int d0 = 0; d0 < n_embd; d0 += 32) {
                const int d_len  = (n_embd - d0 < 32) ? (n_embd - d0) : 32;
                const int d_len4 = d_len >> 2;
                const int total_q4 = 32 * d_len4;

                for (int idx = tid; idx < total_q4; idx += 64) {
                    const int qr  = idx / d_len4;
                    const int qc4 = idx % d_len4;
                    const int d_off = qc4 << 2;
                    float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    if (t0 + qr < n_tokens) {
                        const float * qf = (const float *) (q_hs_base + (size_t) (t0 + qr) * nbq2) + d0 + d_off;
                        v = make_float4(qf[0], qf[1], qf[2], qf[3]);
                    }
                    *(float4 *) (&s_q[qr][d_off]) = v;
                }
                __syncthreads();

                for (int dd = 0; dd < d_len; dd += 4) {
                    const float4 q0 = *(const float4 *) (&s_q[ty * 4 + 0][dd]);
                    const float4 q1 = *(const float4 *) (&s_q[ty * 4 + 1][dd]);
                    const float4 q2 = *(const float4 *) (&s_q[ty * 4 + 2][dd]);
                    const float4 q3 = *(const float4 *) (&s_q[ty * 4 + 3][dd]);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float4 kv = *(const float4 *) (&s_k[tx * 4 + j][d0 + dd]);
                        qk[0][j] += q0.x * kv.x + q0.y * kv.y + q0.z * kv.z + q0.w * kv.w;
                        qk[1][j] += q1.x * kv.x + q1.y * kv.y + q1.z * kv.z + q1.w * kv.w;
                        qk[2][j] += q2.x * kv.x + q2.y * kv.y + q2.z * kv.z + q2.w * kv.w;
                        qk[3][j] += q3.x * kv.x + q3.y * kv.y + q3.z * kv.z + q3.w * kv.w;
                    }
                }
                __syncthreads();
            }

#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int t_g = t0 + ty * 4 + it;
                if (t_g < n_tokens) {
                    const float wh = ((const float *) (w_s_base + (size_t) t_g * nbw1))[h];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        acc[it][j] += fmaxf(qk[it][j], 0.0f) * wh;
                    }
                }
            }
        }

#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int t_g = t0 + ty * 4 + it;
            if (t_g < n_tokens) {
                float * d_row = (float *) (dst + (size_t) t_g * nbd1 + (size_t) s * nbd3);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int ik_g = ik0 + tx * 4 + j;
                    if (ik_g < n_kv) {
                        d_row[ik_g] = (mv[it][j] == -INFINITY) ? -INFINITY : (acc[it][j] + mv[it][j]);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int K_TYPE>
static void lightning_indexer_cuda_launch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2];
    const ggml_tensor * m = dst->src[3];

    const int n_embd   = (int) q->ne[0];
    const int n_head   = (int) q->ne[1];
    const int n_tokens = (int) q->ne[2];
    const int n_stream = (int) q->ne[3];
    const int n_kv     = (int) k->ne[2];
    const int nem3     = (int) m->ne[3];

    if (n_tokens == 0 || n_kv == 0 || n_stream == 0) {
        return;
    }

    const bool use_tile = (n_tokens >= 8 && n_embd <= 128 && (n_embd % 4) == 0);

    if (use_tile) {
        const int64_t n_t_blk  = (n_tokens + 31) / 32;
        const int64_t n_ts_blk = n_t_blk * n_stream;
        const dim3 grid_dims((unsigned int) ((n_kv + 31) / 32), (unsigned int) std::min<int64_t>(n_ts_blk, 65535), 1);
        const dim3 block_dims(8, 8, 1);

        lightning_indexer_tile_kernel<K_TYPE><<<grid_dims, block_dims, 0, ctx.stream()>>>(
            (const char *) q->data, (const char *) k->data, (const char *) w->data, (const char *) m->data,
            (char *) dst->data,
            n_embd, n_head, n_tokens, n_kv, n_stream, nem3,
            q->nb[1], q->nb[2], q->nb[3],
            k->nb[2], k->nb[3],
            w->nb[1], w->nb[3],
            m->nb[1], m->nb[3],
            dst->nb[1], dst->nb[3]);
    } else {
        const int64_t n_ts = (int64_t) n_tokens * n_stream;
        const dim3 grid_dims((unsigned int) n_kv, (unsigned int) std::min<int64_t>(n_ts, 65535), 1);

        if (n_head >= 16) {
            const dim3 block_dims(WARP_SIZE, 4, 1);
            lightning_indexer_vec_kernel<K_TYPE, 4><<<grid_dims, block_dims, 0, ctx.stream()>>>(
                (const char *) q->data, (const char *) k->data, (const char *) w->data, (const char *) m->data,
                (char *) dst->data,
                n_embd, n_head, n_tokens, n_kv, n_stream, nem3,
                q->nb[1], q->nb[2], q->nb[3],
                k->nb[2], k->nb[3],
                w->nb[1], w->nb[3],
                m->nb[1], m->nb[3],
                dst->nb[1], dst->nb[3]);
        } else {
            const dim3 block_dims(WARP_SIZE, 1, 1);
            lightning_indexer_vec_kernel<K_TYPE, 1><<<grid_dims, block_dims, 0, ctx.stream()>>>(
                (const char *) q->data, (const char *) k->data, (const char *) w->data, (const char *) m->data,
                (char *) dst->data,
                n_embd, n_head, n_tokens, n_kv, n_stream, nem3,
                q->nb[1], q->nb[2], q->nb[3],
                k->nb[2], k->nb[3],
                w->nb[1], w->nb[3],
                m->nb[1], m->nb[3],
                dst->nb[1], dst->nb[3]);
        }
    }
}

void ggml_cuda_op_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->src[1]->type) {
        case GGML_TYPE_F32:
            lightning_indexer_cuda_launch<0>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            lightning_indexer_cuda_launch<1>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            lightning_indexer_cuda_launch<2>(ctx, dst);
            break;
        case GGML_TYPE_Q8_0:
            lightning_indexer_cuda_launch<3>(ctx, dst);
            break;
        default:
            GGML_ABORT("fatal error: unsupported K type for GGML_OP_LIGHTNING_INDEXER");
    }
}
