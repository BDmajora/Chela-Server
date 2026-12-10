// SPDX-License-Identifier: Apache-2.0
#include "types.glsl"

layout (binding = 0) readonly buffer Q { float data_q[]; };
#if defined(DATA_K_F32)
layout (binding = 1) readonly buffer K { float data_k[]; };
#elif defined(DATA_K_F16)
layout (binding = 1) readonly buffer K { float16_t data_k[]; };
#else
layout (binding = 1) readonly buffer K { uint16_t data_k[]; };
#endif
layout (binding = 2) readonly buffer W { float data_w[]; };
layout (binding = 3) readonly buffer M { float16_t data_m[]; };
layout (binding = 4) writeonly buffer D { float data_d[]; };

layout (push_constant) uniform parameter {
    uint n_embd;
    uint n_head;
    uint n_tokens;
    uint n_kv;
    uint n_stream;
    uint nem3;
    uint sq1;
    uint sq2;
    uint sq3;
    uint sk2;
    uint sk3;
    uint sw1;
    uint sw3;
    uint sm1;
    uint sm3;
    uint sd1;
    uint sd3;
    uint off_qk;
    uint off_wm;
    uint off_d;
} p;

float li_load_k1(uint base, uint d) {
#if defined(DATA_K_F32)
    return data_k[base + d];
#elif defined(DATA_K_F16)
    return float(data_k[base + d]);
#elif defined(DATA_K_BF16)
    return bf16_to_fp32(uint(data_k[base + d]));
#elif defined(DATA_K_Q8_0)
    const uint ib = d >> 5;
    const uint iq = d & 31u;
    const uint blk = base + ib * 17u;
    const float sc = unpackHalf2x16(uint(data_k[blk])).x;
    const uint w16 = uint(data_k[blk + 1u + (iq >> 1)]);
    const int qv = bitfieldExtract(int(w16), int((iq & 1u) << 3), 8);
    return float(qv) * sc;
#endif
}

vec4 li_load_k4(uint base, uint d) {
#if defined(DATA_K_F32)
    return vec4(data_k[base + d], data_k[base + d + 1u], data_k[base + d + 2u], data_k[base + d + 3u]);
#elif defined(DATA_K_F16)
    return vec4(
        float(data_k[base + d]),
        float(data_k[base + d + 1u]),
        float(data_k[base + d + 2u]),
        float(data_k[base + d + 3u]));
#elif defined(DATA_K_BF16)
    return vec4(
        bf16_to_fp32(uint(data_k[base + d])),
        bf16_to_fp32(uint(data_k[base + d + 1u])),
        bf16_to_fp32(uint(data_k[base + d + 2u])),
        bf16_to_fp32(uint(data_k[base + d + 3u])));
#elif defined(DATA_K_Q8_0)
    const uint ib = d >> 5;
    const uint iq = d & 31u;
    const uint blk = base + ib * 17u;
    const float sc = unpackHalf2x16(uint(data_k[blk])).x;
    const uint w0 = uint(data_k[blk + 1u + (iq >> 1)]);
    const uint w1 = uint(data_k[blk + 2u + (iq >> 1)]);
    return vec4(
        float(bitfieldExtract(int(w0), 0, 8)),
        float(bitfieldExtract(int(w0), 8, 8)),
        float(bitfieldExtract(int(w1), 0, 8)),
        float(bitfieldExtract(int(w1), 8, 8))) * sc;
#endif
}
