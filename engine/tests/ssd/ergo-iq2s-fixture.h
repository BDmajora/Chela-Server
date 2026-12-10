// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ggml.h"
#include <algorithm>
#include <cmath>

#ifndef GGML_COMMON_DECL
#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#endif

constexpr int ergo_width = QK_K;
constexpr uint64_t ergo_role_bytes = size_t(ergo_width) * sizeof(block_iq2_s);
constexpr size_t ergo_elements = size_t(ergo_width) * ergo_width;

// One complete IQ2_S block per row. Decode it through the independent CPU
// format reader for the numerical reference.
inline void ergo_iq2s_matrix(block_iq2_s * blocks, float * reference, int salt, ggml_to_float_t dequantize) {
    for (int row = 0; row < ergo_width; ++row) {
        auto & block = blocks[row];
        block.d = 0x2200u;
        for (size_t i = 0; i < sizeof(block.qs); ++i) {
            block.qs[i] = uint8_t(117 + 41 * row + 89 * i + 11 * (row * i % 51) + 193 * salt);
        }
        for (size_t i = 0; i < sizeof(block.qh); ++i) {
            block.qh[i] = uint8_t(11 * row + 29 * i + 53 * salt);
            block.scales[i] = uint8_t(19 * row + 31 * i + 67 * salt);
        }
        dequantize(&block, reference + size_t(row) * ergo_width, ergo_width);
    }
}

inline void ergo_raw_output(const float * up, const float * down, const float * input, float * output) {
    float hidden[ergo_width] = {};
    for (int row = 0; row < ergo_width; ++row) {
        double dot = 0;
        for (int i = 0; i < ergo_width; ++i) { dot += double(up[row * ergo_width + i]) * input[i]; }
        const float positive = std::max(0.f, float(dot));
        hidden[row] = positive * positive;
    }
    for (int row = 0; row < ergo_width; ++row) {
        double dot = 0;
        for (int i = 0; i < ergo_width; ++i) { dot += double(down[row * ergo_width + i]) * hidden[i]; }
        output[row] = float(dot);
    }
}

inline double ergo_output_nmse(const float * output, const float * reference) {
    double error = 0, expected = 0;
    for (int i = 0; i < ergo_width; ++i) {
        const double delta = double(output[i]) - reference[i];
        error += delta * delta;
        expected += double(reference[i]) * reference[i];
    }
    return expected > 0 && std::isfinite(error) && std::isfinite(expected) ? error / expected : 1;
}
