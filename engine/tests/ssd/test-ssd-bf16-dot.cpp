// Verify ggml_vec_dot_bf16, ggml_vec_dot_bf16_2x and ggml_vec_dot_bf16_4x against an
// independent FP64 reference across edge lengths, alignments, value regimes and
// operand-order symmetry (shared weight row vs shared input row).
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
GGML_BACKEND_API void ggml_vec_dot_bf16_2x(int n, float * s,
        const ggml_bf16_t * x, const ggml_bf16_t * y0, const ggml_bf16_t * y1);
GGML_BACKEND_API void ggml_vec_dot_bf16_4x(int n, float * s,
        const ggml_bf16_t * x, const ggml_bf16_t * y0, const ggml_bf16_t * y1,
        const ggml_bf16_t * y2, const ggml_bf16_t * y3);
}

static void require(bool ok, const std::string & message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

static ggml_bf16_t bf16_bits(uint16_t bits) {
    ggml_bf16_t v;
    v.bits = bits;
    return v;
}

static double ref_dot_fp64(int n, const ggml_bf16_t * x, const ggml_bf16_t * y, double * l1_out) {
    double sum = 0.0;
    double l1 = 0.0;
    for (int i = 0; i < n; ++i) {
        const double prod = double(ggml_bf16_to_fp32(x[i])) * double(ggml_bf16_to_fp32(y[i]));
        sum += prod;
        l1 += std::abs(prod);
    }
    if (l1_out) {
        *l1_out = l1;
    }
    return sum;
}

static bool same_bits(float a, float b) {
    return std::memcmp(&a, &b, sizeof(float)) == 0;
}

static void check_case(ggml_vec_dot_t dot1, const char * label, int n,
        const ggml_bf16_t * x,
        const ggml_bf16_t * y0, const ggml_bf16_t * y1,
        const ggml_bf16_t * y2, const ggml_bf16_t * y3,
        bool strict_rel_ref) {
    const ggml_bf16_t * ys[4] = { y0, y1, y2, y3 };
    float single[4] = { NAN, NAN, NAN, NAN };
    float swapped[4] = { NAN, NAN, NAN, NAN };
    float pair[4] = { NAN, NAN, NAN, NAN };
    float quad[4] = { NAN, NAN, NAN, NAN };

    for (int k = 0; k < 4; ++k) {
        dot1(n, &single[k], 0, x, 0, ys[k], 0, 1);
        dot1(n, &swapped[k], 0, ys[k], 0, x, 0, 1);
    }
    ggml_vec_dot_bf16_2x(n, pair + 0, x, y0, y1);
    ggml_vec_dot_bf16_2x(n, pair + 2, x, y2, y3);
    ggml_vec_dot_bf16_4x(n, quad, x, y0, y1, y2, y3);

    for (int k = 0; k < 4; ++k) {
        double l1 = 0.0;
        const double ref = ref_dot_fp64(n, x, ys[k], &l1);
        const double scale = strict_rel_ref ? std::abs(ref) : std::max(std::abs(ref), l1);
        const double tol = 1e-5 + 1e-4 * scale;
        const std::string ctx = std::string(label) + " n=" + std::to_string(n) + " lane=" + std::to_string(k);

        require(std::isfinite(single[k]), ctx + ": 1x non-finite");
        require(std::isfinite(pair[k]), ctx + ": 2x non-finite");
        require(std::isfinite(quad[k]), ctx + ": 4x non-finite");
        require(std::isfinite(swapped[k]), ctx + ": swapped 1x non-finite");

        require(std::abs(double(single[k]) - ref) <= tol,
                ctx + ": 1x differs from FP64 reference (" + std::to_string(single[k]) + " vs " + std::to_string(ref) + ")");
        require(std::abs(double(pair[k]) - ref) <= tol,
                ctx + ": 2x differs from FP64 reference (" + std::to_string(pair[k]) + " vs " + std::to_string(ref) + ")");
        require(std::abs(double(quad[k]) - ref) <= tol,
                ctx + ": 4x differs from FP64 reference (" + std::to_string(quad[k]) + " vs " + std::to_string(ref) + ")");

        require(same_bits(pair[k], single[k]), ctx + ": 2x differs bitwise from 1x");
        require(same_bits(quad[k], single[k]), ctx + ": 4x differs bitwise from 1x");
        require(same_bits(swapped[k], single[k]), ctx + ": operand-swapped 1x differs bitwise");
    }
}

int main() {
    try {
        ggml_cpu_init();
        const auto * traits = ggml_get_type_traits_cpu(GGML_TYPE_BF16);
        require(traits && traits->vec_dot && traits->from_float && traits->vec_dot_type == GGML_TYPE_BF16,
                "BF16 CPU traits incomplete");

        const int lengths[] = {
            0, 1, 2, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 70, 96, 128, 512, 2048
        };
        std::mt19937 rng(20261206u);
        std::normal_distribution<float> normal_dist(0.0f, 0.5f);
        std::uniform_real_distribution<float> pos_dist(0.01f, 2.0f);
        std::uniform_real_distribution<float> neg_dist(-2.0f, -0.01f);

        const uint16_t special_bits[] = {
            0x0000u, // +0.0
            0x8000u, // -0.0
            0x0001u, // smallest +subnormal
            0x007fu, // largest +subnormal
            0x8001u, // smallest -subnormal
            0x807fu, // largest -subnormal
            0x3f80u, // +1.0
            0xbf80u, // -1.0
            0x3f00u, // +0.5
            0x4000u, // +2.0
            0xc000u, // -2.0
        };
        const float large_vals[] = {
            256.0f, -256.0f, 1024.0f, -1024.0f, 4096.0f, -4096.0f, 16384.0f, -16384.0f, 65536.0f, -65536.0f
        };
        const float large_pos_vals[] = {
            256.0f, 1024.0f, 4096.0f, 16384.0f, 65536.0f
        };
        // Large finite sentinels placed immediately before and after every slice to detect over-reads.
        const ggml_bf16_t sentinel = ggml_fp32_to_bf16(1.0e18f);

        size_t cases_checked = 0;
        for (int n : lengths) {
            // Allocate n + 2 so slice [1, n + 1) is 2-byte aligned (unaligned for 16/32/64B SIMD)
            // and flanked by sentinel values on both sides.
            std::vector<ggml_bf16_t> x(size_t(n) + 2, sentinel);
            std::vector<ggml_bf16_t> y[4];
            for (int k = 0; k < 4; ++k) {
                y[k].assign(size_t(n) + 2, sentinel);
            }

            // 1. Mixed-sign normal values (unaligned slice).
            for (int i = 0; i < n; ++i) {
                x[size_t(i) + 1] = ggml_fp32_to_bf16(normal_dist(rng));
                for (int k = 0; k < 4; ++k) {
                    y[k][size_t(i) + 1] = ggml_fp32_to_bf16(normal_dist(rng));
                }
            }
            check_case(traits->vec_dot, "mixed_normal_unaligned", n,
                    x.data() + 1, y[0].data() + 1, y[1].data() + 1, y[2].data() + 1, y[3].data() + 1, false);
            ++cases_checked;

            // 2. Positive-only values (strict relative check, zero cancellation).
            for (int i = 0; i < n; ++i) {
                x[size_t(i) + 1] = ggml_fp32_to_bf16(pos_dist(rng));
                for (int k = 0; k < 4; ++k) {
                    y[k][size_t(i) + 1] = ggml_fp32_to_bf16(pos_dist(rng));
                }
            }
            check_case(traits->vec_dot, "positive", n,
                    x.data() + 1, y[0].data() + 1, y[1].data() + 1, y[2].data() + 1, y[3].data() + 1, true);
            ++cases_checked;

            // 3. Negative-only values (strict relative check, positive products).
            for (int i = 0; i < n; ++i) {
                x[size_t(i) + 1] = ggml_fp32_to_bf16(neg_dist(rng));
                for (int k = 0; k < 4; ++k) {
                    y[k][size_t(i) + 1] = ggml_fp32_to_bf16(neg_dist(rng));
                }
            }
            check_case(traits->vec_dot, "negative", n,
                    x.data() + 1, y[0].data() + 1, y[1].data() + 1, y[2].data() + 1, y[3].data() + 1, true);
            ++cases_checked;

            // 4. Zeros, signed zeros, subnormals, and modest normals.
            const size_t n_special = sizeof(special_bits) / sizeof(special_bits[0]);
            for (int i = 0; i < n; ++i) {
                x[size_t(i) + 1] = bf16_bits(special_bits[(size_t(i) * 5u + 1u) % n_special]);
                for (int k = 0; k < 4; ++k) {
                    y[k][size_t(i) + 1] = bf16_bits(special_bits[(size_t(i) * 7u + size_t(k) * 3u) % n_special]);
                }
            }
            check_case(traits->vec_dot, "zeros_subnormals", n,
                    x.data() + 1, y[0].data() + 1, y[1].data() + 1, y[2].data() + 1, y[3].data() + 1, false);
            ++cases_checked;

            // 5. Large-magnitude mixed-sign values.
            const size_t n_large = sizeof(large_vals) / sizeof(large_vals[0]);
            for (int i = 0; i < n; ++i) {
                x[size_t(i) + 1] = ggml_fp32_to_bf16(large_vals[(size_t(i) * 3u) % n_large]);
                for (int k = 0; k < 4; ++k) {
                    y[k][size_t(i) + 1] = ggml_fp32_to_bf16(large_vals[(size_t(i) * 5u + size_t(k)) % n_large]);
                }
            }
            check_case(traits->vec_dot, "large_mixed", n,
                    x.data() + 1, y[0].data() + 1, y[1].data() + 1, y[2].data() + 1, y[3].data() + 1, false);
            ++cases_checked;

            // 6. Large-magnitude positive values (strict relative check).
            const size_t n_large_pos = sizeof(large_pos_vals) / sizeof(large_pos_vals[0]);
            for (int i = 0; i < n; ++i) {
                x[size_t(i) + 1] = ggml_fp32_to_bf16(large_pos_vals[(size_t(i) * 3u) % n_large_pos]);
                for (int k = 0; k < 4; ++k) {
                    y[k][size_t(i) + 1] = ggml_fp32_to_bf16(large_pos_vals[(size_t(i) * 2u + size_t(k)) % n_large_pos]);
                }
            }
            check_case(traits->vec_dot, "large_positive", n,
                    x.data() + 1, y[0].data() + 1, y[1].data() + 1, y[2].data() + 1, y[3].data() + 1, true);
            ++cases_checked;

            // 7. Signed-zero-only edge case.
            for (int i = 0; i < n; ++i) {
                x[size_t(i) + 1] = bf16_bits((i & 1) ? 0x8000u : 0x0000u);
                for (int k = 0; k < 4; ++k) {
                    y[k][size_t(i) + 1] = bf16_bits(((i + k) & 1) ? 0x0000u : 0x8000u);
                }
            }
            check_case(traits->vec_dot, "signed_zeros", n,
                    x.data() + 1, y[0].data() + 1, y[1].data() + 1, y[2].data() + 1, y[3].data() + 1, true);
            ++cases_checked;
        }

        std::printf("BF16_DOT_TEST_OK cases=%zu\n", cases_checked);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "BF16_DOT_TEST_FAILED: %s\n", error.what());
        return 1;
    }
}
