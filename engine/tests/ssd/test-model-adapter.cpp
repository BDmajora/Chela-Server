// SPDX-License-Identifier: Apache-2.0
// Real tensor metadata/ggml layout predicates; no payload or device execution.
#include "ssd/model-adapter.h"
#include "llama-hparams.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>

namespace {
size_t comparisons = 0;
#define CHECK(value) do { if (!(value)) { \
    std::fprintf(stderr, "check failed at %s:%d: %s\n", __FILE__, __LINE__, #value); std::abort(); \
} } while (0)

ggml_tensor tensor(ggml_type type, int64_t columns, int64_t rows, int64_t experts) {
    ggml_tensor value{};
    value.type = type;
    value.ne[0] = columns; value.ne[1] = rows; value.ne[2] = experts; value.ne[3] = 1;
    value.nb[0] = ggml_type_size(type);
    value.nb[1] = ggml_row_size(type, columns);
    value.nb[2] = value.nb[1] * rows;
    value.nb[3] = value.nb[2] * experts;
    return value;
}

struct fixture {
    ggml_tensor up = tensor(GGML_TYPE_MXFP4, 256, 512, 4);
    ggml_tensor gate = up;
    ggml_tensor down = tensor(GGML_TYPE_MXFP4, 512, 256, 4);
    ggml_tensor norm = tensor(GGML_TYPE_F32, 256, 4, 1);

    llama_ssd::expert_inputs inputs() const {
        return {true, true, &up, &gate, &down, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            256, 1, true, false, false, false, &norm, 1e-5f, 0.0f};
    }
};

// Frozen acceptance expressions from main b3904ade6's shared graph callsite,
// and those of qwen4exp and qwen35moe: SiLU-gated experts, up and gate of one
// type, no post norm required. DeepSeek's once required MXFP4 experts (the GPU
// tier's hand engine); it takes any format now, as the others do. Keep this
// independent of the extracted requirement flags and validator.
bool baseline_accepts(llm_arch arch, float clamp, const llama_ssd::expert_inputs & in) {
    const bool layout = in.backend_available && in.runtime_available && in.up && in.gate && in.down &&
        ggml_is_contiguous(in.up) && ggml_is_contiguous(in.gate) && ggml_is_contiguous(in.down) &&
        ggml_are_same_shape(in.up, in.gate) && in.up->ne[3] == 1 &&
        in.down->ne[3] == 1 && in.down->ne[0] == in.up->ne[1] &&
        in.down->ne[1] == in.n_embd && in.up->ne[0] == in.n_embd &&
        in.down->ne[2] == in.up->ne[2] &&
        !in.gate_up && !in.gate_up_bias && !in.gate_input_bias &&
        !in.up_bias && !in.gate_bias && !in.down_bias &&
        !in.up_scale && !in.gate_scale && !in.down_scale &&
        !in.weight_before_ffn && !in.has_lora;
    const bool deepseek = layout && arch == LLM_ARCH_DEEPSEEK41 &&
        in.gate_matches_model && std::isfinite(clamp) && clamp > 1e-6f;
    const bool muse = layout && arch == LLM_ARCH_MUSE_SPARK && in.gate_matches_model && in.post_norm;
    const bool qwen = layout && (arch == LLM_ARCH_QWEN4EXP || arch == LLM_ARCH_QWEN35MOE) && in.gate_matches_model;
    return deepseek || muse || qwen;
}

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(a)) == 0; }

bool compare(llm_arch arch, float clamp, const llama_ssd::expert_inputs & in, int layer = 0) {
    llama_hparams hparams{};
    hparams.swiglu_clamp_exp[0] = clamp;
    const auto requirements = llama_ssd::describe_experts(arch, hparams, layer);
    const auto actual = llama_ssd::validate_experts(requirements, in);
    const float old_clamp = arch == LLM_ARCH_DEEPSEEK41 && layer >= 0 ? clamp : 0.0f;
    CHECK(actual.accepted() == baseline_accepts(arch, old_clamp, in));
    ++comparisons;
    if (actual.accepted()) {
        const auto & out = actual.execution;
        CHECK(out.activation == (arch == LLM_ARCH_DEEPSEEK41 ? llama_ssd::expert_activation::swiglu_clamp :
            llama_ssd::expert_activation::swiglu));
        CHECK(same_bits(out.clamp, old_clamp));
        CHECK(out.post_norm == (in.post_norm != nullptr));
        CHECK(same_bits(out.post_norm_eps, in.post_norm_eps));
        CHECK(same_bits(out.routed_scale, in.routed_scale == 0.0f ? 1.0f : in.routed_scale));
        CHECK(actual.refusal == llama_ssd::expert_refusal::none);
        CHECK(llama_ssd::describe_refusal(actual.refusal).empty());
    } else {
        CHECK(actual.refusal != llama_ssd::expert_refusal::none);
        CHECK(!llama_ssd::describe_refusal(actual.refusal).empty());
    }
    return actual.accepted();
}

void model_and_numeric_boundaries() {
    fixture f;
    auto in = f.inputs();
    CHECK(compare(LLM_ARCH_DEEPSEEK41, 7.0f, in));
    CHECK(compare(LLM_ARCH_MUSE_SPARK, 0.0f, in));
    CHECK(compare(LLM_ARCH_QWEN4EXP, 0.0f, in));
    CHECK(compare(LLM_ARCH_QWEN35MOE, 0.0f, in));
    CHECK(!compare(LLM_ARCH_GPT2, 7.0f, in));
    const float limits[] = {-INFINITY, -1.0f, -0.0f, 0.0f, 1e-6f,
        std::nextafter(1e-6f, INFINITY), 1.0f, INFINITY, std::numeric_limits<float>::quiet_NaN()};
    for (float limit : limits) {
        compare(LLM_ARCH_DEEPSEEK41, limit, in);
        CHECK(compare(LLM_ARCH_MUSE_SPARK, limit, in));
        CHECK(compare(LLM_ARCH_QWEN4EXP, limit, in)); // no clamp: the layer limit is not read
        CHECK(compare(LLM_ARCH_QWEN35MOE, limit, in)); // no clamp: the layer limit is not read
    }
    CHECK(!compare(LLM_ARCH_DEEPSEEK41, 7.0f, in, -1));
    CHECK(compare(LLM_ARCH_MUSE_SPARK, 7.0f, in, -1));
    CHECK(compare(LLM_ARCH_QWEN4EXP, 7.0f, in, -1));
    CHECK(compare(LLM_ARCH_QWEN35MOE, 7.0f, in, -1));
    llama_hparams layers{};
    layers.swiglu_clamp_exp[0] = 3.0f;
    layers.swiglu_clamp_exp[1] = 9.0f;
    CHECK(llama_ssd::describe_experts(LLM_ARCH_DEEPSEEK41, layers, 0).clamp == 3.0f);
    CHECK(llama_ssd::describe_experts(LLM_ARCH_DEEPSEEK41, layers, 1).clamp == 9.0f);
    for (float scale : limits) {
        in.routed_scale = scale;
        in.post_norm_eps = scale; // Preserve the backend's existing validation boundary.
        CHECK(compare(LLM_ARCH_DEEPSEEK41, 7.0f, in));
        CHECK(compare(LLM_ARCH_MUSE_SPARK, 7.0f, in));
        CHECK(compare(LLM_ARCH_QWEN4EXP, 7.0f, in));
        CHECK(compare(LLM_ARCH_QWEN35MOE, 7.0f, in));
    }
    in = f.inputs(); in.post_norm = nullptr;
    CHECK(compare(LLM_ARCH_DEEPSEEK41, 7.0f, in)); // optional for DeepSeek
    CHECK(!compare(LLM_ARCH_MUSE_SPARK, 7.0f, in));
    CHECK(compare(LLM_ARCH_QWEN4EXP, 7.0f, in));
    CHECK(compare(LLM_ARCH_QWEN35MOE, 7.0f, in));
    for (int tokens : {1, 2, 32}) {
        for (bool prefill : {false, true}) {
            in = f.inputs(); in.n_tokens = tokens; in.prefill = prefill;
            CHECK(compare(LLM_ARCH_DEEPSEEK41, 7.0f, in));
            CHECK(compare(LLM_ARCH_MUSE_SPARK, 7.0f, in));
            CHECK(compare(LLM_ARCH_QWEN4EXP, 7.0f, in));
            CHECK(compare(LLM_ARCH_QWEN35MOE, 7.0f, in));
        }
    }
}

// Routed experts as each Qwen model loads them: separate up/gate and down,
// no post norm. qwen4exp (Qwen3.8-Flash-Next) has Q8_0 [2560, 640, 512];
// qwen35moe (Qwen3.6-35B-A3B, Unsloth UD-Q4_K_XL) has Q4_K up/gate
// [2048, 512, 256] and Q5_K down. The fused gate_up form, per-expert scales
// and LoRA stay on the graph.
void qwen_experts(llm_arch arch, ggml_type up_gate, ggml_type down, int64_t n_embd, int64_t n_ff,
        int64_t n_expert) {
    fixture f;
    f.up = f.gate = tensor(up_gate, n_embd, n_ff, n_expert);
    f.down = tensor(down, n_ff, n_embd, n_expert);
    auto in = f.inputs();
    in.n_embd = n_embd; in.post_norm = nullptr; in.post_norm_eps = 0.0f; in.routed_scale = 1.0f;
    CHECK(compare(arch, 0.0f, in));
    const auto accepted = llama_ssd::validate_experts(llama_ssd::describe_experts(arch, llama_hparams{}, 0), in);
    CHECK(accepted.accepted() && accepted.execution.activation == llama_ssd::expert_activation::swiglu &&
        !accepted.execution.post_norm && accepted.execution.routed_scale == 1.0f);
    for (int prefill = 0; prefill < 2; ++prefill) {
        auto batch = in; batch.n_tokens = 512; batch.prefill = prefill;
        CHECK(compare(arch, 0.0f, batch));
    }
    const ggml_tensor gate_up = tensor(up_gate, n_embd, 2 * n_ff, n_expert);
    const ggml_tensor scale = tensor(GGML_TYPE_F32, n_expert, 1, 1);
    auto fused = in; fused.up = nullptr; fused.gate = nullptr; fused.gate_up = &gate_up;
    const auto fused_ok = llama_ssd::validate_experts(llama_ssd::describe_experts(arch, llama_hparams{}, 0), fused);
    CHECK(fused_ok.accepted() && fused_ok.execution.activation == llama_ssd::expert_activation::swiglu);
    ++comparisons;
    fused = in; fused.gate_up = &gate_up;
    CHECK(!compare(arch, 0.0f, fused));
    using member = const ggml_tensor * llama_ssd::expert_inputs::*;
    for (member field : {&llama_ssd::expert_inputs::up_scale, &llama_ssd::expert_inputs::gate_scale,
            &llama_ssd::expert_inputs::down_scale}) {
        auto scaled = in; scaled.*field = &scale;
        CHECK(!compare(arch, 0.0f, scaled));
    }
    auto lora = in; lora.has_lora = true;
    CHECK(!compare(arch, 0.0f, lora));
    auto gelu = in; gelu.gate_matches_model = false;
    CHECK(!compare(arch, 0.0f, gelu));
    const ggml_type other_type = up_gate == GGML_TYPE_Q4_K ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K;
    const ggml_tensor other = tensor(other_type, n_embd, n_ff, n_expert);
    auto mixed = in; mixed.gate = &other;
    CHECK(compare(arch, 0.0f, mixed)); // the executor checks the gate's type
}

void kimi_k3_quantized_experts(llm_arch arch) {
    const auto requirements = llama_ssd::describe_experts(arch, llama_hparams{}, 1);
    for (const auto up : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS}) {
        for (const auto down : {GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_XXS}) {
            fixture f;
            f.up = f.gate = tensor(up, 3584, 3072, 896);
            f.down = tensor(down, 3072, 3584, 896);
            auto in = f.inputs();
            in.n_embd = 3584;
            in.post_norm = nullptr;
            for (int tokens : {1, 16}) {
                in.n_tokens = tokens;
                in.prefill = tokens > 1;
                const auto validated = llama_ssd::validate_experts(requirements, in);
                CHECK(validated.accepted() && validated.execution.activation == llama_ssd::expert_activation::situ);
                ++comparisons;
            }
            in.gate_matches_model = false;
            CHECK(llama_ssd::validate_experts(requirements, in).refusal == llama_ssd::expert_refusal::incompatible_gate);
            ++comparisons;
        }
    }
}

void ungated_relu_sqr_admission() {
    using refusal = llama_ssd::expert_refusal;
    llama_hparams hparams{};
    const auto nemotron_req = llama_ssd::describe_experts(LLM_ARCH_NEMOTRON_H_MOE, hparams, 0);
    CHECK(nemotron_req.quantization == llama_ssd::expert_quantization::executor_checked);
    CHECK(nemotron_req.activation == llama_ssd::expert_activation::relu_sqr);
    CHECK(nemotron_req.clamp == 0.0f && !nemotron_req.finite_clamp && !nemotron_req.require_post_norm);

    const auto ergo_req = llama_ssd::describe_experts(LLM_ARCH_ERGO, hparams, 0);
    CHECK(ergo_req.quantization == llama_ssd::expert_quantization::executor_checked);
    CHECK(ergo_req.activation == llama_ssd::expert_activation::relu_sqr);
    CHECK(ergo_req.clamp == 0.0f && !ergo_req.finite_clamp && ergo_req.require_post_norm);

    fixture f;
    auto in = f.inputs();
    in.gate = nullptr;
    in.post_norm = nullptr;
    in.post_norm_eps = 0.0f;
    for (bool prefill : {false, true}) {
        auto run = in;
        run.prefill = prefill;
        run.n_tokens = prefill ? 16 : 1;
        const auto ok = llama_ssd::validate_experts(nemotron_req, run);
        CHECK(ok.accepted() && ok.execution.activation == llama_ssd::expert_activation::relu_sqr &&
            !ok.execution.post_norm && ok.execution.routed_scale == 1.0f);
        ++comparisons;
    }
    auto with_gate = in;
    with_gate.gate = &f.gate;
    CHECK(llama_ssd::validate_experts(nemotron_req, with_gate).refusal == refusal::layout);

    const ggml_tensor gate_up = tensor(GGML_TYPE_MXFP4, 256, 1024, 4);
    auto with_gate_up = in;
    with_gate_up.up = nullptr;
    with_gate_up.gate_up = &gate_up;
    CHECK(llama_ssd::validate_experts(nemotron_req, with_gate_up).refusal == refusal::layout);

    const ggml_tensor scale = tensor(GGML_TYPE_F32, 4, 1, 1);
    auto with_up_scale = in;
    with_up_scale.up_scale = &scale;
    CHECK(llama_ssd::validate_experts(nemotron_req, with_up_scale).refusal == refusal::extra_parameters);

    const ggml_tensor bad_norm = tensor(GGML_TYPE_F32, 256, 3, 1);
    auto with_bad_norm = in;
    with_bad_norm.post_norm = &bad_norm;
    CHECK(llama_ssd::validate_experts(nemotron_req, with_bad_norm).refusal == refusal::layout);

    auto with_wrong_gate = in;
    with_wrong_gate.gate_matches_model = false;
    CHECK(llama_ssd::validate_experts(nemotron_req, with_wrong_gate).refusal == refusal::incompatible_gate);

    CHECK(!llama_ssd::validate_experts(ergo_req, in).accepted());
    auto ergo_ok = in;
    ergo_ok.post_norm = &f.norm;
    ergo_ok.post_norm_eps = 1e-5f;
    const auto validated_ergo = llama_ssd::validate_experts(ergo_req, ergo_ok);
    CHECK(validated_ergo.accepted() && validated_ergo.execution.activation == llama_ssd::expert_activation::relu_sqr &&
        validated_ergo.execution.post_norm);
    comparisons += 6;
}

void layout_refusals() {
    fixture f;
    using member = const ggml_tensor * llama_ssd::expert_inputs::*;
    for (member field : {&llama_ssd::expert_inputs::up, &llama_ssd::expert_inputs::gate,
            &llama_ssd::expert_inputs::down}) {
        auto in = f.inputs(); in.*field = nullptr;
        CHECK(!compare(LLM_ARCH_DEEPSEEK41, 7.0f, in));
        CHECK(!compare(LLM_ARCH_MUSE_SPARK, 7.0f, in));
        CHECK(!compare(LLM_ARCH_QWEN4EXP, 7.0f, in));
        CHECK(!compare(LLM_ARCH_QWEN35MOE, 7.0f, in));
    }
    for (member field : {&llama_ssd::expert_inputs::gate_up, &llama_ssd::expert_inputs::gate_up_bias,
            &llama_ssd::expert_inputs::gate_input_bias, &llama_ssd::expert_inputs::up_bias,
            &llama_ssd::expert_inputs::gate_bias, &llama_ssd::expert_inputs::down_bias,
            &llama_ssd::expert_inputs::up_scale, &llama_ssd::expert_inputs::gate_scale,
            &llama_ssd::expert_inputs::down_scale}) {
        auto in = f.inputs(); in.*field = &f.up;
        CHECK(!compare(LLM_ARCH_DEEPSEEK41, 7.0f, in));
        CHECK(!compare(LLM_ARCH_MUSE_SPARK, 7.0f, in));
        CHECK(!compare(LLM_ARCH_QWEN4EXP, 7.0f, in));
        CHECK(!compare(LLM_ARCH_QWEN35MOE, 7.0f, in));
    }
    using flag = bool llama_ssd::expert_inputs::*;
    for (flag field : {&llama_ssd::expert_inputs::backend_available,
            &llama_ssd::expert_inputs::runtime_available, &llama_ssd::expert_inputs::gate_matches_model,
            &llama_ssd::expert_inputs::weight_before_ffn, &llama_ssd::expert_inputs::has_lora}) {
        auto in = f.inputs(); in.*field = !(in.*field);
        CHECK(!compare(LLM_ARCH_DEEPSEEK41, 7.0f, in));
        CHECK(!compare(LLM_ARCH_MUSE_SPARK, 7.0f, in));
        CHECK(!compare(LLM_ARCH_QWEN4EXP, 7.0f, in));
        CHECK(!compare(LLM_ARCH_QWEN35MOE, 7.0f, in));
    }
    for (int defect = 0; defect < 8; ++defect) {
        fixture bad;
        switch (defect) {
            case 0: bad.up.nb[1] *= 2; break;
            case 1: bad.gate.nb[1] *= 2; break;
            case 2: bad.down.nb[1] *= 2; break;
            case 3: bad.gate = tensor(GGML_TYPE_MXFP4, 256, 256, 4); break;
            case 4: bad.down = tensor(GGML_TYPE_MXFP4, 256, 256, 4); break;
            case 5: bad.down = tensor(GGML_TYPE_MXFP4, 512, 512, 4); break;
            case 6: bad.down = tensor(GGML_TYPE_MXFP4, 512, 256, 3); break;
            case 7: bad.up.ne[3] = bad.gate.ne[3] = 2; break;
        }
        CHECK(!compare(LLM_ARCH_DEEPSEEK41, 7.0f, bad.inputs()));
        CHECK(!compare(LLM_ARCH_MUSE_SPARK, 7.0f, bad.inputs()));
        CHECK(!compare(LLM_ARCH_QWEN4EXP, 7.0f, bad.inputs()));
        CHECK(!compare(LLM_ARCH_QWEN35MOE, 7.0f, bad.inputs()));
    }
}

void quantization_contract() {
    const ggml_type types[] = {GGML_TYPE_MXFP4, GGML_TYPE_Q8_0, GGML_TYPE_BF16,
        GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_F16, GGML_TYPE_F32};
    for (ggml_type up : types) {
        for (ggml_type gate : types) {
            for (ggml_type down : types) {
                fixture f;
                f.up = tensor(up, 256, 512, 4);
                f.gate = tensor(gate, 256, 512, 4);
                f.down = tensor(down, 512, 256, 4);
                compare(LLM_ARCH_DEEPSEEK41, 7.0f, f.inputs());
                compare(LLM_ARCH_MUSE_SPARK, 7.0f, f.inputs());
                compare(LLM_ARCH_QWEN4EXP, 7.0f, f.inputs());
                compare(LLM_ARCH_QWEN35MOE, 7.0f, f.inputs());
            }
        }
    }
    // No process/layer-wide format restriction is added by model admission.
    // CUDA residency's separate, inherited cross-layer restriction is unchanged.
    fixture first, next;
    first.up = first.gate = tensor(GGML_TYPE_Q4_K, 256, 512, 4);
    first.down = tensor(GGML_TYPE_Q5_K, 512, 256, 4);
    next.up = next.gate = tensor(GGML_TYPE_Q8_0, 256, 512, 4);
    next.down = tensor(GGML_TYPE_Q4_K, 512, 256, 4);
    CHECK(compare(LLM_ARCH_MUSE_SPARK, 0.0f, first.inputs()));
    CHECK(compare(LLM_ARCH_MUSE_SPARK, 0.0f, next.inputs()));
    CHECK(compare(LLM_ARCH_MUSE_SPARK, 0.0f, first.inputs()));
}
llama_ssd::expert_refusal refusal_of(llm_arch arch, const llama_ssd::expert_inputs & in, float clamp = 7.0f) {
    llama_hparams hparams{};
    hparams.swiglu_clamp_exp[0] = clamp;
    return llama_ssd::validate_experts(llama_ssd::describe_experts(arch, hparams, 0), in).refusal;
}

// A single defect names itself, so a person sees the requirement their model missed.
void refusal_reasons() {
    using refusal = llama_ssd::expert_refusal;
    fixture f;
    const auto good = f.inputs();
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, good) == refusal::none);
    CHECK(refusal_of(LLM_ARCH_QWEN3NEXT, good) == refusal::none);
    CHECK(refusal_of(LLM_ARCH_GPT2, good) == refusal::unsupported_model);
    auto in = good; in.backend_available = false;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::no_executor);
    in = good; in.runtime_available = false;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::no_executor);
    in = good; in.down = nullptr;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::layout);
    in = good; in.gate_up = &f.up;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::layout);
    CHECK(refusal_of(LLM_ARCH_QWEN3NEXT, in) == refusal::layout);
    in = good; in.up_bias = &f.up;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::extra_parameters);
    in = good; in.down_scale = &f.up;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::extra_parameters);
    in = good; in.weight_before_ffn = true;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::extra_parameters);
    in = good; in.has_lora = true;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::lora);
    in = good; in.gate_matches_model = false;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::incompatible_gate);
    // a decode ubatch of several rows (a draft to verify): the decode runs each row as one token
    in = good; in.n_tokens = 2;
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, in) == refusal::none);
    CHECK(refusal_of(LLM_ARCH_DEEPSEEK41, good, 0.0f) == refusal::invalid_clamp);
    in = good; in.post_norm = nullptr;
    CHECK(refusal_of(LLM_ARCH_MUSE_SPARK, in) == refusal::missing_post_norm);
}

// DeepSeek-V4.1-Flash Q3_K_M as published: Q3_K up and gate, Q4_K down in most layers; Qwen3.8-Flash-Next UD-IQ1_S
// layer 18: IQ2_XXS up, IQ2_S gate, Q2_0 down. The model adds no type rule, so up and gate of different types pass
// admission: the executor that runs them checks their types.
void different_up_and_gate_types_pass_admission() {
    fixture f;
    f.up = f.gate = tensor(GGML_TYPE_Q3_K, 256, 512, 4);
    f.down = tensor(GGML_TYPE_Q4_K, 512, 256, 4);
    llama_hparams hparams{};
    hparams.swiglu_clamp_exp[0] = 7.0f;
    const auto qwen_next = llama_ssd::describe_experts(LLM_ARCH_QWEN3NEXT, hparams, 0);
    CHECK(llama_ssd::validate_experts(qwen_next, f.inputs()).accepted());
    const auto deepseek = llama_ssd::describe_experts(LLM_ARCH_DEEPSEEK41, hparams, 0);
    CHECK(llama_ssd::validate_experts(deepseek, f.inputs()).accepted());
    f.gate = tensor(GGML_TYPE_Q4_K, 256, 512, 4);
    CHECK(llama_ssd::validate_experts(deepseek, f.inputs()).accepted());

    fixture qwen;
    qwen.up = tensor(GGML_TYPE_IQ2_XXS, 256, 512, 4);
    qwen.gate = tensor(GGML_TYPE_IQ2_S, 256, 512, 4);
    qwen.down = tensor(GGML_TYPE_Q2_0, 512, 256, 4);
    CHECK(llama_ssd::validate_experts(llama_ssd::describe_experts(LLM_ARCH_QWEN4EXP, hparams, 0), qwen.inputs()).accepted());
}

void standard_silu_moe_admission() {
    using refusal = llama_ssd::expert_refusal;
    const llm_arch admitted[] = {
        LLM_ARCH_AFMOE,
        LLM_ARCH_ARCTIC,
        LLM_ARCH_BAILINGMOE,
        LLM_ARCH_BAILINGMOE2,
        LLM_ARCH_COHERE2MOE,
        LLM_ARCH_DBRX,
        LLM_ARCH_DEEPSEEK,
        LLM_ARCH_DEEPSEEK2,
        LLM_ARCH_DEEPSEEK2OCR,
        LLM_ARCH_DEEPSEEK32,
        LLM_ARCH_DOTS1,
        LLM_ARCH_ERNIE4_5_MOE,
        LLM_ARCH_EXAONE_MOE,
        LLM_ARCH_GLM4_MOE,
        LLM_ARCH_GLM_DSA,
        LLM_ARCH_GRANITE,
        LLM_ARCH_GRANITE_HYBRID,
        LLM_ARCH_GRANITE_MOE,
        LLM_ARCH_HUNYUAN_MOE,
        LLM_ARCH_HY_V3,
        LLM_ARCH_JAMBA,
        LLM_ARCH_KIMI_LINEAR,
        LLM_ARCH_LFM2MOE,
        LLM_ARCH_LLADA_MOE,
        LLM_ARCH_LLAMA,
        LLM_ARCH_MIMO2,
        LLM_ARCH_MINICPM,
        LLM_ARCH_MINICPM5_MOE,
        LLM_ARCH_MINIMAX_M2,
        LLM_ARCH_MISTRAL3,
        LLM_ARCH_MISTRAL4,
        LLM_ARCH_MISTRAL_LARGE4,
        LLM_ARCH_OLMOE,
        LLM_ARCH_PHIMOE,
        LLM_ARCH_QWEN2MOE,
        LLM_ARCH_QWEN35MOE,
        LLM_ARCH_QWEN3MOE,
        LLM_ARCH_QWEN3NEXT,
        LLM_ARCH_QWEN3VLMOE,
        LLM_ARCH_QWEN4EXP,
        LLM_ARCH_RND1,
    };
    fixture f;
    f.up = f.gate = tensor(GGML_TYPE_Q4_K, 256, 512, 8);
    f.down = tensor(GGML_TYPE_Q5_K, 512, 256, 8);
    auto base = f.inputs();
    base.post_norm = nullptr;
    base.post_norm_eps = 0.0f;
    const ggml_tensor gate_up = tensor(GGML_TYPE_Q4_K, 256, 1024, 8);
    const ggml_tensor scale = tensor(GGML_TYPE_F32, 8, 1, 1);

    llama_hparams empty_hparams{};
    llama_hparams moe_hparams{};
    moe_hparams.n_expert = 8;
    for (const llm_arch arch : admitted) {
        // Callers probing architecture support may pass zero-initialized hparams (n_expert == 0) or layer == -1.
        for (const auto & hp : {empty_hparams, moe_hparams}) {
            for (int layer : {-1, 0}) {
                const auto req = llama_ssd::describe_experts(arch, hp, layer);
                CHECK(req.quantization == llama_ssd::expert_quantization::executor_checked);
                CHECK(req.activation == llama_ssd::expert_activation::swiglu);
                CHECK(req.clamp == 0.0f && !req.finite_clamp && !req.require_post_norm);
                ++comparisons;
            }
        }
        const auto req = llama_ssd::describe_experts(arch, moe_hparams, 0);
        for (bool prefill : {false, true}) {
            auto in = base;
            in.prefill = prefill;
            in.n_tokens = prefill ? 16 : 1;
            const auto ok = llama_ssd::validate_experts(req, in);
            CHECK(ok.accepted() && ok.execution.activation == llama_ssd::expert_activation::swiglu &&
                !ok.execution.post_norm && ok.execution.routed_scale == 1.0f);
            ++comparisons;
        }
        auto fused_only = base;
        fused_only.up = nullptr;
        fused_only.gate = nullptr;
        fused_only.gate_up = &gate_up;
        const auto fused_res = llama_ssd::validate_experts(req, fused_only);
        CHECK(fused_res.accepted() && fused_res.execution.activation == llama_ssd::expert_activation::swiglu);
        ++comparisons;

        auto fused_extra = base;
        fused_extra.gate_up = &gate_up;
        CHECK(llama_ssd::validate_experts(req, fused_extra).refusal == refusal::layout);

        auto fused_with_up = fused_only;
        fused_with_up.up = &f.up;
        CHECK(llama_ssd::validate_experts(req, fused_with_up).refusal == refusal::layout);

        auto fused_with_gate = fused_only;
        fused_with_gate.gate = &f.gate;
        CHECK(llama_ssd::validate_experts(req, fused_with_gate).refusal == refusal::layout);

        const ggml_tensor odd_gate_up = tensor(GGML_TYPE_Q4_K, 256, 1025, 8);
        auto fused_odd = fused_only;
        fused_odd.gate_up = &odd_gate_up;
        CHECK(llama_ssd::validate_experts(req, fused_odd).refusal == refusal::layout);

        ggml_tensor noncontig_gate_up = gate_up;
        noncontig_gate_up.nb[1] *= 2;
        auto fused_noncontig = fused_only;
        fused_noncontig.gate_up = &noncontig_gate_up;
        CHECK(llama_ssd::validate_experts(req, fused_noncontig).refusal == refusal::layout);

        const ggml_tensor bias = tensor(GGML_TYPE_F32, 1024, 8, 1);
        auto fused_biased = fused_only;
        fused_biased.gate_up_bias = &bias;
        CHECK(llama_ssd::validate_experts(req, fused_biased).refusal == refusal::extra_parameters);

        using member = const ggml_tensor * llama_ssd::expert_inputs::*;
        for (member field : {&llama_ssd::expert_inputs::up_scale, &llama_ssd::expert_inputs::gate_scale,
                &llama_ssd::expert_inputs::down_scale}) {
            auto scaled = base;
            scaled.*field = &scale;
            CHECK(llama_ssd::validate_experts(req, scaled).refusal == refusal::extra_parameters);
        }
        auto wrong_gate = base;
        wrong_gate.gate_matches_model = false;
        CHECK(llama_ssd::validate_experts(req, wrong_gate).refusal == refusal::incompatible_gate);
    }

    // Unsupported activations, non-standard routing/tensor contracts, and embedding/dense-only archs
    // remain explicitly refused.
    const llm_arch excluded[] = {
        LLM_ARCH_BAILINGMOE3,
        LLM_ARCH_GEMMA4,
        LLM_ARCH_OPENAI_MOE,
        LLM_ARCH_LLAMA4,
        LLM_ARCH_GROK,
        LLM_ARCH_SMALLTHINKER,
        LLM_ARCH_GROVEMOE,
        LLM_ARCH_STEP35,
        LLM_ARCH_BERT,
        LLM_ARCH_NOMIC_BERT_MOE,
        LLM_ARCH_NEMOTRON_H,
        LLM_ARCH_LFM2,
        LLM_ARCH_PHI3,
        LLM_ARCH_LLAMA_EMBED,
        LLM_ARCH_GPT2,
    };
    for (const llm_arch arch : excluded) {
        CHECK(llama_ssd::describe_experts(arch, moe_hparams, 0).activation == llama_ssd::expert_activation::unsupported);
        CHECK(refusal_of(arch, base) == refusal::unsupported_model);
        CHECK(refusal_of(arch, f.inputs()) == refusal::unsupported_model);
        ++comparisons;
    }
}

void hy_v4_optional_swiglu_clamp() {
    using refusal = llama_ssd::expert_refusal;
    fixture f;
    auto in = f.inputs();
    in.post_norm = nullptr;
    in.post_norm_eps = 0.0f;

    llama_hparams unclamped{};
    const auto probe_req = llama_ssd::describe_experts(LLM_ARCH_HY_V4, unclamped, -1);
    CHECK(probe_req.activation == llama_ssd::expert_activation::swiglu && !probe_req.finite_clamp);
    const auto layer_unclamped = llama_ssd::validate_experts(llama_ssd::describe_experts(LLM_ARCH_HY_V4, unclamped, 0), in);
    CHECK(layer_unclamped.accepted() && layer_unclamped.execution.activation == llama_ssd::expert_activation::swiglu &&
        layer_unclamped.execution.clamp == 0.0f);

    llama_hparams clamped{};
    clamped.swiglu_clamp_exp[0] = 7.0f;
    const auto layer_clamped = llama_ssd::validate_experts(llama_ssd::describe_experts(LLM_ARCH_HY_V4, clamped, 0), in);
    CHECK(layer_clamped.accepted() && layer_clamped.execution.activation == llama_ssd::expert_activation::swiglu_clamp &&
        layer_clamped.execution.clamp == 7.0f);

    for (float bad : {INFINITY, -INFINITY, std::numeric_limits<float>::quiet_NaN()}) {
        llama_hparams invalid{};
        invalid.swiglu_clamp_exp[0] = bad;
        CHECK(llama_ssd::validate_experts(llama_ssd::describe_experts(LLM_ARCH_HY_V4, invalid, 0), in).refusal == refusal::invalid_clamp);
    }
    comparisons += 6;
}
} // namespace

int main() {
    model_and_numeric_boundaries();
    qwen_experts(LLM_ARCH_QWEN4EXP, GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, 2560, 640, 512);
    qwen_experts(LLM_ARCH_QWEN35MOE, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, 2048, 512, 256);
    kimi_k3_quantized_experts(LLM_ARCH_KIMI_K3);
    kimi_k3_quantized_experts(LLM_ARCH_KIMI_K31);
    ungated_relu_sqr_admission();
    hy_v4_optional_swiglu_clamp();
    layout_refusals();
    quantization_contract();
    refusal_reasons();
    different_up_and_gate_types_pass_admission();
    standard_silu_moe_admission();
    std::printf("model adapter: %zu frozen acceptance/descriptor comparisons passed\n", comparisons);
}
