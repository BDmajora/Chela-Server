// SPDX-License-Identifier: Apache-2.0
// Regression tests for Qwen4 QSA compact pool_visible masks and tiled graph_max_nodes() sizing.

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "llama-context.h"
#include "llama-graph.h"
#include "llama-memory.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-adapter.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string_view>
#include <random>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int32_t kVocab     = 64;
constexpr int32_t kEosToken  = 62;
constexpr int32_t kEmbd      = 32;
constexpr int32_t kHeadK     = 32;
constexpr int32_t kHead      = 2;
constexpr int32_t kHeadKv    = 2;
constexpr int32_t kHcMult    = 2;
constexpr int32_t kHcLowRank = 8;
constexpr int32_t kExperts   = 2;
constexpr int32_t kExpertUse = 2;
constexpr int32_t kFfExp     = 16;
constexpr int32_t kFfShexp   = 16;
constexpr int32_t kSsmConv   = 4;
constexpr int32_t kSsmState  = 16;
constexpr int32_t kSsmGroups = 2;
constexpr int32_t kSsmDtRank = 4;
constexpr int32_t kIdxHead   = 4;
constexpr int32_t kKPool     = 4;

struct gguf_builder {
    gguf_context * ctx  = nullptr;
    ggml_context * gctx = nullptr;
    std::vector<std::vector<uint8_t>> storage;
    uint64_t rng = 0x123456789abcdef0ULL;

    gguf_builder() {
        ctx = gguf_init_empty();
        ggml_init_params gp = {
            /*.mem_size   =*/ 32 * 1024 * 1024,
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        gctx = ggml_init(gp);
    }

    ~gguf_builder() {
        if (ctx) {
            gguf_free(ctx);
        }
        if (gctx) {
            ggml_free(gctx);
        }
    }

    float next_uniform() {
        rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
        const uint32_t bits = (uint32_t) (rng >> 40);
        return (float) bits / (float) (1u << 24) * 2.0f - 1.0f;
    }

    void add_f32(const std::string & name, std::initializer_list<int64_t> dims, float scale, float offset = 0.0f) {
        int64_t ne[4] = { 1, 1, 1, 1 };
        int n_dims = 0;
        for (int64_t d : dims) {
            ne[n_dims++] = d;
        }
        ggml_tensor * t = ggml_new_tensor(gctx, GGML_TYPE_F32, n_dims, ne);
        ggml_set_name(t, name.c_str());

        const size_t n = (size_t) ggml_nelements(t);
        storage.emplace_back(n * sizeof(float));
        auto * dst = reinterpret_cast<float *>(storage.back().data());
        for (size_t i = 0; i < n; ++i) {
            dst[i] = offset + scale * next_uniform();
        }
        t->data = dst;
        gguf_add_tensor(ctx, t);
    }

    bool write(const std::filesystem::path & path) {
        return gguf_write_to_file(ctx, path.string().c_str(), false);
    }
};

void add_vocab(gguf_context * ctx) {
    std::vector<std::string> token_storage;
    std::vector<const char *> tokens;
    std::vector<int32_t> types;
    token_storage.reserve(kVocab);
    tokens.reserve(kVocab);
    types.reserve(kVocab);
    for (int i = 0; i < kVocab; ++i) {
        token_storage.push_back(i == kEosToken ? "<|im_end|>" : ("tok" + std::to_string(i)));
        types.push_back(i == kEosToken ? 3 : 1);
        tokens.push_back(token_storage.back().c_str());
    }
    const char * merges[] = { "t o" };
    gguf_set_val_str(ctx, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(ctx, "tokenizer.ggml.pre", "qwen4");
    gguf_set_arr_str(ctx, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str(ctx, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(ctx, "tokenizer.ggml.eos_token_id", (uint32_t) kEosToken);
    gguf_set_val_u32(ctx, "tokenizer.ggml.padding_token_id", (uint32_t) kEosToken);
    gguf_set_val_bool(ctx, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(ctx, "tokenizer.ggml.add_eos_token", false);
}

bool write_qwen4exp_qsa_gguf(
        const std::filesystem::path & path,
        int32_t n_layer,
        uint32_t n_ctx_train,
        int32_t idx_dim,
        uint32_t idx_top_k) {
    gguf_builder b;
    gguf_set_val_str(b.ctx, "general.architecture", "qwen4exp");
    gguf_set_val_str(b.ctx, "general.name", "tiny-qwen4exp-qsa");
    gguf_set_val_u32(b.ctx, "qwen4exp.context_length", n_ctx_train);
    gguf_set_val_u32(b.ctx, "qwen4exp.embedding_length", kEmbd);
    gguf_set_val_u32(b.ctx, "qwen4exp.block_count", (uint32_t) n_layer);
    gguf_set_val_u32(b.ctx, "qwen4exp.feed_forward_length", kEmbd);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_count", kExperts);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_used_count", kExpertUse);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_feed_forward_length", kFfExp);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_shared_feed_forward_length", kFfShexp);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.head_count", kHead);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.head_count_kv", kHeadKv);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.key_length", kHeadK);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.value_length", kHeadK);
    gguf_set_val_f32(b.ctx, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(b.ctx, "qwen4exp.rope.freq_base", 10000000.0f);
    gguf_set_val_u32(b.ctx, "qwen4exp.rope.dimension_count", kHeadK);
    const int32_t rope_sections[4] = { 8, 8, 0, 0 };
    gguf_set_arr_data(b.ctx, "qwen4exp.rope.dimension_sections", GGUF_TYPE_INT32, rope_sections, 4);
    gguf_set_val_u32(b.ctx, "qwen4exp.full_attention_interval", 4);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.conv_kernel", kSsmConv);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.inner_size", kSsmState * kSsmDtRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.state_size", kSsmState);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.time_step_rank", kSsmDtRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.group_count", kSsmGroups);
    gguf_set_val_u32(b.ctx, "qwen4exp.hyper_connection.count", kHcMult);
    gguf_set_val_u32(b.ctx, "qwen4exp.hyper_connection.low_rank", kHcLowRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.head_count", kIdxHead);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.key_length", (uint32_t) idx_dim);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.top_k", idx_top_k);
    std::vector<int32_t> compress_ratios(n_layer, 0);
    for (int il = 0; il < n_layer; ++il) {
        if ((il + 1) % 4 == 0) {
            compress_ratios[il] = kKPool;
        }
    }
    gguf_set_arr_data(b.ctx, "qwen4exp.attention.compress_ratios", GGUF_TYPE_INT32, compress_ratios.data(), compress_ratios.size());
    add_vocab(b.ctx);

    const int64_t hc_dim = (int64_t) kHcMult * kEmbd;
    b.add_f32("token_embd.weight",     { kEmbd, kVocab },      0.25f);
    b.add_f32("output.weight",         { kEmbd, kVocab },      0.25f);
    b.add_f32("output_hc_norm.weight", { hc_dim },             0.02f, 1.0f);
    b.add_f32("output_hc_down.weight", { hc_dim, kHcLowRank }, 0.08f);
    b.add_f32("output_hc_up.weight",   { kHcLowRank, hc_dim }, 0.08f);

    const int64_t key_dim   = (int64_t) kSsmState * kSsmGroups;
    const int64_t value_dim = (int64_t) kSsmState * kSsmDtRank;
    const int64_t conv_dim  = key_dim * 2 + value_dim;

    for (int il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32(p + "hc_attn_norm.weight",   { hc_dim },             0.02f, 1.0f);
        b.add_f32(p + "hc_attn_down.weight",   { hc_dim, kHcLowRank }, 0.08f);
        b.add_f32(p + "hc_attn_up.weight",     { kHcLowRank, hc_dim }, 0.08f);
        b.add_f32(p + "hc_attn_inject.weight", { hc_dim, kHcMult },    0.05f);
        b.add_f32(p + "hc_ffn_norm.weight",    { hc_dim },             0.02f, 1.0f);
        b.add_f32(p + "hc_ffn_down.weight",    { hc_dim, kHcLowRank }, 0.08f);
        b.add_f32(p + "hc_ffn_up.weight",      { kHcLowRank, hc_dim }, 0.08f);
        b.add_f32(p + "hc_ffn_inject.weight",  { hc_dim, kHcMult },    0.05f);

        if ((il + 1) % 4 != 0) {
            b.add_f32(p + "attn_qkv.weight",   { kEmbd, conv_dim },    0.08f);
            b.add_f32(p + "attn_gate.weight",  { kEmbd, value_dim },   0.08f);
            b.add_f32(p + "ssm_conv1d.weight", { kSsmConv, conv_dim }, 0.10f);
            b.add_f32(p + "ssm_dt.bias",       { kSsmDtRank },         0.05f, -0.5f);
            b.add_f32(p + "ssm_a",             { kSsmDtRank },         0.05f, -0.5f);
            b.add_f32(p + "ssm_beta.weight",   { kEmbd, kSsmDtRank },  0.08f);
            b.add_f32(p + "ssm_alpha.weight",  { kEmbd, kSsmDtRank },  0.08f);
            b.add_f32(p + "ssm_norm.weight",   { kSsmState },          0.02f, 1.0f);
            b.add_f32(p + "ssm_out.weight",    { value_dim, kEmbd },   0.08f);
        } else {
            b.add_f32(p + "attn_q.weight",         { kEmbd, kHeadK * kHead * 2 }, 0.08f);
            b.add_f32(p + "attn_k.weight",         { kEmbd, kHeadK * kHeadKv },   0.08f);
            b.add_f32(p + "attn_v.weight",         { kEmbd, kHeadK * kHeadKv },   0.08f);
            b.add_f32(p + "attn_output.weight",    { kHeadK * kHead, kEmbd },     0.08f);
            b.add_f32(p + "attn_q_norm.weight",    { kHeadK },                    0.02f, 1.0f);
            b.add_f32(p + "attn_k_norm.weight",    { kHeadK },                    0.02f, 1.0f);
            b.add_f32(p + "indexer.q_proj.weight", { kEmbd, kIdxHead * idx_dim }, 0.08f);
            b.add_f32(p + "indexer.k_proj.weight", { kEmbd, idx_dim },            0.08f);
            b.add_f32(p + "indexer.q_norm.weight", { idx_dim },                   0.02f, 1.0f);
            b.add_f32(p + "indexer.k_norm.weight", { idx_dim },                   0.02f, 1.0f);
        }

        b.add_f32(p + "ffn_gate_inp.weight",       { kEmbd, kExperts },         0.10f);
        b.add_f32(p + "ffn_gate_exps.weight",      { kEmbd, kFfExp, kExperts }, 0.08f);
        b.add_f32(p + "ffn_up_exps.weight",        { kEmbd, kFfExp, kExperts }, 0.08f);
        b.add_f32(p + "ffn_down_exps.weight",      { kFfExp, kEmbd, kExperts }, 0.08f);
        b.add_f32(p + "ffn_gate_inp_shexp.weight", { kEmbd },                   0.08f);
        b.add_f32(p + "ffn_gate_shexp.weight",     { kEmbd, kFfShexp },         0.08f);
        b.add_f32(p + "ffn_up_shexp.weight",       { kEmbd, kFfShexp },         0.08f);
        b.add_f32(p + "ffn_down_shexp.weight",     { kFfShexp, kEmbd },         0.08f);
    }

    return b.write(path);
}

struct mask_probe {
    bool saw_visible  = false;
    bool saw_full     = false;
    bool saw_row_mask = false;

    void reset() {
        saw_visible  = false;
        saw_full     = false;
        saw_row_mask = false;
    }

    void record(const ggml_tensor * t) {
        if (!t) {
            return;
        }
        // ggml_backend_sched names cross-backend copies "<backend>#<name>#<copy_idx>".
        std::string_view base(t->name);
        if (const size_t p = base.find('#'); p != std::string_view::npos) {
            base.remove_prefix(p + 1);
            if (const size_t q = base.find('#'); q != std::string_view::npos) {
                base = base.substr(0, q);
            }
        }
        if (base == "qwen4_kpool_visible") {
            saw_visible = true;
        }
        if (base == "qwen4_kpool_mask") {
            saw_full = true;
        }
        if ((t->op == GGML_OP_ROW_MASK || (t->op == GGML_OP_LIGHTNING_INDEXER_SELECT && t->src[3] != nullptr && t->src[3]->type == GGML_TYPE_I32))) {
            saw_row_mask = true;
        }
    }
};

bool probe_cb(ggml_tensor * t, bool ask, void * user_data) {
    if (ask) {
        auto * p = static_cast<mask_probe *>(user_data);
        p->record(t);
        for (int i = 0; i < GGML_MAX_SRC; ++i) {
            p->record(t->src[i]);
        }
    }
    return false;
}

std::vector<float> decode_seq(
        llama_context * ctx,
        llama_seq_id seq_id,
        const std::vector<llama_token> & tokens,
        int32_t pos0,
        bool need_logits) {
    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    batch.n_tokens = (int32_t) tokens.size();
    for (size_t i = 0; i < tokens.size(); ++i) {
        batch.token[i]     = tokens[i];
        batch.pos[i]       = pos0 + (llama_pos) i;
        batch.n_seq_id[i]  = 1;
        batch.seq_id[i][0] = seq_id;
        batch.logits[i]    = need_logits && (i + 1 == tokens.size()) ? 1 : 0;
    }
    const int rc = llama_decode(ctx, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        std::fprintf(stderr, "FAIL: llama_decode failed with rc=%d for seq=%d\n", rc, seq_id);
        std::exit(1);
    }
    if (!need_logits) {
        return {};
    }
    const float * ptr = llama_get_logits_ith(ctx, (int32_t) tokens.size() - 1);
    return std::vector<float>(ptr, ptr + kVocab);
}

float max_abs_diff(const std::vector<float> & a, const std::vector<float> & b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        m = std::max(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

void test_prefix_mask_parity(const std::filesystem::path & path, int32_t n_gpu_layers, const char * label) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(path.string().c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "FAIL [%s]: could not load model\n", label);
        std::exit(1);
    }

    const std::vector<llama_token> other  = { 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47 }; // 12 tokens = 3 complete pools
    const std::vector<llama_token> prompt = { 1, 2, 4, 8, 16, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57 }; // 19 tokens = 4 pools + tail 3

    mask_probe probe;
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx         = 128;
    cparams.n_batch       = 64;
    cparams.n_ubatch      = 64;
    cparams.n_seq_max     = 1;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cparams.cb_eval       = probe_cb;
    cparams.cb_eval_user_data = &probe;

    // 1. Single-sequence single-pass must use compact pool_visible + ggml_row_mask.
    llama_context * ctx1 = llama_init_from_model(model, cparams);
    if (!ctx1) {
        std::fprintf(stderr, "FAIL [%s]: could not create single-seq context\n", label);
        std::exit(1);
    }
    probe.reset();
    const auto logits_single = decode_seq(ctx1, 0, prompt, 0, true);
    if (!probe.saw_visible || probe.saw_full || !probe.saw_row_mask) {
        std::fprintf(stderr, "FAIL [%s]: single-seq expected visible=1 full=0 row_mask=1, got %d %d %d\n",
                label, probe.saw_visible, probe.saw_full, probe.saw_row_mask);
        std::exit(1);
    }
    llama_free(ctx1);

    // 2. Single-sequence chunked decode (10 + 5 + 4) must stay numerically consistent.
    llama_context * ctx_chunk = llama_init_from_model(model, cparams);
    probe.reset();
    decode_seq(ctx_chunk, 0, std::vector<llama_token>(prompt.begin(), prompt.begin() + 10), 0, false);
    decode_seq(ctx_chunk, 0, std::vector<llama_token>(prompt.begin() + 10, prompt.begin() + 15), 10, false);
    const auto logits_chunk = decode_seq(ctx_chunk, 0, std::vector<llama_token>(prompt.begin() + 15, prompt.end()), 15, true);
    if (!probe.saw_visible || probe.saw_full) {
        std::fprintf(stderr, "FAIL [%s]: chunked single-seq expected visible=1 full=0, got %d %d\n",
                label, probe.saw_visible, probe.saw_full);
        std::exit(1);
    }
    llama_free(ctx_chunk);

    // 3. Multi-sequence context transitions dynamically from pool_visible (seq 0) to full pool_mask (seq 1).
    cparams.n_seq_max = 2;
    llama_context * ctx2 = llama_init_from_model(model, cparams);
    if (!ctx2) {
        std::fprintf(stderr, "FAIL [%s]: could not create multi-seq context\n", label);
        std::exit(1);
    }
    probe.reset();
    decode_seq(ctx2, 0, other, 0, false);
    if (!probe.saw_visible || probe.saw_full) {
        std::fprintf(stderr, "FAIL [%s]: multi-seq seq0 expected visible=1 full=0, got %d %d\n",
                label, probe.saw_visible, probe.saw_full);
        std::exit(1);
    }
    probe.reset();
    const auto logits_seq1 = decode_seq(ctx2, 1, prompt, 0, true);
    if (probe.saw_visible || !probe.saw_full) {
        std::fprintf(stderr, "FAIL [%s]: multi-seq seq1 expected visible=0 full=1, got %d %d\n",
                label, probe.saw_visible, probe.saw_full);
        std::exit(1);
    }
    llama_free(ctx2);

    const float diff_full  = max_abs_diff(logits_single, logits_seq1);
    const float diff_chunk = max_abs_diff(logits_single, logits_chunk);
    const float tol = n_gpu_layers == 0 ? 1e-4f : 2e-3f;
    std::printf("PASS [%s parity]: max_diff(visible vs full)=%.3e, max_diff(single vs chunk)=%.3e\n",
            label, diff_full, diff_chunk);
    if (diff_full > tol || diff_chunk > tol || !std::isfinite(diff_full) || !std::isfinite(diff_chunk)) {
        std::fprintf(stderr, "FAIL [%s]: logit diff exceeded tol=%.3e\n", label, tol);
        std::exit(1);
    }

    llama_model_free(model);
}

void test_long_context_graph_nodes(
        const std::filesystem::path & path,
        int32_t n_gpu_layers,
        uint32_t n_kv,
        const std::vector<uint32_t> & token_counts,
        bool flash_attn,
        bool expect_constant_nodes,
        const char * label) {
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;
    llama_model * model = llama_model_load_from_file(path.string().c_str(), mparams);
    if (!model) {
        std::fprintf(stderr, "FAIL [%s]: could not load model\n", label);
        std::exit(1);
    }

    // Create a no_alloc hybrid-idx KV cache matching the target context horizon without allocating gigabytes.
    auto & hparams_mut = const_cast<llama_hparams &>(model->hparams);
    const bool prev_no_alloc = hparams_mut.no_alloc;
    hparams_mut.no_alloc = true;

    llama_cparams cparams = {};
    cparams.n_ctx           = n_kv;
    cparams.n_ctx_seq       = n_kv;
    cparams.n_batch         = n_kv;
    cparams.n_ubatch        = n_kv;
    cparams.n_seq_max       = 1;
    cparams.flash_attn      = flash_attn;
    cparams.offload_kqv     = (n_gpu_layers > 0);
    cparams.fused_gdn_ar    = true;
    cparams.fused_gdn_ch    = true;
    cparams.auto_fgdn       = false;
    cparams.kv_unified      = false;

    llama_memory_params mem_params = {};
    mem_params.type_k   = GGML_TYPE_F16;
    mem_params.type_v   = GGML_TYPE_F16;
    mem_params.swa_full = true;

    std::unique_ptr<llama_memory_i> mem(model->create_memory(mem_params, cparams));
    hparams_mut.no_alloc = prev_no_alloc;
    if (!mem) {
        std::fprintf(stderr, "FAIL [%s]: create_memory failed\n", label);
        std::exit(1);
    }
    auto mctx = mem->init_full();
    auto * mctx_hyb = dynamic_cast<const llama_memory_hybrid_idx_context *>(mctx.get());
    if (!mctx_hyb || !mctx_hyb->get_kpool_prefix_mask()) {
        std::fprintf(stderr, "FAIL [%s]: expected hybrid-idx reserve context with prefix_mask=true\n", label);
        std::exit(1);
    }

    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_buffer_type_t cpu_buft = ggml_backend_get_default_buffer_type(cpu);
    ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, &cpu_buft, 1, 1024, false, false);
    const uint32_t baseline = (uint32_t) std::max<uint64_t>(1024u, 32ull * model->n_tensors());

    // Decode shapes must incur zero extra node inflation.
    for (uint32_t dec_n : { 1u, 4u }) {
        const uint32_t extra = llama_qwen4exp_qsa_extra_nodes(*model, cparams, dec_n, n_kv, GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16, cpu);
        if (extra != 0) {
            std::fprintf(stderr, "FAIL [%s]: expected extra=0 for decode n_tokens=%u, got %u\n", label, dec_n, extra);
            std::exit(1);
        }
    }

    size_t dev_max_buf = 0;
    if (n_gpu_layers > 0) {
        if (ggml_backend_dev_t gdev = model->dev_layer(model->hparams.n_layer - 1)) {
            if (ggml_backend_buffer_type_t gbuft = ggml_backend_dev_buffer_type(gdev)) {
                dev_max_buf = ggml_backend_buft_get_max_size(gbuft);
            }
        }
    }
    uint32_t first_nodes = 0;
    for (uint32_t n_tokens : token_counts) {
        cparams.n_ubatch = n_tokens;
        const uint32_t extra     = llama_qwen4exp_qsa_extra_nodes(*model, cparams, n_tokens, n_kv, GGML_TYPE_F16, GGML_TYPE_F16, GGML_TYPE_F16, cpu);
        const uint32_t max_nodes = baseline + extra;

        llm_graph_result res(max_nodes);
        llama_ubatch ub = {};
        ub.n_tokens     = n_tokens;
        ub.n_seq_tokens = n_tokens;
        ub.n_seqs       = 1;
        ub.n_seqs_unq   = 1;
        std::vector<llama_token> tok_buf(1, 0);
        ub.token        = tok_buf.data();
        ub.b_equal_seqs = true;

        llm_graph_params gp = {};
        gp.arch        = model->arch;
        gp.hparams     = model->hparams;
        gp.cparams     = cparams;
        gp.ubatch      = ub;
        gp.gtype       = LLM_GRAPH_TYPE_DEFAULT;
        gp.sched       = sched;
        llama_adapter_cvec  cvec;
        llama_adapter_loras loras;
        gp.backend_cpu = cpu;
        gp.cvec        = &cvec;
        gp.loras       = &loras;
        gp.mctx        = mctx.get();
        gp.n_outputs   = 1;
        gp.res         = &res;

        ggml_cgraph * gf = model->build_graph(gp);
        if (!gf) {
            std::fprintf(stderr, "FAIL [%s]: build_graph returned null for n_tokens=%u\n", label, n_tokens);
            std::exit(1);
        }
        const uint32_t n_nodes = (uint32_t) ggml_graph_n_nodes(gf);
        ggml_tensor * t_vis  = ggml_graph_get_tensor(gf, "qwen4_kpool_visible");
        ggml_tensor * t_full = ggml_graph_get_tensor(gf, "qwen4_kpool_mask");
        if (!t_vis || t_vis->type != GGML_TYPE_I32 || t_vis->ne[0] != (int64_t) n_tokens || t_full != nullptr) {
            std::fprintf(stderr, "FAIL [%s]: n_tokens=%u expected I32 [%u] qwen4_kpool_visible and no qwen4_kpool_mask\n",
                    label, n_tokens, n_tokens);
            std::exit(1);
        }
        if (n_nodes > max_nodes) {
            std::fprintf(stderr, "FAIL [%s]: n_tokens=%u overflowed max_nodes=%u (nodes=%u)\n",
                    label, n_tokens, max_nodes, n_nodes);
            std::exit(1);
        }
        const uint64_t est_sel_bytes =
                uint64_t(model->hparams.indexer_top_k + model->hparams.indexer_kpool) * uint64_t(n_tokens) * sizeof(int32_t) +
                (256ull << 20);
        const bool must_be_constant = expect_constant_nodes && (n_gpu_layers == 0 || dev_max_buf == 0 || est_sel_bytes <= dev_max_buf);
        if (must_be_constant && n_tokens > 1 && first_nodes == 0) {
            first_nodes = n_nodes;
        }
        if (must_be_constant) {
            if (extra != 0 || n_nodes > baseline || (n_tokens > 1 && n_tokens < 65536 && n_nodes != first_nodes)) {
                std::fprintf(stderr, "FAIL [%s]: expected O(1) graph (extra=0, nodes=%u) at n_tokens=%u, got extra=%u nodes=%u\n",
                        label, first_nodes, n_tokens, extra, n_nodes);
                std::exit(1);
            }
            int n_qsa_layers = 0;
            for (uint32_t il = 0; il < model->hparams.n_layer; ++il) {
                if (!model->hparams.is_recurrent(il) && model->hparams.dsv4_compress_ratios[il] > 0) {
                    ++n_qsa_layers;
                }
            }
            int n_fused_select = 0;
            int n_unfused_idx  = 0;
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_op op = ggml_graph_node(gf, i)->op;
                if (op == GGML_OP_LIGHTNING_INDEXER_SELECT) {
                    ++n_fused_select;
                } else if (op == GGML_OP_LIGHTNING_INDEXER || op == GGML_OP_ROW_MASK) {
                    ++n_unfused_idx;
                }
            }
            if (n_fused_select != n_qsa_layers || n_unfused_idx != 0) {
                std::fprintf(stderr, "FAIL [%s]: expected %d GGML_OP_LIGHTNING_INDEXER_SELECT and 0 unfused indexer/row_mask ops at n_tokens=%u, got %d / %d\n",
                        label, n_qsa_layers, n_tokens, n_fused_select, n_unfused_idx);
                std::exit(1);
            }
        }
        std::printf("PASS [%s no_alloc n_tokens=%u n_kv=%u]: nodes=%u max_nodes=%u (baseline=%u extra=%u)\n",
                label, n_tokens, n_kv, n_nodes, max_nodes, baseline, extra);
    }

    ggml_backend_sched_free(sched);
    ggml_backend_free(cpu);
    llama_model_free(model);
}


static void test_tiled_select_op_parity(bool use_gpu, const char * label) {
    ggml_backend_t backend = nullptr;
    if (use_gpu) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (!dev) {
            dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
        }
        if (!dev) {
            return;
        }
        backend = ggml_backend_dev_init(dev, nullptr);
    } else {
        backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    }
    if (!backend) {
        std::fprintf(stderr, "FAIL [%s tiled-select]: failed to init backend\n", label);
        std::exit(1);
    }

    struct cfg {
        const char * name;
        int64_t      hsk;
        int64_t      nh;
        int64_t      n_pool;
        int64_t      nb;
        int32_t      n_top;
        int64_t      n_blk;
        int64_t      n_extra;
        int32_t      n_kv;
        int32_t      idx_offset;
        bool         use_score;
        bool         use_vis;
        bool         uniform_w;
        int32_t      n_tile;
    };
    const cfg cases[] = {
        { "qsa-vis-multi",   128, 4,  65, 135, 8,  4, 3,  260, 0,  true,  true,  true,  64 },
        { "qsa-mask-multi",  128, 4,  64, 131, 8,  4, 3,  256, 0,  true,  false, true,  64 },
        { "qsa-vis-decode",  128, 4,  64, 1,   8,  4, 3,  256, 0,  true,  true,  true,  64 },
        { "dsv41-vis-multi", 128, 16, 72, 133, 12, 0, 16, 72,  32, false, true,  false, 64 },
    };

    for (const auto & c : cases) {
        const int64_t eff_blk = c.n_blk > 0 ? c.n_blk : 1;
        const int64_t n_w     = c.uniform_w ? std::min<int64_t>(c.n_tile, c.nb) : c.nb;
        const int64_t n_out   = (int64_t) c.n_top * eff_blk + c.n_extra;

        ggml_init_params ip = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * q  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, c.hsk, c.nh, c.nb);
        ggml_tensor * k  = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, c.hsk, 1, c.n_pool);
        ggml_tensor * wf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.nh, c.nb);
        ggml_tensor * wt = c.uniform_w ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.nh, n_w) : wf;
        ggml_tensor * mv = c.use_vis
                ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.nb)
                : ggml_new_tensor_2d(ctx, GGML_TYPE_F16, c.n_pool, c.nb);
        ggml_tensor * blocks = c.n_blk > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_blk, c.n_pool) : nullptr;
        ggml_tensor * extra  = c.n_extra > 0 ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, c.n_extra, c.nb) : nullptr;

        ggml_tensor * mask_ref  = c.use_vis ? ggml_row_mask(ctx, mv, GGML_TYPE_F16, c.n_pool, 1) : mv;
        ggml_tensor * score_ref = ggml_lightning_indexer(ctx, q, k, wf, mask_ref);
        ggml_tensor * topk_ref  = ggml_top_k(ctx, score_ref, c.n_top);
        ggml_tensor * out_ref   = ggml_top_k_idx(
                ctx, topk_ref, c.use_score ? nullptr : mask_ref, c.use_score ? score_ref : nullptr,
                blocks, extra, c.n_kv, c.idx_offset);
        ggml_tensor * out_fused = ggml_lightning_indexer_select(
                ctx, q, k, wt, mv, blocks, extra, c.n_top, c.n_kv, c.idx_offset,
                c.use_score ? GGML_LIGHTNING_INDEXER_SELECT_USE_SCORE : 0, c.n_tile);

        if (!ggml_backend_dev_supports_op(ggml_backend_get_device(backend), out_fused)) {
            const bool base_ok =
                ggml_backend_dev_supports_op(ggml_backend_get_device(backend), score_ref) &&
                ggml_backend_dev_supports_op(ggml_backend_get_device(backend), topk_ref) &&
                ggml_backend_dev_supports_op(ggml_backend_get_device(backend), out_ref);
            if (!use_gpu || base_ok) {
                std::fprintf(stderr, "FAIL [%s %s]: backend unexpectedly rejected GGML_OP_LIGHTNING_INDEXER_SELECT\n", label, c.name);
                std::exit(1);
            }
            std::printf("SKIP [%s tiled-select %s]: device lacks base sparse indexer op support\n", label, c.name);
            ggml_free(ctx);
            continue;
        }

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out_ref);
        ggml_build_forward_expand(gf, out_fused);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
        if (!buf) {
            std::fprintf(stderr, "FAIL [%s %s]: buffer allocation failed\n", label, c.name);
            std::exit(1);
        }

        std::mt19937 gen(0xC0DE);
        std::uniform_real_distribution<float> dis(-0.5f, 0.5f);
        std::vector<float> qd((size_t) (c.hsk * c.nh * c.nb));
        for (float & v : qd) { v = dis(gen); }
        std::vector<float> kf((size_t) (c.hsk * c.n_pool));
        for (int64_t p = 0; p < c.n_pool; ++p) {
            for (int64_t d = 0; d < c.hsk; ++d) {
                kf[(size_t) (p * c.hsk + d)] = dis(gen) + (d == (p % c.hsk) ? 0.25f * (float) p : 0.0f);
            }
        }
        std::vector<ggml_fp16_t> kh(kf.size());
        ggml_fp32_to_fp16_row(kf.data(), kh.data(), (int64_t) kf.size());
        std::vector<float> wfd((size_t) (c.nh * c.nb));
        for (int64_t t = 0; t < c.nb; ++t) {
            for (int64_t h = 0; h < c.nh; ++h) {
                wfd[(size_t) (t * c.nh + h)] = c.uniform_w ? 0.08838835f : (0.1f + 0.1f * (float) ((t + h) % 7));
            }
        }
        ggml_backend_tensor_set(q, qd.data(), 0, qd.size() * sizeof(float));
        ggml_backend_tensor_set(k, kh.data(), 0, kh.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(wf, wfd.data(), 0, wfd.size() * sizeof(float));
        if (c.uniform_w) {
            ggml_backend_tensor_set(wt, wfd.data(), 0, (size_t) (c.nh * n_w) * sizeof(float));
        }
        if (c.use_vis) {
            std::vector<int32_t> vd((size_t) c.nb);
            for (int64_t t = 0; t < c.nb; ++t) {
                vd[(size_t) t] = (t == 0 && c.nb > 1) ? 0 : (int32_t) (((t * 13 + 3) % c.n_pool) + 1);
            }
            ggml_backend_tensor_set(mv, vd.data(), 0, vd.size() * sizeof(int32_t));
        } else {
            std::vector<ggml_fp16_t> md((size_t) (c.n_pool * c.nb));
            const ggml_fp16_t z = ggml_fp32_to_fp16(0.0f);
            const ggml_fp16_t ni = ggml_fp32_to_fp16(-INFINITY);
            for (int64_t t = 0; t < c.nb; ++t) {
                const int64_t lim = (t == 0 && c.nb > 1) ? 0 : (((t * 13 + 3) % c.n_pool) + 1);
                for (int64_t p = 0; p < c.n_pool; ++p) {
                    md[(size_t) (t * c.n_pool + p)] = (p < lim && ((p + t) % 4 != 0)) ? z : ni;
                }
            }
            ggml_backend_tensor_set(mv, md.data(), 0, md.size() * sizeof(ggml_fp16_t));
        }
        if (blocks) {
            std::vector<int32_t> bd((size_t) (c.n_blk * c.n_pool));
            for (size_t i = 0; i < bd.size(); ++i) {
                bd[i] = (int32_t) i < c.n_kv ? (int32_t) i : c.n_kv;
            }
            ggml_backend_tensor_set(blocks, bd.data(), 0, bd.size() * sizeof(int32_t));
        }
        if (extra) {
            std::vector<int32_t> ed((size_t) (c.n_extra * c.nb));
            for (int64_t t = 0; t < c.nb; ++t) {
                for (int64_t e = 0; e < c.n_extra; ++e) {
                    ed[(size_t) (t * c.n_extra + e)] = (e == 0 && t % 4 == 0) ? (c.idx_offset + c.n_kv) : (int32_t) ((t + e) % (c.idx_offset + c.n_kv));
                }
            }
            ggml_backend_tensor_set(extra, ed.data(), 0, ed.size() * sizeof(int32_t));
        }

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "FAIL [%s %s]: graph compute failed\n", label, c.name);
            std::exit(1);
        }
        std::vector<int32_t> r_ref((size_t) (c.nb * n_out));
        std::vector<int32_t> r_fus((size_t) (c.nb * n_out));
        ggml_backend_tensor_get(out_ref, r_ref.data(), 0, r_ref.size() * sizeof(int32_t));
        ggml_backend_tensor_get(out_fused, r_fus.data(), 0, r_fus.size() * sizeof(int32_t));

        const int64_t n_pick_out = (int64_t) c.n_top * eff_blk;
        for (int64_t t = 0; t < c.nb; ++t) {
            const int32_t * a = r_ref.data() + t * n_out;
            const int32_t * b = r_fus.data() + t * n_out;
            for (int64_t e = n_pick_out; e < n_out; ++e) {
                if (a[e] != b[e]) {
                    std::fprintf(stderr, "FAIL [%s %s]: row=%lld extra[%lld] mismatch ref=%d fused=%d\n",
                            label, c.name, (long long) t, (long long) e, a[e], b[e]);
                    std::exit(1);
                }
            }
            std::vector<std::vector<int32_t>> ba(c.n_top, std::vector<int32_t>(eff_blk));
            std::vector<std::vector<int32_t>> bb(c.n_top, std::vector<int32_t>(eff_blk));
            for (int32_t j = 0; j < c.n_top; ++j) {
                for (int64_t x = 0; x < eff_blk; ++x) {
                    ba[j][x] = a[j * eff_blk + x];
                    bb[j][x] = b[j * eff_blk + x];
                }
            }
            std::sort(ba.begin(), ba.end());
            std::sort(bb.begin(), bb.end());
            if (ba != bb) {
                std::fprintf(stderr, "FAIL [%s %s]: row=%lld selected blocks mismatch\n",
                        label, c.name, (long long) t);
                std::exit(1);
            }
        }
        std::printf("PASS [%s tiled-select %s]: exact match (%lld tokens, tile=%d)\n",
                label, c.name, (long long) c.nb, c.n_tile);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }

    ggml_backend_free(backend);
}

} // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    llama_backend_init();

    const std::filesystem::path tmp = std::filesystem::temp_directory_path() / "chelaserver-test-qwen4-qsa-graph";
    std::filesystem::create_directories(tmp);
    const auto small_path = tmp / "qwen4exp-4l-small.gguf";
    const auto long4_path = tmp / "qwen4exp-4l-long.gguf";
    const auto long40_path = tmp / "qwen4exp-40l-long.gguf";

    if (!write_qwen4exp_qsa_gguf(small_path, 4, 256, 32, 8) ||
        !write_qwen4exp_qsa_gguf(long4_path, 4, 1048576, 128, 2048) ||
        !write_qwen4exp_qsa_gguf(long40_path, 40, 1048576, 128, 2048)) {
        std::fprintf(stderr, "FAIL: could not write synthetic qwen4exp GGUF fixtures\n");
        return 1;
    }

    test_tiled_select_op_parity(false, "cpu");
    test_prefix_mask_parity(small_path, 0, "cpu");
    test_long_context_graph_nodes(long4_path, 0, 1048576, { 1, 4, 17408, 128000, 178096, 262144, 1048576 }, true, true, "cpu-4l");
    test_long_context_graph_nodes(long40_path, 0, 180224, { 1, 4, 178096 }, true, true, "cpu-40l");
    // Exercise non-flash-attention tiled fallback sizing.
    test_long_context_graph_nodes(long4_path, 0, 262144, { 1, 4, 178096, 262144 }, false, false, "cpu-4l-nofa");

    ggml_backend_dev_t gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu_dev) {
        gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    }
    if (gpu_dev != nullptr) {
        // Paravirtual CI GPUs without simdgroup reductions decline GGML_OP_LIGHTNING_INDEXER and use the tiled fallback.
        bool gpu_has_indexer = false;
        {
            alignas(GGML_MEM_ALIGN) char pbuf[8 * 1024];
            ggml_init_params pp = { sizeof(pbuf), pbuf, true };
            ggml_context * pctx = ggml_init(pp);
            ggml_tensor * pq = ggml_new_tensor_3d(pctx, GGML_TYPE_F32, 128, 4, 64);
            ggml_tensor * pk = ggml_new_tensor_3d(pctx, GGML_TYPE_F16, 128, 1, 64);
            ggml_tensor * pw = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, 4, 64);
            ggml_tensor * pm = ggml_new_tensor_2d(pctx, GGML_TYPE_F16, 64, 64);
            gpu_has_indexer = ggml_backend_dev_supports_op(gpu_dev, ggml_lightning_indexer(pctx, pq, pk, pw, pm));
            ggml_free(pctx);
        }
        test_tiled_select_op_parity(true, "gpu");
        test_prefix_mask_parity(small_path, 99, "gpu");
        test_long_context_graph_nodes(long4_path, 99, 262144, { 1, 4, 17408, 65536, 128000, 178096, 262144 }, true, gpu_has_indexer, "gpu-4l");
        test_long_context_graph_nodes(long40_path, 99, 180224, { 1, 4, 178096 }, true, gpu_has_indexer, "gpu-40l");
        test_long_context_graph_nodes(long4_path, 99, 1048576, { 1048576 }, true, false, "gpu-4l-1m");
        test_long_context_graph_nodes(long4_path, 99, 262144, { 1, 4, 178096, 262144 }, false, false, "gpu-4l-nofa");
    }

    std::error_code ec;
    std::filesystem::remove_all(tmp, ec);
    llama_backend_free();
    return 0;
}
