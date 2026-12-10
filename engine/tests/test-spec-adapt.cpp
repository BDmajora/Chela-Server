// SPDX-License-Identifier: Apache-2.0
// The draft length common_speculative_adapt picks from the costs it measures,
// plus MTP draft p_min / fast-argmax / graph-rebuild tracking regressions.
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "../src/llama-ext.h"
#include "speculative.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

static void require(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

namespace {

constexpr int32_t kMtpVocab      = 64;
constexpr int32_t kMtpEosToken   = 62;
constexpr int32_t kMtpEmbd       = 64;
constexpr int32_t kMtpBaseLayers = 4; // 3 GDN recurrent + 1 QSA full-attention
constexpr int32_t kMtpHeadK      = 32;
constexpr int32_t kMtpHead       = 2;
constexpr int32_t kMtpHeadKv     = 2;
constexpr int32_t kMtpHcMult     = 4;
constexpr int32_t kMtpHcLowRank  = 16;
constexpr int32_t kMtpExperts    = 4;
constexpr int32_t kMtpExpertUsed = 2;
constexpr int32_t kMtpFfExp      = 32;
constexpr int32_t kMtpFfShexp    = 32;
constexpr int32_t kMtpSsmConv    = 4;
constexpr int32_t kMtpSsmState   = 16;
constexpr int32_t kMtpSsmGroups  = 2;
constexpr int32_t kMtpSsmDtRank  = 4;
constexpr int32_t kMtpIdxHead    = 2;
constexpr int32_t kMtpIdxDim     = 32;
constexpr int32_t kMtpIdxTopK    = 8;

struct mtp_gguf_builder {
    gguf_context * ctx  = nullptr;
    ggml_context * gctx = nullptr;
    std::vector<std::vector<uint8_t>> storage;
    uint64_t rng = 0x123456789abcdef0ULL;

    mtp_gguf_builder() {
        ctx = gguf_init_empty();
        ggml_init_params gp = { 32 * 1024 * 1024, nullptr, true };
        gctx = ggml_init(gp);
    }

    ~mtp_gguf_builder() {
        if (ctx)  { gguf_free(ctx); }
        if (gctx) { ggml_free(gctx); }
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

bool write_tiny_qwen4exp_mtp_gguf(const std::filesystem::path & path) {
    mtp_gguf_builder b;
    const uint32_t n_block = kMtpBaseLayers + 1; // 4 base + 1 NextN MTP layer

    gguf_set_val_str(b.ctx, "general.architecture", "qwen4exp");
    gguf_set_val_str(b.ctx, "general.name", "tiny-qwen4exp-mtp");
    gguf_set_val_u32(b.ctx, "qwen4exp.context_length", 128);
    gguf_set_val_u32(b.ctx, "qwen4exp.embedding_length", kMtpEmbd);
    gguf_set_val_u32(b.ctx, "qwen4exp.block_count", n_block);
    gguf_set_val_u32(b.ctx, "qwen4exp.nextn_predict_layers", 1);
    gguf_set_val_u32(b.ctx, "qwen4exp.feed_forward_length", kMtpEmbd);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_count", kMtpExperts);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_used_count", kMtpExpertUsed);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_feed_forward_length", kMtpFfExp);
    gguf_set_val_u32(b.ctx, "qwen4exp.expert_shared_feed_forward_length", kMtpFfShexp);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.head_count", kMtpHead);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.head_count_kv", kMtpHeadKv);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.key_length", kMtpHeadK);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.value_length", kMtpHeadK);
    gguf_set_val_f32(b.ctx, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6f);
    gguf_set_val_f32(b.ctx, "qwen4exp.rope.freq_base", 10000000.0f);
    gguf_set_val_u32(b.ctx, "qwen4exp.rope.dimension_count", kMtpHeadK);
    const int32_t rope_sections[4] = { 8, 8, 0, 0 };
    gguf_set_arr_data(b.ctx, "qwen4exp.rope.dimension_sections", GGUF_TYPE_INT32, rope_sections, 4);
    gguf_set_val_u32(b.ctx, "qwen4exp.full_attention_interval", 4);
    const uint8_t recurrent_layers[5] = { 1, 1, 1, 0, 0 };
    gguf_set_arr_data(b.ctx, "qwen4exp.attention.recurrent_layers", GGUF_TYPE_BOOL, recurrent_layers, n_block);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.conv_kernel", kMtpSsmConv);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.inner_size", kMtpSsmState * kMtpSsmDtRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.state_size", kMtpSsmState);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.time_step_rank", kMtpSsmDtRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.ssm.group_count", kMtpSsmGroups);
    gguf_set_val_u32(b.ctx, "qwen4exp.hyper_connection.count", kMtpHcMult);
    gguf_set_val_u32(b.ctx, "qwen4exp.hyper_connection.low_rank", kMtpHcLowRank);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.head_count", kMtpIdxHead);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.key_length", kMtpIdxDim);
    gguf_set_val_u32(b.ctx, "qwen4exp.attention.indexer.top_k", kMtpIdxTopK);

    std::vector<std::string> token_storage;
    token_storage.reserve(kMtpVocab);
    std::vector<const char *> tokens;
    tokens.reserve(kMtpVocab);
    std::vector<int32_t> types;
    types.reserve(kMtpVocab);
    for (int i = 0; i < kMtpVocab; ++i) {
        if (i == kMtpEosToken) {
            token_storage.push_back("<|im_end|>");
            types.push_back(3);
        } else {
            token_storage.push_back("t" + std::to_string(i));
            types.push_back(1);
        }
    }
    for (const auto & s : token_storage) {
        tokens.push_back(s.c_str());
    }
    const char * merges[] = { "t 0" };
    gguf_set_val_str(b.ctx, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(b.ctx, "tokenizer.ggml.pre", "qwen4");
    gguf_set_arr_str(b.ctx, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(b.ctx, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_arr_str(b.ctx, "tokenizer.ggml.merges", merges, 1);
    gguf_set_val_u32(b.ctx, "tokenizer.ggml.eos_token_id", (uint32_t) kMtpEosToken);
    gguf_set_val_u32(b.ctx, "tokenizer.ggml.padding_token_id", (uint32_t) kMtpEosToken);
    gguf_set_val_bool(b.ctx, "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(b.ctx, "tokenizer.ggml.add_eos_token", false);

    const int64_t hc_dim = (int64_t) kMtpHcMult * kMtpEmbd;
    b.add_f32("token_embd.weight",     { kMtpEmbd, kMtpVocab }, 0.25f);
    b.add_f32("output.weight",         { kMtpEmbd, kMtpVocab }, 0.25f);
    b.add_f32("output_hc_norm.weight", { hc_dim },              0.02f, 1.0f);
    b.add_f32("output_hc_down.weight", { hc_dim, kMtpHcLowRank }, 0.08f);
    b.add_f32("output_hc_up.weight",   { kMtpHcLowRank, hc_dim }, 0.08f);

    const int64_t key_dim   = (int64_t) kMtpSsmState * kMtpSsmGroups;
    const int64_t value_dim = (int64_t) kMtpSsmState * kMtpSsmDtRank;
    const int64_t conv_dim  = key_dim * 2 + value_dim;

    for (uint32_t il = 0; il < n_block; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        b.add_f32(p + "hc_attn_norm.weight",   { hc_dim },                0.02f, 1.0f);
        b.add_f32(p + "hc_attn_down.weight",   { hc_dim, kMtpHcLowRank }, 0.08f);
        b.add_f32(p + "hc_attn_up.weight",     { kMtpHcLowRank, hc_dim }, 0.08f);
        b.add_f32(p + "hc_attn_inject.weight", { hc_dim, kMtpHcMult },    0.05f);
        b.add_f32(p + "hc_ffn_norm.weight",    { hc_dim },                0.02f, 1.0f);
        b.add_f32(p + "hc_ffn_down.weight",    { hc_dim, kMtpHcLowRank }, 0.08f);
        b.add_f32(p + "hc_ffn_up.weight",      { kMtpHcLowRank, hc_dim }, 0.08f);
        b.add_f32(p + "hc_ffn_inject.weight",  { hc_dim, kMtpHcMult },    0.05f);

        if (recurrent_layers[il]) {
            b.add_f32(p + "attn_qkv.weight",   { kMtpEmbd, conv_dim },     0.08f);
            b.add_f32(p + "attn_gate.weight",  { kMtpEmbd, value_dim },    0.08f);
            b.add_f32(p + "ssm_conv1d.weight", { kMtpSsmConv, conv_dim },  0.1f);
            b.add_f32(p + "ssm_dt.bias",       { kMtpSsmDtRank },          0.05f, -0.5f);
            b.add_f32(p + "ssm_a",             { kMtpSsmDtRank },          0.05f, -0.5f);
            b.add_f32(p + "ssm_beta.weight",   { kMtpEmbd, kMtpSsmDtRank }, 0.08f);
            b.add_f32(p + "ssm_alpha.weight",  { kMtpEmbd, kMtpSsmDtRank }, 0.08f);
            b.add_f32(p + "ssm_norm.weight",   { kMtpSsmState },           0.02f, 1.0f);
            b.add_f32(p + "ssm_out.weight",    { value_dim, kMtpEmbd },    0.08f);
        } else {
            b.add_f32(p + "attn_q.weight",         { kMtpEmbd, kMtpHeadK * kMtpHead * 2 }, 0.08f);
            b.add_f32(p + "attn_k.weight",         { kMtpEmbd, kMtpHeadK * kMtpHeadKv },   0.08f);
            b.add_f32(p + "attn_v.weight",         { kMtpEmbd, kMtpHeadK * kMtpHeadKv },   0.08f);
            b.add_f32(p + "attn_output.weight",    { kMtpHeadK * kMtpHead, kMtpEmbd },     0.08f);
            b.add_f32(p + "attn_q_norm.weight",    { kMtpHeadK },                          0.02f, 1.0f);
            b.add_f32(p + "attn_k_norm.weight",    { kMtpHeadK },                          0.02f, 1.0f);
            b.add_f32(p + "indexer.q_proj.weight", { kMtpEmbd, kMtpIdxHead * kMtpIdxDim }, 0.08f);
            b.add_f32(p + "indexer.k_proj.weight", { kMtpEmbd, kMtpIdxDim },               0.08f);
            b.add_f32(p + "indexer.q_norm.weight", { kMtpIdxDim },                         0.02f, 1.0f);
            b.add_f32(p + "indexer.k_norm.weight", { kMtpIdxDim },                         0.02f, 1.0f);
        }

        if (il >= kMtpBaseLayers) {
            b.add_f32(p + "nextn.eh_proj.weight",      { 2 * kMtpEmbd, kMtpEmbd },    0.08f);
            b.add_f32(p + "nextn.enorm.weight",        { kMtpEmbd },                  0.02f, 1.0f);
            b.add_f32(p + "nextn.hnorm.weight",        { hc_dim },                    0.02f, 1.0f);
            b.add_f32(p + "nextn.hc_head_norm.weight", { hc_dim },                    0.02f, 1.0f);
            b.add_f32(p + "nextn.hc_head_down.weight", { hc_dim, kMtpHcLowRank },     0.08f);
            b.add_f32(p + "nextn.hc_head_up.weight",   { kMtpHcLowRank, hc_dim },     0.08f);
        }

        b.add_f32(p + "ffn_gate_inp.weight",       { kMtpEmbd, kMtpExperts },           0.1f);
        b.add_f32(p + "ffn_gate_exps.weight",      { kMtpEmbd, kMtpFfExp, kMtpExperts }, 0.08f);
        b.add_f32(p + "ffn_up_exps.weight",        { kMtpEmbd, kMtpFfExp, kMtpExperts }, 0.08f);
        b.add_f32(p + "ffn_down_exps.weight",      { kMtpFfExp, kMtpEmbd, kMtpExperts }, 0.08f);
        b.add_f32(p + "ffn_gate_inp_shexp.weight", { kMtpEmbd },                        0.08f);
        b.add_f32(p + "ffn_gate_shexp.weight",     { kMtpEmbd, kMtpFfShexp },           0.08f);
        b.add_f32(p + "ffn_up_shexp.weight",       { kMtpEmbd, kMtpFfShexp },           0.08f);
        b.add_f32(p + "ffn_down_shexp.weight",     { kMtpFfShexp, kMtpEmbd },           0.08f);
    }

    return b.write(path);
}

void test_draft_mtp_p_min_and_fast_step() {
    const auto work = std::filesystem::temp_directory_path() /
            ("chelaserver-test-mtp-spec-" + std::to_string(std::random_device{}()));
    require(std::filesystem::create_directories(work), "create temp dir for MTP test");
    struct cleanup {
        std::filesystem::path dir;
        ~cleanup() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
    } guard{work};

    const auto model_path = work / "tiny-qwen4exp-mtp.gguf";
    require(write_tiny_qwen4exp_mtp_gguf(model_path), "write synthetic qwen4exp MTP GGUF");

    ggml_backend_load_all();
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.mtp = true;
    llama_model * model = llama_model_load_from_file(model_path.string().c_str(), mparams);
    require(model != nullptr, "load synthetic qwen4exp MTP model");
    require(llama_model_has_mtp(model), "synthetic model exposes MTP head");

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 128;
    cparams.n_batch = 64;
    cparams.n_ubatch = 64;
    cparams.n_seq_max = 1;
    cparams.n_rs_seq = 4;
    cparams.n_threads = 1;
    cparams.n_threads_batch = 1;
    llama_context * ctx = llama_init_from_model(model, cparams);
    require(ctx != nullptr, "create MTP llama_context");

    common_params_speculative sparams;
    sparams.type = COMMON_SPECULATIVE_TYPE_DRAFT_MTP;
    sparams.draft.n_max = 3;
    sparams.draft.n_min = 0;
    sparams.draft.p_min = 0.75f;          // generic default
    sparams.draft.p_min_explicit = false; // NOT explicitly requested

    common_speculative * spec = common_speculative_init(sparams, ctx);
    require(spec != nullptr, "init draft_mtp speculative state");

    const llama_tokens prompt = { 1, 5, 11, 17, 23, 29 };
    llama_batch batch = llama_batch_init(64, 0, 1);
    for (size_t i = 0; i < prompt.size(); ++i) {
        common_batch_add(batch, prompt[i], (llama_pos) i, { 0 }, i + 1 == prompt.size());
    }
    require(llama_decode(ctx, batch) == 0, "prompt decode");
    require(common_speculative_process(spec, batch, 0), "process target hidden states for MTP");

    const float * tgt_logits = llama_get_logits_ith(ctx, (int32_t) prompt.size() - 1);
    require(tgt_logits != nullptr, "target logits present");
    const llama_token id_last = (llama_token) (std::max_element(tgt_logits, tgt_logits + kMtpVocab) - tgt_logits);
    const float * h0_ptr = llama_get_embeddings_nextn_ith(ctx, (int32_t) prompt.size() - 1);
    require(h0_ptr != nullptr, "target nextn hidden state present");
    const int32_t n_embd_h = llama_model_n_embd_h(model);
    const std::vector<float> h0_saved(h0_ptr, h0_ptr + n_embd_h);

    // 1. Default p_min=0.75 with p_min_explicit=false must NOT prune MTP drafts (effective p_min=0.0).
    // Also verify first MTP draft reports graph_rebuilt=true, while a repeated draft at the same shape reuses it.
    const llama_tokens draft_default = common_speculative_draft(spec, sparams, prompt, id_last);
    require(draft_default.size() == 3, "draft_mtp default p_min_explicit=false drafts full n_max=3 tokens");
    require(common_speculative_last_graph_rebuilt(spec), "first MTP draft step builds graph");

    const llama_tokens draft_reused = common_speculative_draft(spec, sparams, prompt, id_last);
    require(draft_reused == draft_default, "repeated MTP draft produces identical tokens");
    require(!common_speculative_last_graph_rebuilt(spec), "repeated MTP draft reuses cached graph");

    // 2. Explicit p_min=0.0 drafts full n_max=3 tokens identically.
    auto p0 = sparams;
    p0.draft.p_min = 0.0f;
    p0.draft.p_min_explicit = true;
    const llama_tokens draft_p0 = common_speculative_draft(spec, p0, prompt, id_last);
    require(draft_p0 == draft_default, "explicit p_min=0.0 matches default draft");

    // 3. Explicit very high p_min=0.9999 uses stop-next semantics:
    // step 0 was already computed so draft[0] MUST be kept, and step 1+ is skipped.
    auto p_high = sparams;
    p_high.draft.p_min = 0.9999f;
    p_high.draft.p_min_explicit = true;
    const llama_tokens draft_high = common_speculative_draft(spec, p_high, prompt, id_last);
    require(draft_high.size() == 1, "explicit high p_min keeps step 0 token and stops before step 1");
    require(draft_high[0] == draft_default[0], "explicit high p_min keeps the exact step 0 argmax token");

    // 4. Explicit very low p_min=0.001 continues past step 0 and produces all 3 tokens.
    auto p_low = sparams;
    p_low.draft.p_min = 0.001f;
    p_low.draft.p_min_explicit = true;
    const llama_tokens draft_low = common_speculative_draft(spec, p_low, prompt, id_last);
    require(draft_low == draft_default, "explicit low p_min drafts all 3 tokens");

    // 5. Direct common_speculative_mtp_step check: need_prob=false uses llama_decode_mtp_argmax
    // (p==1.0) and matches need_prob=true (llama_decode_mtp) bit-for-bit on token & hidden state;
    // need_prob=true matches exact double softmax probability; need_h_next=false leaves h untouched;
    // and gf_cache caches both argmax-MTP and logits-MTP graphs independently (n_reused increments).
    std::vector<float> h_fast = h0_saved;
    std::vector<float> h_prob = h0_saved;

    llama_batch step_batch = llama_batch_init(1, 0, 1);
    llama_token best_fast = LLAMA_TOKEN_NULL;
    double p_fast = -1.0;
    require(common_speculative_mtp_step(ctx, step_batch, h_fast, id_last, (llama_pos) prompt.size(), 0,
            best_fast, p_fast, /*need_prob=*/false), "mtp step need_prob=false");
    require(p_fast == 1.0, "mtp step need_prob=false reports p=1.0");
    require(best_fast == draft_default[0], "mtp step need_prob=false matches draft[0]");
    llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos) prompt.size(), -1);

    llama_token best_prob = LLAMA_TOKEN_NULL;
    double p_prob = -1.0;
    require(common_speculative_mtp_step(ctx, step_batch, h_prob, id_last, (llama_pos) prompt.size(), 0,
            best_prob, p_prob, /*need_prob=*/true), "mtp step need_prob=true");
    require(best_prob == best_fast, "mtp step need_prob=true matches need_prob=false argmax");
    require(p_prob > 0.0 && p_prob < 0.75, "synthetic model top-1 prob is well below legacy 0.75 threshold");

    const float * step_logits = llama_get_logits_ith(ctx, 0);
    require(step_logits != nullptr, "mtp step logits present");
    double ref_sum = 0.0;
    for (int32_t t = 0; t < kMtpVocab; ++t) {
        ref_sum += std::exp((double) step_logits[t] - (double) step_logits[best_prob]);
    }
    const double ref_p = 1.0 / ref_sum;
    require(std::fabs(p_prob - ref_p) < 1e-5, "mtp step need_prob=true matches double softmax");
    require(h_fast == h_prob, "mtp step hidden state matches between need_prob=false and true");
    llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos) prompt.size(), -1);

    // 6. Direct llama_decode_mtp_argmax vs llama_decode_mtp parity across a 3-step chain +
    // alternating gf_cache reuse verification across both modes + need_h_next=false check.
    {
        std::vector<float> h_arg = h0_saved;
        std::vector<float> h_log = h0_saved;
        llama_token tok_arg = id_last;
        llama_token tok_log = id_last;
        for (int step = 0; step < 3; ++step) {
            const llama_pos pos = (llama_pos) prompt.size() + step;
            const int32_t reused_before_arg = llama_perf_context(ctx).n_reused;
            common_batch_clear(step_batch);
            common_batch_add(step_batch, tok_arg, pos, { 0 }, true);
            llama_token out_tok = LLAMA_TOKEN_NULL;
            require(llama_decode_mtp_argmax(ctx, step_batch, h_arg.data(), &out_tok) == 0,
                    "direct llama_decode_mtp_argmax succeeds");
            require(llama_perf_context(ctx).n_reused == reused_before_arg + 1,
                    "llama_decode_mtp_argmax reuses cached argmax-MTP graph");
            const float * h_arg_next = llama_get_embeddings_nextn_ith(ctx, 0);
            require(h_arg_next != nullptr, "llama_decode_mtp_argmax produces h_nextn");
            const std::vector<float> h_arg_vec(h_arg_next, h_arg_next + n_embd_h);
            llama_memory_seq_rm(llama_get_memory(ctx), 0, pos, -1);

            const int32_t reused_before_log = llama_perf_context(ctx).n_reused;
            common_batch_clear(step_batch);
            common_batch_add(step_batch, tok_log, pos, { 0 }, true);
            require(llama_decode_mtp(ctx, step_batch, h_log.data()) == 0,
                    "direct llama_decode_mtp succeeds");
            require(llama_perf_context(ctx).n_reused == reused_before_log + 1,
                    "llama_decode_mtp reuses cached logits-MTP graph across mode switches");
            const float * log_row = llama_get_logits_ith(ctx, 0);
            const float * h_log_next = llama_get_embeddings_nextn_ith(ctx, 0);
            require(log_row != nullptr && h_log_next != nullptr, "llama_decode_mtp produces logits and h_nextn");
            const llama_token ref_tok = (llama_token) (std::max_element(log_row, log_row + kMtpVocab) - log_row);
            const std::vector<float> h_log_vec(h_log_next, h_log_next + n_embd_h);

            require(out_tok == ref_tok, "llama_decode_mtp_argmax token matches llama_decode_mtp bit-for-bit");
            require(h_arg_vec == h_log_vec, "llama_decode_mtp_argmax h_next matches llama_decode_mtp bit-for-bit");

            h_arg = h_arg_vec;
            h_log = h_log_vec;
            tok_arg = out_tok;
            tok_log = ref_tok;
        }
        llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos) prompt.size(), -1);

        // need_h_next=false skips updating h while still returning the exact argmax token.
        std::vector<float> h_keep = h0_saved;
        llama_token best_no_h = LLAMA_TOKEN_NULL;
        double p_no_h = -1.0;
        require(common_speculative_mtp_step(ctx, step_batch, h_keep, id_last, (llama_pos) prompt.size(), 0,
                best_no_h, p_no_h, /*need_prob=*/false, /*need_h_next=*/false),
                "mtp step need_h_next=false succeeds");
        require(best_no_h == best_fast && p_no_h == 1.0, "mtp step need_h_next=false returns same token");
        require(h_keep == h0_saved, "mtp step need_h_next=false leaves h untouched");
        llama_memory_seq_rm(llama_get_memory(ctx), 0, (llama_pos) prompt.size(), -1);
    }

    llama_batch_free(step_batch);
    llama_batch_free(batch);
    common_speculative_free(spec);
    llama_free(ctx);
    llama_model_free(model);
}

} // namespace

// a machine: a decode of r rows takes t1 + (r - 1) * row_ms, a draft step step_ms, and a change of length switch_ms
// once; a block accepts its first `ok` draft tokens; a head that is never sure enough (`propose` false) drafts nothing.
// The length it settles on: the one it runs most in its last 200 steps.
static int settle(double t1, double row_ms, double step_ms, int ok, int n_max, bool propose = true,
        double switch_ms = 0.0, int n_min = 0, std::vector<int> * all = nullptr) {
    common_speculative_adapt a;
    std::vector<int> runs(n_max + 1, 0);
    int prev = -1;
    for (int i = 0; i < 600; ++i) {
        const int n = a.choose(n_min, n_max);
        if (all) {
            all->push_back(n);
        }
        const double extra = n != prev ? switch_ms : 0.0;
        prev = n;
        if (n == 0) {
            a.on_plain(t1 + extra);
        } else if (!propose) {
            a.on_empty(n, step_ms);
            a.on_plain(t1 + extra);
        } else {
            const int accepted = ok < n ? ok : n;
            a.on_block(n, accepted, t1 + n * row_ms + n * step_ms + extra);
        }
        if (i >= 400) {
            runs[n]++;
        }
    }
    return int(std::max_element(runs.begin(), runs.end()) - runs.begin());
}

int main() {
    // when >= 3 lengths exist and none are measured yet (or acceptance is poor), warm-up runs descending n_max .. n_min
    {
        common_speculative_adapt a;
        for (int i = 0; i < 4 * common_speculative_adapt::burst; ++i) {
            require(a.choose(0, 3) == 3 - i / common_speculative_adapt::burst, "descending warm-up order");
        }
    }
    // when {n_max, n_max - 1} are healthy, warm-up exits early without probing 1 and 0
    {
        common_speculative_adapt a;
        for (int i = 0; i < 2 * common_speculative_adapt::burst; ++i) {
            const int n = a.choose(0, 3);
            require(n == (i < common_speculative_adapt::burst ? 3 : 2), "healthy warm-up probes {3, 2}");
            a.on_block(n, n, 100.0 + n * 12.0);
        }
        require(a.choose(0, 3) == 3, "healthy warm-up picks optimal n=3 without warming n=1,0");
        require(!a.is_probing(0, 3), "healthy warm-up exits probing after finalizing {3, 2}");
        require(a.c_len[0] == 0 && a.c_len[1] == 0 && a.c_len[2] > 0 && a.c_len[3] > 0,
                "n=0 and n=1 remain unprobed after healthy early-exit warm-up");
    }
    // when {n_max, n_max - 1} show poor acceptance, warm-up continues immediately to n_max - 2 .. 0
    {
        common_speculative_adapt a;
        for (int i = 0; i < 4 * common_speculative_adapt::burst; ++i) {
            const int n = a.choose(0, 3);
            require(n == 3 - i / common_speculative_adapt::burst, "poor acceptance warms all 3,2,1,0");
            if (n == 0) {
                a.on_plain(100.0);
            } else {
                a.on_block(n, 0, 100.0 + n * 12.0);
            }
        }
        require(a.c_len[0] > 0 && a.c_len[1] > 0 && a.c_len[2] > 0 && a.c_len[3] > 0,
                "poor acceptance measures every length 0..3");
    }
    // a change of length that costs a lot once does not make the length that keeps running look slow
    require(settle(100.0, 100.0, 5.0, 3, 3, true, 400.0) == 0, "switching cost, rows dear");
    require(settle(100.0, 10.0, 2.0, 3, 3, true, 400.0) == 3, "switching cost, rows cheap");
    // a row costs little and every draft is accepted: the longest draft
    require(settle(100.0, 10.0, 2.0, 3, 3) == 3, "cheap rows, all accepted");
    // a row costs as much as a token (a decode bound by the drive): no draft
    require(settle(100.0, 100.0, 5.0, 3, 3) == 0, "rows as dear as tokens");
    // rows are cheap but only the first draft token is ever accepted: one
    require(settle(100.0, 20.0, 2.0, 1, 3) == 1, "only the first accepted");
    // no draft is ever accepted: no draft
    require(settle(100.0, 10.0, 2.0, 0, 3) == 0, "nothing accepted");
    // the head never proposes: its steps only cost time
    require(settle(100.0, 10.0, 2.0, 3, 3, false) == 0, "never proposed");
    // Periodic re-probe caps prior sample weight (reprobe_prior_cap) rather than zeroing history:
    // (a) 30 clean samples are NOT discarded by 3 unlucky tokens on a single re-probe;
    // (b) a length slow in its cold start (200 ms) and fast later (60 ms vs 65 ms/tok) still converges and wins.
    {
        common_speculative_adapt a;
        const int burst = common_speculative_adapt::burst;
        // Build 30+ clean samples at length 2 (rate = 3/120 = 0.025) and length 3 (rate = 3.2/125 = 0.0256).
        for (int i = 0; i < 40; ++i) {
            a.on_block(2, 2, 120.0);
        }
        for (int i = 0; i < 40; ++i) {
            a.on_block(3, 2, 125.0);
        }
        a.n_len[3] = 3.2;
        a.n_warm = 2; // steady state on [2, 3]
        a.n_best = common_speculative_adapt::probe_every;
        // Trigger re-probe of length 2.
        const int p = a.choose(2, 3);
        require(p == 2, "re-probe selects non-best length 2");
        require(a.c_len[2] == common_speculative_adapt::reprobe_prior_cap &&
                a.cn_len[2] == common_speculative_adapt::reprobe_prior_cap,
                "re-probe caps prior weight instead of zeroing history");
        // Inject 3 unlucky 0-accept steps on length 2: n_len[2] must stay smoothed > 1.5 (not collapse to 1.0).
        a.on_block(2, 0, 120.0);
        for (int k = 1; k < burst; ++k) {
            require(a.choose(2, 3) == 2, "stays in re-probe burst");
            a.on_block(2, 0, 120.0);
        }
        require(a.n_len[2] > 1.5, "capped prior weight prevents 3 unlucky tokens from erasing history");
        // Finalize previous re-probe burst with 1 steady-state step at length 3, then test rebuild skip mid-reprobe.
        require(a.choose(2, 3) == 3, "returns to best length 3 after re-probe");
        a.on_block(3, 2, 125.0, false);
        a.probe_wait[2] = 0;
        a.n_best = common_speculative_adapt::probe_every;
        require(a.choose(2, 3) == 2, "second re-probe starts");
        a.on_block(2, 2, 120.0, false); // step 0 (!same_len)
        require(a.choose(2, 3) == 2, "re-probe step 1");
        a.on_block(2, 2, 500.0, /*graph_rebuilt=*/true); // skipped, must extend hold!
        require(a.hold == 2, "graph rebuild mid-reprobe extends burst using burst_samples");
        require(std::fabs(a.t_len[2] - 120.0) < 1e-6, "500 ms capture spike skipped during re-probe");
    }
    {
        common_speculative_adapt a;
        const int burst = common_speculative_adapt::burst;
        // Length 0 starts cold (200 ms) then runs warm (60 ms); length 1 gives 2 tok in 130 ms (65 ms/tok).
        // With reprobe_prior_cap=4, the first re-probe blends smoothly (200 -> 130 ms) rather than zeroing,
        // and repeated re-probes converge below 65 ms so length 0 wins.
        for (int i = 0; i < 2 * burst + common_speculative_adapt::probe_every + burst; ++i) {
            if (a.choose(0, 1) == 0) {
                a.on_plain(i < burst ? 200.0 : 60.0);
            } else {
                a.on_block(1, 1, 130.0);
            }
        }
        require(std::fabs(a.t_len[0] - 130.0) < 1e-6, "first re-probe blends cold start smoothly (200 -> 130 ms)");
        for (int i = 0; i < 36 * (common_speculative_adapt::probe_every + burst); ++i) {
            if (a.choose(0, 1) == 0) {
                a.on_plain(60.0);
            } else {
                a.on_block(1, 1, 130.0);
            }
        }
        require(a.best(0, 1) == 0, "a length probed again after a cold start converges smoothly and wins");
    }
    // when rows are cost-dominated (100% acceptance, but marginal row slower than rate_of(n_max - 1)),
    // warm-up still continues immediately to n_max - 2 .. 0 instead of exiting early
    {
        common_speculative_adapt a;
        for (int i = 0; i < 4 * common_speculative_adapt::burst; ++i) {
            const int n = a.choose(0, 3);
            require(n == 3 - i / common_speculative_adapt::burst, "cost-dominated rows warm all 3,2,1,0");
            if (n == 0) {
                a.on_plain(100.0);
            } else {
                a.on_block(n, n, 100.0 + n * 105.0);
            }
        }
        require(a.best(0, 3) == 0, "cost-dominated rows immediately identify plain decode best");
    }
    // nothing to draft
    {
        common_speculative_adapt a;
        require(a.choose(0, 0) == 0, "n_max 0");
    }
    // a minimum: the lengths below it never run; rows as dear as tokens settle on the shortest length allowed
    {
        std::vector<int> all;
        require(settle(100.0, 100.0, 5.0, 3, 3, true, 0.0, 1, &all) == 1, "the minimum, rows dear");
        require(*std::min_element(all.begin(), all.end()) == 1, "no length below the minimum");
        require(settle(100.0, 10.0, 2.0, 3, 3, true, 0.0, 2) == 3, "the minimum, rows cheap");
    }
    // a minimum equal to the maximum fixes the length, whatever the steps take
    {
        std::vector<int> all;
        settle(100.0, 100.0, 5.0, 0, 3, true, 0.0, 3, &all);
        require(std::all_of(all.begin(), all.end(), [](int n) { return n == 3; }), "a fixed length");
        common_speculative_adapt a;
        require(a.choose(5, 2) == 2, "a minimum above the maximum");
    }
    // a one-time graph rebuild mid-burst (e.g. kpool_pad growth or unseen verify row count while n == a.last)
    // must not poison draft_len=2/3 into locking onto draft_len=1
    {
        common_speculative_adapt a;
        int prev = -1;
        int streak = 0;
        std::vector<int> runs(4, 0);
        for (int i = 0; i < 400; ++i) {
            const int n = a.choose(0, 3);
            streak = (n == prev) ? streak + 1 : 0;
            prev = n;
            // Inject a +250 ms one-time graph rebuild on step 1 of draft_len 2 and 3 bursts
            // (and periodically every 20 steps in steady state).
            const bool rebuild = (n >= 2 && streak == 1) || (streak > 1 && streak % 20 == 0);
            const double extra = rebuild ? 250.0 : 0.0;
            if (n == 0) {
                a.on_plain(100.0 + extra, rebuild);
            } else {
                a.on_block(n, n, 100.0 + n * 10.0 + n * 2.0 + extra, rebuild);
            }
            if (i >= 200) {
                runs[n]++;
            }
        }
        const int best = int(std::max_element(runs.begin(), runs.end()) - runs.begin());
        require(best == 3, "one-time graph rebuild mid-burst does not poison draft_len=2/3");
        require(std::fabs(a.t_len[3] - 136.0) < 1e-6, "skipped graph rebuilds leave steady-state t_len[3] unpoisoned");
    }
    // graph rebuilds during on_empty + on_plain are also skipped without poisoning
    {
        common_speculative_adapt a;
        a.on_block(2, 2, 120.0, false); // establishes last=2 (not measured)
        a.on_block(2, 2, 120.0, false); // measured: t_len[2] = 120.0, c_len[2] = 1
        require(a.c_len[2] == 1 && std::fabs(a.t_len[2] - 120.0) < 1e-6, "baseline length 2 measured");
        a.on_empty(2, 500.0, true);     // draft step incurred graph rebuild
        a.on_plain(100.0, false);       // must skip because pending_rebuilt=true
        require(a.c_len[2] == 1 && std::fabs(a.t_len[2] - 120.0) < 1e-6, "on_empty graph rebuild skipped");
        a.on_empty(2, 4.0, false);
        a.on_plain(500.0, true);        // plain verify incurred graph rebuild
        require(a.c_len[2] == 1 && std::fabs(a.t_len[2] - 120.0) < 1e-6, "on_plain graph rebuild skipped");
        a.interrupt();
        require(a.rebuild_skips == 0 && !a.pending_rebuilt, "interrupt resets rebuild tracking");
    }
    // when every step rebuilds (no graph reuse at all), max_rebuild_skips cap still lets bursts measure and converge
    {
        common_speculative_adapt a;
        std::vector<int> runs(4, 0);
        for (int i = 0; i < 400; ++i) {
            const int n = a.choose(0, 3);
            if (n == 0) {
                a.on_plain(100.0, /*graph_rebuilt=*/true);
            } else {
                a.on_block(n, n, 100.0 + n * 10.0 + n * 2.0, /*graph_rebuilt=*/true);
            }
            if (i >= 200) {
                runs[n]++;
            }
        }
        require(a.c_len.size() == 4 && a.c_len[0] > 0 && a.c_len[1] > 0 && a.c_len[2] > 0 && a.c_len[3] > 0,
                "every length still measured when all steps report graph_rebuilt");
        const int best = int(std::max_element(runs.begin(), runs.end()) - runs.begin());
        require(best == 3, "non-reusing machine still settles on optimal length");
    }
    // Decoupled step-0 acceptance accuracy: high switch_ms updates n_len/cn_len without polluting t_len/c_len
    {
        common_speculative_adapt a;
        a.on_block(2, 2, 900.0); // step 0 (!same_len): huge switch cost, 3 tokens produced
        require(a.cn_len.size() == 3 && a.cn_len[2] == 1, "step-0 updates cn_len");
        require(std::fabs(a.n_len[2] - 3.0) < 1e-6, "step-0 updates n_len with exact token count");
        require(a.c_len[2] == 0 && a.t_len[2] == 0.0, "step-0 skips t_len and c_len");

        a.on_block(2, 1, 120.0); // step 1: 2 tokens, 120 ms
        a.on_block(2, 0, 124.0); // step 2: 1 token, 124 ms
        require(a.cn_len[2] == 3, "3 acceptance samples collected in 3-step burst");
        require(std::fabs(a.n_len[2] - 2.0) < 1e-6, "n_len is exact mean of all 3 steps (3, 2, 1)");
        require(a.c_len[2] == 2, "2 clean timing samples collected in 3-step burst");
        require(std::fabs(a.t_len[2] - 122.0) < 1e-6, "t_len is unpolluted by 900 ms switch cost");
    }

    // Short-output (128-token) overhead bound for len=2 greedy, len=1 (temp > 0), and len=0 (SSD-bound)
    {
        // (a) len=2 greedy: t1=100, row_ms=10, step_ms=2, ok=2 -> oracle len=2 gives 3 tok in 124 ms (41.33 ms/tok)
        {
            common_speculative_adapt a;
            int tokens = 0;
            double total_ms = 0.0;
            while (tokens < 128) {
                const int n = a.choose(0, 3);
                const int acc = std::min(n, 2);
                const double ms = 100.0 + n * 12.0;
                if (n == 0) {
                    a.on_plain(ms);
                } else {
                    a.on_block(n, acc, ms);
                }
                tokens += 1 + acc;
                total_ms += ms;
            }
            const double oracle_ms_per_tok = 124.0 / 3.0;
            const double actual_ms_per_tok = total_ms / tokens;
            require(actual_ms_per_tok <= oracle_ms_per_tok * 1.08,
                    "128-token overhead bound for len=2 greedy (<= 8%)");
        }

        // (b) len=1 non-greedy (temp > 0, stochastic geometric acceptance p=0.40 averaged across seeds)
        {
            const double t1 = 100.0, row_ms = 21.0, step_ms = 4.0, p = 0.40;
            const double oracle_ms_per_tok = (t1 + row_ms + step_ms) / (1.0 + p);
            double sum_ms = 0.0;
            int    sum_tok = 0;
            for (uint64_t seed = 1; seed <= 32; ++seed) {
                std::mt19937_64 rng(seed * 0x9e3779b97f4a7c15ULL);
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                common_speculative_adapt a;
                int tokens = 0;
                while (tokens < 128) {
                    const int n = a.choose(0, 3);
                    int acc = 0;
                    while (acc < n && u01(rng) < p) {
                        ++acc;
                    }
                    const double ms = t1 + n * (row_ms + step_ms);
                    if (n == 0) {
                        a.on_plain(ms);
                    } else {
                        a.on_block(n, acc, ms);
                    }
                    tokens += 1 + acc;
                    sum_ms += ms;
                }
                sum_tok += tokens;
            }
            const double actual_ms_per_tok = sum_ms / sum_tok;
            require(actual_ms_per_tok <= oracle_ms_per_tok * 1.08,
                    "128-token overhead bound for len=1 temp>0 (<= 8%)");
        }

        // (c) len=0 SSD-bound: t1=100, row_ms=100, step_ms=5, ok=1 -> oracle len=0 gives 1 tok in 100 ms
        {
            common_speculative_adapt a;
            int tokens = 0;
            double total_ms = 0.0;
            while (tokens < 128) {
                const int n = a.choose(0, 3);
                const int acc = std::min(n, 1);
                const double ms = 100.0 + n * 105.0;
                if (n == 0) {
                    a.on_plain(ms);
                } else {
                    a.on_block(n, acc, ms);
                }
                tokens += 1 + acc;
                total_ms += ms;
            }
            const double oracle_ms_per_tok = 100.0;
            const double actual_ms_per_tok = total_ms / tokens;
            require(actual_ms_per_tok <= oracle_ms_per_tok * 1.10,
                    "128-token overhead bound for len=0 SSD-bound (<= 10%)");
        }
    }

    // Non-greedy (temp > 0) stochastic geometric acceptance convergence: p=0.40 -> len=1, p=0.65 -> len=2
    {
        auto run_stochastic = [](double p, double t1, double row_ms, double step_ms, int expected_len) {
            int wins = 0;
            const int n_seeds = 24;
            for (int seed = 0; seed < n_seeds; ++seed) {
                std::mt19937_64 rng((uint64_t) (seed + 1) * 0xbf58476d1ce4e5b9ULL);
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                common_speculative_adapt a;
                std::vector<int> runs(4, 0);
                for (int i = 0; i < 1200; ++i) {
                    const int n = a.choose(0, 3);
                    int acc = 0;
                    while (acc < n && u01(rng) < p) {
                        ++acc;
                    }
                    const double ms = t1 + n * (row_ms + step_ms);
                    if (n == 0) {
                        a.on_plain(ms);
                    } else {
                        a.on_block(n, acc, ms);
                    }
                    if (i >= 600) {
                        runs[n]++;
                    }
                }
                const int settled = int(std::max_element(runs.begin(), runs.end()) - runs.begin());
                if (settled == expected_len) {
                    ++wins;
                }
            }
            return wins;
        };
        // Cost curve t(n) = 100 + 22*n: optimal rate is len=1 for p=0.40 (0.01148 vs 0.01083/0.01000)
        // and len=2 for p=0.65 (0.01439 vs 0.01352/0.01414).
        require(run_stochastic(0.40, 100.0, 18.0, 4.0, 1) >= 20,
                "stochastic geometric temp>0 (p=0.40) converges to len=1");
        require(run_stochastic(0.65, 100.0, 18.0, 4.0, 2) >= 15,
                "stochastic geometric temp>0 (p=0.65) converges to len=2");
    }

    // Dominated-length exponential backoff over 600 steps (both speculative best and SSD-bound plain decode)
    {
        // (a) Best is len=3 (ok=3, rows cheap): lengths 0, 1, 2 are dominated and back off
        {
            common_speculative_adapt a;
            std::vector<int> post_warm_runs(4, 0);
            const int warm_steps = 4 * common_speculative_adapt::burst;
            for (int i = 0; i < 600; ++i) {
                const int n = a.choose(0, 3);
                const double ms = 100.0 + n * 12.0;
                if (n == 0) {
                    a.on_plain(ms);
                } else {
                    a.on_block(n, n, ms);
                }
                if (i >= warm_steps) {
                    post_warm_runs[n]++;
                }
            }
            require(a.probe_backoff[0] == common_speculative_adapt::max_backoff,
                    "dominated len=0 reaches max_backoff");
            require(a.probe_backoff[1] == common_speculative_adapt::max_backoff,
                    "dominated len=1 reaches max_backoff");
            require(a.probe_backoff[2] == common_speculative_adapt::max_backoff,
                    "dominated len=2 reaches max_backoff");
            const int probe_steps = post_warm_runs[0] + post_warm_runs[1] + post_warm_runs[2];
            require(probe_steps <= 18, "dominated lengths incur <= 18 probe steps in 600 steps (< 3%)");
        }

        // (b) SSD-bound plain decode (b=0): len=1 respects cap=1 safeguard while len=2/3 hit max_backoff
        {
            common_speculative_adapt a;
            std::vector<int> post_warm_runs(4, 0);
            const int warm_steps = 4 * common_speculative_adapt::burst;
            for (int i = 0; i < 600; ++i) {
                const int n = a.choose(0, 3);
                const double ms = 100.0 + n * 105.0;
                if (n == 0) {
                    a.on_plain(ms);
                } else {
                    a.on_block(n, n, ms);
                }
                if (i >= warm_steps) {
                    post_warm_runs[n]++;
                }
            }
            require(a.probe_backoff[1] == 1, "plain-decode safeguard caps len=1 backoff at 1");
            require(a.probe_backoff[2] == common_speculative_adapt::max_backoff,
                    "SSD-bound len=2 jumps to max_backoff via hard cost ceiling");
            require(a.probe_backoff[3] == common_speculative_adapt::max_backoff,
                    "SSD-bound len=3 jumps to max_backoff via hard cost ceiling");
            require(post_warm_runs[1] >= post_warm_runs[2] && post_warm_runs[1] >= post_warm_runs[3],
                    "len=1 is re-checked at least as often as len=2/3 under plain-decode safeguard");
            const int probe_steps = post_warm_runs[1] + post_warm_runs[2] + post_warm_runs[3];
            require(probe_steps <= 24, "SSD-bound dominated lengths incur <= 24 probe steps in 600 steps");
        }
    }

    // Bidirectional phase shift (prose <-> code): adapts cleanly in both directions
    {
        // (a) Prose (ok=1 -> len=1) -> Code (ok=3 -> len=3) -> Prose (ok=1 -> len=1)
        {
            common_speculative_adapt a;
            std::vector<int> p1(4, 0), p2(4, 0), p3(4, 0);
            for (int i = 0; i < 1500; ++i) {
                const int ok = (i >= 500 && i < 1000) ? 3 : 1;
                const int n = a.choose(0, 3);
                const double ms = 100.0 + n * 12.0;
                if (n == 0) {
                    a.on_plain(ms);
                } else {
                    a.on_block(n, std::min(n, ok), ms);
                }
                if (i >= 300 && i < 500)   { p1[n]++; }
                if (i >= 800 && i < 1000)  { p2[n]++; }
                if (i >= 1300 && i < 1500) { p3[n]++; }
            }
            const int b1 = int(std::max_element(p1.begin(), p1.end()) - p1.begin());
            const int b2 = int(std::max_element(p2.begin(), p2.end()) - p2.begin());
            const int b3 = int(std::max_element(p3.begin(), p3.end()) - p3.begin());
            require(b1 == 1, "phase 1 (prose ok=1) settles on len=1");
            require(b2 == 3, "phase 2 (code ok=3) adapts up to len=3");
            require(b3 == 1, "phase 3 (prose ok=1) adapts back down to len=1");
        }

        // (b) Plain decode (ok=0 -> len=0) -> Code (ok=3 -> len=3) -> Plain decode (ok=0 -> len=0)
        // Verifies plain-decode cap=1 safeguard allows recovering upward from len=0 despite constant r_0.
        {
            common_speculative_adapt a;
            std::vector<int> p1(4, 0), p2(4, 0), p3(4, 0);
            for (int i = 0; i < 1800; ++i) {
                const int ok = (i >= 600 && i < 1200) ? 3 : 0;
                const int n = a.choose(0, 3);
                const double ms = 100.0 + n * 12.0;
                if (n == 0) {
                    a.on_plain(ms);
                } else {
                    a.on_block(n, std::min(n, ok), ms);
                }
                if (i >= 400 && i < 600)   { p1[n]++; }
                if (i >= 1000 && i < 1200) { p2[n]++; }
                if (i >= 1600 && i < 1800) { p3[n]++; }
            }
            const int b1 = int(std::max_element(p1.begin(), p1.end()) - p1.begin());
            const int b2 = int(std::max_element(p2.begin(), p2.end()) - p2.begin());
            const int b3 = int(std::max_element(p3.begin(), p3.end()) - p3.begin());
            require(b1 == 0, "phase 1 (no acceptance) settles on len=0");
            require(b2 == 3, "phase 2 (code ok=3) recovers upward from len=0 to len=3");
            require(b3 == 0, "phase 3 (no acceptance) adapts back down to len=0");
        }

        // (c) Stochastic temp>0 prose (p=0.40 -> len=1) -> code (p=0.75 -> len=2/3) -> prose (p=0.40 -> len=1)
        {
            int ok1 = 0, ok2 = 0, ok3 = 0;
            const int n_seeds = 24;
            for (int seed = 0; seed < n_seeds; ++seed) {
                std::mt19937_64 rng((uint64_t) (seed + 1) * 0x9e3779b97f4a7c15ULL);
                std::uniform_real_distribution<double> u01(0.0, 1.0);
                common_speculative_adapt a;
                std::vector<int> p1(4, 0), p2(4, 0), p3(4, 0);
                for (int i = 0; i < 1800; ++i) {
                    const double p = (i >= 600 && i < 1200) ? 0.75 : 0.40;
                    const int n = a.choose(0, 3);
                    int acc = 0;
                    while (acc < n && u01(rng) < p) {
                        ++acc;
                    }
                    const double ms = 100.0 + n * 22.0;
                    if (n == 0) {
                        a.on_plain(ms);
                    } else {
                        a.on_block(n, acc, ms);
                    }
                    if (i >= 300 && i < 600)   { p1[n]++; }
                    if (i >= 900 && i < 1200)  { p2[n]++; }
                    if (i >= 1500 && i < 1800) { p3[n]++; }
                }
                if (int(std::max_element(p1.begin(), p1.end()) - p1.begin()) == 1) { ++ok1; }
                if (int(std::max_element(p2.begin(), p2.end()) - p2.begin()) >= 2) { ++ok2; }
                if (int(std::max_element(p3.begin(), p3.end()) - p3.begin()) == 1) { ++ok3; }
            }
            require(ok1 >= 18, "stochastic phase 1 (prose p=0.40) settles on len=1");
            require(ok2 >= 22, "stochastic phase 2 (code p=0.75) adapts up to len>=2");
            require(ok3 >= 18, "stochastic phase 3 (prose p=0.40) adapts back down to len=1");
        }
    }

    test_draft_mtp_p_min_and_fast_step();
    std::printf("ok\n");
    return 0;
}
