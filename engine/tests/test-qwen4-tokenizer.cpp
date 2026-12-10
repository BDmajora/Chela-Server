// SPDX-License-Identifier: Apache-2.0
#include "gguf.h"
#include "llama.h"

#include <cstdio>
#include <vector>

// The fixture contains "abc" but no merge that produces it. Qwen4 takes a
// whole vocabulary match within one regex piece. Qwen3.5 still applies BPE.
static bool check(const char * pre, const std::vector<llama_token> & expected) {
    gguf_context * meta = gguf_init_empty();
    gguf_set_val_str(meta, "general.architecture", "qwen2");
    gguf_set_val_str(meta, "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(meta, "tokenizer.ggml.pre", pre);
    const char * tokens[] = {"a", "b", "c", "ab", "abc", "1", "abc1", "<|endoftext|>"};
    const char * merges[] = {"a b"};
    gguf_set_arr_str(meta, "tokenizer.ggml.tokens", tokens, 8);
    gguf_set_val_u32(meta, "tokenizer.ggml.bos_token_id", 7);
    gguf_set_val_u32(meta, "tokenizer.ggml.eos_token_id", 7);
    gguf_set_arr_str(meta, "tokenizer.ggml.merges", merges, 1);
    llama_model_params params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    llama_model * model = llama_model_init_from_user(meta, nullptr, nullptr, params);
    bool ok = false;
    if (model) {
        llama_token result[4];
        int n = llama_tokenize(llama_model_get_vocab(model), "abc1", 4, result, 4, false, false);
        ok = n >= 0 && std::vector<llama_token>(result, result + n) == expected;
        llama_model_free(model);
    }
    gguf_free(meta);
    if (!ok) {
        std::fprintf(stderr, "%s: unexpected tokenization of abc1\n", pre);
    }
    return ok;
}

int main() {
    llama_backend_init();
    bool ok = check("qwen4", {4, 5}) && check("qwen35", {3, 2, 5});
    llama_backend_free();
    return ok ? 0 : 1;
}
