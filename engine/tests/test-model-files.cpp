// SPDX-License-Identifier: Apache-2.0
// Which files make up a model, read from their headers (common/model-files.h), over the layouts models are published in.
#include "common.h"
#include "gguf.h"
#include "ggml.h"
#include "model-files.h"

#undef NDEBUG
#include <cassert>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct spec {
    std::string arch, type = "model";
    int split_no = 0, split_count = 0, split_tensors = 0;
    std::vector<std::string> tensors;
    ggml_type tensor_type = GGML_TYPE_F32;
};

static void write(const fs::path & path, const spec & s) {
    fs::create_directories(path.parent_path());
    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, false });
    gguf_context * out = gguf_init_empty();
    if (!s.arch.empty()) {
        gguf_set_val_str(out, "general.architecture", s.arch.c_str());
        gguf_set_val_str(out, "general.type", s.type.c_str());
    }
    if (s.split_count) {
        gguf_set_val_u16(out, "split.no", uint16_t(s.split_no));
        gguf_set_val_u16(out, "split.count", uint16_t(s.split_count));
        gguf_set_val_i32(out, "split.tensors.count", s.split_tensors);
    }
    for (const auto & name : s.tensors) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, s.tensor_type, 32);
        ggml_set_name(t, name.c_str());
        gguf_add_tensor(out, t);
    }
    assert(gguf_write_to_file(out, path.string().c_str(), false));
    gguf_free(out);
    ggml_free(ctx);
}

static const std::vector<std::string> body = { "token_embd.weight", "blk.0.ffn_up_exps.weight", "blk.1.nextn.eh_proj.weight" };

static spec first(int count)  { return { "qwen4exp", "model", 0, count, 4, body }; }
static spec table(int no, int count, ggml_type type = GGML_TYPE_Q8_0) {
    return { "", "", no, count, count > 1 ? 4 : 882, { "per_layer_token_embd.weight" }, type };
}

static std::vector<std::string> names(const std::vector<common_local_model> & models) {
    std::vector<std::string> out;
    for (const auto & m : models) { out.push_back(m.name); }
    return out;
}

static std::string resolve_error(const fs::path & path) {
    common_params_model m;
    m.path = path.string();
    try { common_model_resolve_files(m); } catch (const std::runtime_error & e) { return e.what(); }
    return "";
}

static common_params_model resolve(const fs::path & path) {
    common_params_model m;
    m.path = path.string();
    common_model_resolve_files(m);
    return m;
}

int main() {
    const fs::path root = fs::temp_directory_path() / ("test-model-files-" + std::to_string(ggml_time_us()));
    ggml_time_init();

    // one n-gram table for all of a repository's builds, under a name of its own (GSQ-RCO)
    {
        const fs::path dir = root / "shared-table";
        const fs::path model = dir / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
        write(model, first(2));
        // alone, the model misses its table: not listed, and the loader reports it
        assert(common_models_discover(dir.string()).empty());
        assert(resolve(model).shards.empty());

        write(dir / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf", table(1, 2));
        write(dir / "mmproj-Qwen4-35B-A3B-BF16.gguf", { "clip", "mmproj", 0, 0, 0, { "v.weight" } });
        auto found = common_models_discover(dir.string());
        assert(names(found) == std::vector<std::string>{ "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS" });
        assert(found[0].path == model.string());
        assert(found[0].shards.size() == 1 && fs::path(found[0].shards[0]).filename() == "Qwen4-35B-A3B-ngram-Q8_0.gguf");
        assert(resolve(model).get_paths().size() == 2);

        // the more precise of two tables
        write(dir / "ngram" / "Qwen4-35B-A3B-ngram-F16.gguf", table(1, 2, GGML_TYPE_F16));
        assert(fs::path(resolve(model).shards.at(0)).filename() == "Qwen4-35B-A3B-ngram-F16.gguf");

        // a table of another model's splits is not used
        write(dir / "ngram" / "Qwen4-35B-A3B-ngram-F32.gguf", { "", "", 1, 2, 99, { "per_layer_token_embd.weight" } });
        assert(fs::path(resolve(model).shards.at(0)).filename() == "Qwen4-35B-A3B-ngram-F16.gguf");

        // the table itself is not a model; the error names the model
        const std::string error = resolve_error(dir / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf");
        assert(error.find("n-gram") != std::string::npos && error.find("IQ3_XXS-00001-of-00002.gguf") != std::string::npos);

        // the table given by hand is kept
        common_params_model given;
        given.path = model.string();
        given.shards = { (dir / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf").string() };
        common_model_resolve_files(given);
        assert(given.shards.size() == 1);
    }

    // numbered splits (unsloth): the second one is never a model, and leads to the first
    {
        const fs::path dir = root / "numbered" / "UD-IQ3_XXS";
        const fs::path one = dir / "Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf", two = dir / "Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf";
        write(one, first(2));
        write(two, table(1, 2));
        auto found = common_models_discover(dir.parent_path().string());
        assert(names(found) == std::vector<std::string>{ "UD-IQ3_XXS" } && found[0].path == one.string() && found[0].shards.empty());
        assert(resolve(two).path == one.string());
        // the whole model stays as it is
        assert(resolve(one).shards.empty());

        // a table kept apart (engram/*.gguf_file) stands in for a missing split
        fs::remove(two);
        write(dir.parent_path() / "engram" / "Qwen4-35B-A3B-engram-IQ4_NL.gguf_file", table(0, 1));
        assert(fs::path(resolve(one).shards.at(0)).extension() == ".gguf_file");
    }

    // what is published beside a model is not one
    {
        const fs::path dir = root / "beside";
        write(dir / "Model-Q4_K_M.gguf", { "qwen4exp", "model", 0, 0, 0, body });
        write(dir / "mtp-Model-Q8_0.gguf", { "qwen4exp", "model", 0, 0, 0, { "token_embd.weight", "blk.1.nextn.eh_proj.weight" } });
        write(dir / "dflash-Model-Q8_0.gguf", { "dflash", "model", 0, 0, 0, { "blk.0.attn_q.weight" } });
        write(dir / "Model-LoRA.gguf", { "qwen4exp", "adapter", 0, 0, 0, { "blk.0.attn_q.weight.lora_a" } });
        write(dir / "Model-imatrix.gguf", { "", "", 0, 0, 0, { "blk.0.attn_q.weight.in_sum2" } });
        write(dir / "Model.mmproj-f16.gguf", { "clip", "mmproj", 0, 0, 0, { "v.weight" } });
        assert(names(common_models_discover(dir.string())) == std::vector<std::string>{ "Model-Q4_K_M" });
        // and in a folder of its own the folder names it, with its projector
        auto found = common_models_discover(root.string());
        bool seen = false;
        for (const auto & m : found) {
            seen |= m.name == "beside" && fs::path(m.path_mmproj).filename() == "Model.mmproj-f16.gguf";
        }
        assert(seen);
        assert(common_gguf_inspect((dir / "mtp-Model-Q8_0.gguf").string()).role == COMMON_GGUF_ROLE_DRAFT);
        assert(common_gguf_inspect((dir / "absent.gguf").string()).role == COMMON_GGUF_ROLE_NONE);
    }

    // several models in a folder, and a plain split model with a split missing
    {
        const fs::path dir = root / "several";
        write(dir / "repo" / "A-Q2_K.gguf", { "llama", "model", 0, 0, 0, { "blk.0.attn_q.weight" } });
        write(dir / "repo" / "B-Q2_K.gguf", { "llama", "model", 0, 0, 0, { "blk.0.attn_q.weight" } });
        write(dir / "C-00001-of-00003.gguf", first(3));
        assert((names(common_models_discover(dir.string())) == std::vector<std::string>{ "A-Q2_K", "B-Q2_K" }));
        const std::string error = resolve_error(dir / "absent" / "x.gguf");
        assert(error.empty()); // the loader reports a file that is not there
    }

    fs::remove_all(root);
    printf("model files: OK\n");
    return 0;
}
