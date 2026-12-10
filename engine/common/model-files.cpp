// SPDX-License-Identifier: Apache-2.0
#include "model-files.h"

#include "common.h"
#include "gguf.h"
#include "ggml.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>

namespace fs = std::filesystem;

static constexpr const char * TABLE_TENSOR = "per_layer_token_embd.weight";

// draft models of a target model, which run no text of their own
static bool is_draft_arch(const std::string & arch) {
    return arch == "dflash" || arch == "dflash2" || arch == "dspark" || arch == "eagle3" || arch == "eagle" ||
        string_ends_with(arch, "-assistant") || string_ends_with(arch, "_assistant");
}

static std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

// letters and digits in lower case, all else a dash: names that differ in their separators only compare equal
static std::string comparable(const std::string & s) {
    std::string out;
    for (unsigned char c : s) {
        if (std::isalnum(c)) {
            out += char(std::tolower(c));
        } else if (!out.empty() && out.back() != '-') {
            out += '-';
        }
    }
    return out;
}

static size_t common_prefix(const std::string & a, const std::string & b) {
    size_t n = 0;
    while (n < a.size() && n < b.size() && a[n] == b[n]) {
        ++n;
    }
    return n;
}

static std::string file_stem(const std::string & path) {
    return fs::path(path).stem().string();
}

static int64_t kv_int(const gguf_context * ctx, const std::string & key, int64_t fallback = 0) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        return fallback;
    }
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT8:  return gguf_get_val_u8 (ctx, id);
        case GGUF_TYPE_INT8:   return gguf_get_val_i8 (ctx, id);
        case GGUF_TYPE_UINT16: return gguf_get_val_u16(ctx, id);
        case GGUF_TYPE_INT16:  return gguf_get_val_i16(ctx, id);
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(ctx, id);
        case GGUF_TYPE_INT32:  return gguf_get_val_i32(ctx, id);
        case GGUF_TYPE_INT64:  return gguf_get_val_i64(ctx, id);
        case GGUF_TYPE_UINT64: return int64_t(gguf_get_val_u64(ctx, id));
        default:               return fallback;
    }
}

static std::string kv_str(const gguf_context * ctx, const std::string & key) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    return id >= 0 && gguf_get_kv_type(ctx, id) == GGUF_TYPE_STRING ? gguf_get_val_str(ctx, id) : "";
}

common_gguf_info common_gguf_inspect(const std::string & path) {
    common_gguf_info info;
    info.path = path;

    gguf_context * ctx = gguf_init_from_file(path.c_str(), { /*.no_alloc =*/ true, /*.ctx =*/ nullptr });
    if (!ctx) {
        return info;
    }

    info.arch            = kv_str(ctx, "general.architecture");
    info.split_no        = int(kv_int(ctx, "split.no"));
    info.split_count     = int(kv_int(ctx, "split.count"));
    info.n_tensors       = gguf_get_n_tensors(ctx);
    info.n_tensors_split = kv_int(ctx, "split.tensors.count");
    info.n_nextn         = uint32_t(kv_int(ctx, info.arch + ".nextn_predict_layers"));

    const std::string type = kv_str(ctx, "general.type");

    bool has_first_block = false; // blk.0: an MTP head's file holds the block after the model's last only
    bool has_blocks      = false;
    for (int64_t i = 0; i < info.n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(ctx, i);
        info.size_tensors += gguf_get_tensor_size(ctx, i);
        info.has_nextn  |= std::strstr(name, ".nextn.") != nullptr;
        has_first_block |= std::strncmp(name, "blk.0.", 6) == 0;
        has_blocks      |= std::strncmp(name, "blk.", 4) == 0;
    }

    if (info.n_tensors == 1 && std::strcmp(gguf_get_tensor_name(ctx, 0), TABLE_TENSOR) == 0) {
        info.role = COMMON_GGUF_ROLE_TABLE;
    } else if (info.split_count > 1 && info.split_no > 0) {
        info.role = COMMON_GGUF_ROLE_SPLIT;
    } else if (info.arch == "clip" || type == "mmproj") {
        info.role = COMMON_GGUF_ROLE_MMPROJ;
    } else if (info.arch.empty() || type == "adapter" || type == "imatrix" || info.arch == "imatrix" ||
            (info.n_tensors == 0 && info.split_count <= 1)) {
        info.role = COMMON_GGUF_ROLE_OTHER;
    } else if (is_draft_arch(info.arch) || (info.has_nextn && has_blocks && !has_first_block && info.split_count <= 1)) {
        info.role = COMMON_GGUF_ROLE_DRAFT;
    } else {
        info.role = COMMON_GGUF_ROLE_MODEL;
    }

    gguf_free(ctx);
    return info;
}

std::vector<std::string> common_gguf_split_paths(const std::string & path, int split_count) {
    std::vector<char> buf(path.size() + 64);
    if (split_count <= 1 || !llama_split_prefix(buf.data(), buf.size(), path.c_str(), 0, split_count)) {
        return { path };
    }
    const std::string prefix(buf.data());
    std::vector<std::string> paths;
    for (int i = 0; i < split_count; ++i) {
        if (llama_split_path(buf.data(), buf.size(), prefix.c_str(), i, split_count)) {
            paths.emplace_back(buf.data());
        }
    }
    return paths;
}

static bool is_file(const std::string & path) {
    std::error_code ec;
    return fs::is_regular_file(fs::path(path), ec);
}

// the files of DIR, sorted; none when it cannot be read
static std::vector<std::string> files_of(const fs::path & dir, bool tables) {
    std::vector<std::string> out;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code ec_file;
        const std::string name = lower(it->path().filename().string());
        // .gguf_file: how some publishers keep a table out of a model hub's list of models
        if ((string_ends_with(name, ".gguf") || (tables && string_ends_with(name, ".gguf_file"))) &&
                fs::is_regular_file(it->path(), ec_file)) {
            out.push_back(it->path().string());
        }
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::string common_model_find_table(const common_gguf_info & info) {
    // The loader takes a table in place of one split. Names it does not find are left to it to report.
    if (info.role != COMMON_GGUF_ROLE_MODEL || info.split_count <= 1) {
        return "";
    }
    size_t missing = 0;
    for (const auto & path : common_gguf_split_paths(info.path, info.split_count)) {
        missing += !is_file(path);
    }
    if (missing != 1) {
        return "";
    }

    const fs::path dir = fs::path(info.path).parent_path();
    const fs::path here = dir.empty() ? fs::path(".") : dir;
    std::vector<fs::path> dirs = { here };
    for (const fs::path & base : { here, here / ".." }) {
        for (const char * name : { "ngram", "engram", "ple" }) {
            dirs.push_back(base / name);
        }
    }

    const std::string stem = comparable(file_stem(info.path));

    // the table published for this model, then the one closest by name, then the most precise
    using rank = std::tuple<bool, size_t, size_t>;
    std::string best;
    rank best_rank;
    for (const auto & folder : dirs) {
        for (const auto & path : files_of(folder, true)) {
            const std::string name = lower(fs::path(path).filename().string());
            if (name.find("mmproj") != std::string::npos) {
                continue;
            }
            const common_gguf_info table = common_gguf_inspect(path);
            if (table.role != COMMON_GGUF_ROLE_TABLE) {
                continue;
            }
            const bool numbered = table.split_count > 1;
            if (numbered && (table.split_count != info.split_count ||
                    (table.n_tensors_split && info.n_tensors_split && table.n_tensors_split != info.n_tensors_split))) {
                continue; // another model's
            }
            const size_t shared = common_prefix(stem, comparable(file_stem(path)));
            if (shared < 3) {
                continue; // nothing in common with the model's name
            }
            const rank r { numbered, shared, table.size_tensors };
            if (best.empty() || r > best_rank) {
                best = path;
                best_rank = r;
            }
        }
    }
    return best;
}

// the model beside the table or split PATH to load instead, or an empty string
static std::string suggest_model(const std::string & path) {
    const fs::path dir = fs::path(path).parent_path();
    const fs::path here = dir.empty() ? fs::path(".") : dir;
    const std::string stem = comparable(file_stem(path));
    std::string best;
    size_t shared_best = 2;
    for (const fs::path & folder : { here, here / ".." }) {
        for (const auto & candidate : files_of(folder, false)) {
            const size_t shared = common_prefix(stem, comparable(file_stem(candidate)));
            if (shared > shared_best && common_gguf_inspect(candidate).role == COMMON_GGUF_ROLE_MODEL) {
                best = fs::path(candidate).lexically_normal().string();
                shared_best = shared;
            }
        }
        if (!best.empty()) {
            break;
        }
    }
    return best;
}

void common_model_resolve_files(common_params_model & model) {
    if (model.path.empty() || !is_file(model.path)) {
        return; // the loader reports it
    }
    common_gguf_info info = common_gguf_inspect(model.path);

    const auto refuse = [&](const std::string & what) {
        const std::string instead = suggest_model(model.path);
        throw std::runtime_error(model.path + " is " + what + ", not a model" +
            (instead.empty() ? "" : ": load " + instead + " instead"));
    };

    if (info.role == COMMON_GGUF_ROLE_TABLE || info.role == COMMON_GGUF_ROLE_SPLIT) {
        // a split under the name of one: the model's first split is the one to load
        std::vector<char> prefix(model.path.size() + 64), first(model.path.size() + 64);
        if (info.split_count > 1 && info.split_no > 0 &&
                llama_split_prefix(prefix.data(), prefix.size(), model.path.c_str(), info.split_no, info.split_count) &&
                llama_split_path(first.data(), first.size(), prefix.data(), 0, info.split_count) && is_file(first.data())) {
            LOG_WRN("%s: %s is split %d of %d, loading the model from %s\n", __func__, model.path.c_str(),
                info.split_no + 1, info.split_count, first.data());
            model.path = first.data();
            info = common_gguf_inspect(model.path);
        } else {
            refuse(info.role == COMMON_GGUF_ROLE_TABLE ? "only a model's n-gram embedding table" :
                string_format("split %d of %d of a model", info.split_no + 1, info.split_count));
        }
    } else if (info.role == COMMON_GGUF_ROLE_MMPROJ) {
        refuse("a multimodal projector (--mmproj)");
    }

    for (const auto & shard : model.shards) {
        if (common_gguf_inspect(shard).role == COMMON_GGUF_ROLE_TABLE) {
            return; // the table was given
        }
    }
    const std::string table = common_model_find_table(info);
    if (!table.empty()) {
        LOG_INF("%s: using the n-gram table %s\n", __func__, table.c_str());
        model.shards.push_back(table);
    }
}

// the folder's models, and the folders under it; LEVEL 0 is the models folder itself
static void discover(const fs::path & dir, const std::string & name, int level, std::vector<common_local_model> & out) {
    std::vector<common_gguf_info> models;
    std::string mmproj;
    for (const auto & path : files_of(dir, false)) {
        const std::string file = lower(fs::path(path).filename().string());
        if (file.find("mmproj") != std::string::npos) {
            mmproj = path;
            continue;
        }
        const common_gguf_info info = common_gguf_inspect(path);
        if (info.role == COMMON_GGUF_ROLE_MMPROJ) {
            mmproj = path;
        } else if (info.role == COMMON_GGUF_ROLE_MODEL) {
            models.push_back(info);
        } else if (info.role != COMMON_GGUF_ROLE_NONE) {
            LOG_DBG("%s: %s is not a model of its own\n", __func__, path.c_str());
        }
    }
    for (const auto & info : models) {
        common_local_model model;
        model.path = info.path;
        if (level > 0) {
            model.path_mmproj = mmproj;
        }
        std::string stem = file_stem(info.path);
        if (info.split_count > 1) {
            size_t missing = 0;
            for (const auto & path : common_gguf_split_paths(info.path, info.split_count)) {
                missing += !is_file(path);
            }
            const std::string table = missing ? common_model_find_table(info) : "";
            if (missing && table.empty()) {
                LOG_WRN("%s: skipping %s: %zu of its %d splits missing\n", __func__, info.path.c_str(), missing, info.split_count);
                continue;
            }
            if (!table.empty()) {
                model.shards.push_back(table);
            }
            std::vector<char> prefix(info.path.size() + 64);
            if (level == 0 || models.size() > 1) {
                if (llama_split_prefix(prefix.data(), prefix.size(), info.path.c_str(), 0, info.split_count)) {
                    stem = fs::path(prefix.data()).filename().string();
                }
            }
        }
        // a folder of one model names it; in the models folder itself, and among several, its file does
        model.name = level == 0 || models.size() > 1 ? stem : name;
        out.push_back(std::move(model));
    }

    if (level >= 3) {
        return;
    }
    std::vector<fs::path> folders;
    std::error_code ec;
    for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code ec_dir;
        const std::string folder = it->path().filename().string();
        if (!folder.empty() && folder[0] != '.' && it->is_directory(ec_dir)) {
            folders.push_back(it->path());
        }
    }
    std::sort(folders.begin(), folders.end());
    for (const auto & folder : folders) {
        discover(folder, folder.filename().string(), level + 1, out);
    }
}

std::vector<common_local_model> common_models_discover(const std::string & dir) {
    std::vector<common_local_model> found;
    discover(fs::path(dir), "", 0, found);

    // names are unique: a name taken already gets its folder's in front
    std::vector<common_local_model> out;
    std::set<std::string> names;
    for (auto & model : found) {
        if (!names.insert(model.name).second) {
            model.name = fs::path(model.path).parent_path().filename().string() + "/" + model.name;
            if (!names.insert(model.name).second) {
                LOG_WRN("%s: skipping %s: another model is named %s\n", __func__, model.path.c_str(), model.name.c_str());
                continue;
            }
        }
        out.push_back(std::move(model));
    }
    return out;
}
