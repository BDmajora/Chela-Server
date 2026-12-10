// SPDX-License-Identifier: Apache-2.0
#pragma once

// What a GGUF file is, read from its header, and which files make up a model. File names alone do not say: a model's
// second split may be a lookup table published once under a name of its own (Qwen4's n-gram table), and the files
// published beside a model (draft heads, projectors, adapters) are not models either.

#include <cstdint>
#include <string>
#include <vector>

struct common_params_model;

enum common_gguf_role {
    COMMON_GGUF_ROLE_NONE,    // not a readable GGUF file
    COMMON_GGUF_ROLE_MODEL,   // a whole model, or the first split of one
    COMMON_GGUF_ROLE_SPLIT,   // a later split of a model
    COMMON_GGUF_ROLE_TABLE,   // only a model's per-layer (n-gram) embedding table
    COMMON_GGUF_ROLE_DRAFT,   // a draft model or a draft (MTP) head of a model
    COMMON_GGUF_ROLE_MMPROJ,  // a multimodal projector
    COMMON_GGUF_ROLE_OTHER,   // an adapter, an importance matrix, a vocabulary, ...
};

struct common_gguf_info {
    common_gguf_role role = COMMON_GGUF_ROLE_NONE;

    std::string path;
    std::string arch;

    int      split_no    = 0;
    int      split_count = 0; // 0 or 1 when the file is not a split
    int64_t  n_tensors   = 0; // in this file
    int64_t  n_tensors_split = 0; // in all the splits, 0 when the file does not say
    uint32_t n_nextn     = 0; // the MTP blocks the model declares
    bool     has_nextn   = false; // whether this file holds an MTP block's tensors
    size_t   size_tensors = 0; // bytes
};

common_gguf_info common_gguf_inspect(const std::string & path);

// the splits of the model whose first split is PATH, by their names, the first included
std::vector<std::string> common_gguf_split_paths(const std::string & path, int split_count);

// the embedding table file that completes the model INFO: one of its splits is missing and only that table can be in it.
// Looked for beside the model and in its ngram, engram and ple folders. Empty when there is none.
std::string common_model_find_table(const common_gguf_info & info);

// Completes MODEL's files before it loads: the path of a later split becomes the first split's, and a missing n-gram
// table is added to the shards. Throws std::runtime_error, saying what to load instead, for a file that is not a model.
void common_model_resolve_files(common_params_model & model);

struct common_local_model {
    std::string name;
    std::string path;
    std::string path_mmproj;         // can be empty
    std::vector<std::string> shards; // extra shards (--shard)
};

// the complete models in DIR and the folders under it
std::vector<common_local_model> common_models_discover(const std::string & dir);
