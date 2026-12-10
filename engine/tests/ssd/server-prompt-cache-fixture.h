#pragma once

#include "chelaserver/prompt-cache.h"

#include <chrono>
#include <cstdio>
#include <functional>
#include <string>
#include <thread>
#include <vector>

// Metadata policy unit tests only: no context, serialization, host admission or
// first-touch claim. Real save/load remains covered by the native fixture.
struct server_prompt_cache_testing {
    static int64_t best_available(server_prompt_cache & cache, const server_tokens & request,
                                  const std::vector<const server_prompt *> & refused,
                                  common_context_seq_rm_type seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_FULL,
                                  const server_prompt & live = {}, bool prefer_longest = false) {
        const server_prompt_checkpoint * checkpoint = nullptr;
        int64_t n = 0;
        const auto n_live = live.tokens.get_common_prefix(request);
        auto it = cache.best_to_load(live, request, n_live, seq_rm_type, nullptr,
                                     &checkpoint, &n, refused, false, prefer_longest);
        return it == cache.states.end() ? 0 : n;
    }

    static int64_t best_compatible(server_prompt_cache & cache, const server_tokens & request,
                                   common_context_seq_rm_type seq_rm_type, llama_context * ctx,
                                   int64_t * checkpoint_tokens = nullptr, bool prewarm = false) {
        const server_prompt_checkpoint * checkpoint = nullptr;
        int64_t n = 0;
        auto it = cache.best_to_load(server_prompt{}, request, 0, seq_rm_type, ctx, &checkpoint, &n, {}, prewarm);
        if (checkpoint_tokens) {
            *checkpoint_tokens = checkpoint ? checkpoint->n_tokens : 0;
        }
        return it == cache.states.end() ? 0 : n;
    }

    static bool contains(server_prompt_cache & cache, const server_prompt & prompt,
                         common_context_seq_rm_type seq_rm_type) {
        return cache.contains(prompt, seq_rm_type);
    }

    static server_prompt * alloc_metadata(
            server_prompt_cache & cache,
            const server_prompt & prompt,
            size_t bytes,
            common_context_seq_rm_type seq_rm_type) {
        if (cache.on_disk() || cache.contains(prompt, seq_rm_type)) {
            return nullptr;
        }
        cache.remove_obsolete(prompt, seq_rm_type);
        cache.remove_superseded(prompt, nullptr);
        auto entry = prompt.clone();
        entry.data.resize(bytes);
        cache.states.push_back(std::move(entry));
        return &cache.states.back();
    }

    // The same for a cache on disk, as save() leaves it once `file` holds the prompt's state: the entry keeps the
    // tokens and the file, and the states it supersedes go with their files.
    static server_prompt * add_file_metadata(
            server_prompt_cache & cache,
            const server_prompt & prompt,
            const std::string & file,
            size_t bytes,
            common_context_seq_rm_type seq_rm_type) {
        if (cache.contains(prompt, seq_rm_type)) {
            return nullptr;
        }
        server_prompt entry;
        entry.tokens         = prompt.tokens.clone();
        entry.file           = file;
        entry.file_data_size = bytes;
        entry.n_conversation = prompt.n_conversation;
        for (const auto & cp : prompt.checkpoints) {
            server_prompt_checkpoint meta = {};
            meta.pos_min   = cp.pos_min;
            meta.pos_max   = cp.pos_max;
            meta.n_tokens  = cp.n_tokens;
            meta.file_size = cp.size();
            entry.checkpoints.push_back(std::move(meta));
        }
        cache.states.push_back(std::move(entry));
        cache.remove_superseded(prompt, &cache.states.back());
        return &cache.states.back();
    }

    // reads the prefix cache directory again if it changed, as load() does before it looks for a state
    static void scan_prefix_dir(server_prompt_cache & cache) {
        cache.scan_prefix_dir();
    }

    static size_t unusable_prefixes(const server_prompt_cache & cache) {
        return cache.prefix_unusable.size();
    }

    // As fill_kept leaves it once it took the memory's state: `layout` is the file as the cache saved it (the index
    // entry of `file`, or another layout to stand for a file the cache saved before it changed), `data` the state of
    // the checkpoint after n_tokens. Runs the writer on it until it is done (its last step updates the index and the
    // limits); true if the index has the file with the checkpoint.
    static bool add_kept(server_prompt_cache & cache, const std::string & file, const server_prompt * layout,
                         int64_t n_tokens, const std::vector<uint8_t> & data,
                         const std::function<void()> & before_writer = {}) {
        if (layout == nullptr) {
            for (const auto & state : cache.states) {
                layout = state.file == file ? &state : layout;
            }
        }
        if (layout == nullptr) {
            return false;
        }
        server_prompt_cache::kept_file kept;
        kept.entry.tokens           = layout->tokens.clone();
        kept.entry.checkpoints      = layout->checkpoints;
        kept.entry.file             = file;
        kept.entry.file_data_offset = layout->file_data_offset;
        kept.entry.file_data_size   = layout->file_data_size;
        kept.checkpoint.pos_min  = (llama_pos) n_tokens - 1;
        kept.checkpoint.pos_max  = (llama_pos) n_tokens - 1;
        kept.checkpoint.n_tokens = n_tokens;
        kept.size  = data.size();
        kept.data.assign(data.begin(), data.end());
        kept.taken = true;
        // the file it was saved as, as save() notes it (before_writer: what happens to the file after the save)
        {
            std::FILE * f = std::fopen(file.c_str(), "rb");
            const bool identified = f != nullptr && ssd::platform::identity(ssd::platform::stream_fd(f), kept.version);
            if (f != nullptr) {
                std::fclose(f);
            }
            if (!identified) {
                return false;
            }
        }
        if (before_writer) {
            before_writer();
        }
        {
            std::lock_guard<std::mutex> lock(cache.kept_mutex);
            cache.kept_files.push_back(std::move(kept));
        }
        if (!cache.kept_writer.joinable()) {
            cache.kept_writer = std::thread([&cache]() { cache.write_kept(); });
        }
        cache.kept_cv.notify_all();
        for (bool done = false; !done;) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            std::lock_guard<std::mutex> lock(cache.kept_mutex);
            done = cache.kept_files.empty();
        }
        std::lock_guard<std::recursive_mutex> index(cache.index_mutex);
        for (const auto & state : cache.states) {
            for (const auto & cp : state.checkpoints) {
                if (state.file == file && cp.n_tokens == n_tokens) {
                    return true;
                }
            }
        }
        return false;
    }

    // the host bytes the writer holds (the states it is to add)
    static size_t kept_bytes(server_prompt_cache & cache) {
        std::lock_guard<std::mutex> lock(cache.kept_mutex);
        size_t n = 0;
        for (const auto & kept : cache.kept_files) {
            n += kept.data.size();
        }
        return n;
    }

    static size_t pending_write_count(server_prompt_cache & cache) {
        std::lock_guard<std::mutex> lock(cache.kept_mutex);
        return cache.pending_writes.size();
    }

    static size_t pending_write_bytes(server_prompt_cache & cache) {
        std::lock_guard<std::mutex> lock(cache.kept_mutex);
        size_t n = 0;
        for (const auto & job : cache.pending_writes) {
            n += job.total_bytes;
        }
        return n;
    }

    static void set_prefill_pause_limits(server_prompt_cache & cache, size_t max_bytes, size_t max_jobs) {
        {
            std::lock_guard<std::mutex> lock(cache.kept_mutex);
            cache.prefill_pause_max_pending_bytes = max_bytes;
            cache.prefill_pause_max_pending_jobs  = max_jobs;
        }
        cache.kept_cv.notify_all();
    }
};
