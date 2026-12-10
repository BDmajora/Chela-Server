// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prompt-cache.h"
#include "../server-common.h"

#include <deque>
#include <mutex>

struct server_http_req;

// Only hashes of conversations that trimmed optional user context are retained in memory,
// scoped to one model load.
struct server_adaptive_sessions {
    bool contains(const std::string & key) const;
    void remember(const std::string & key);
    void clear();

private:
    mutable std::mutex mutex;
    std::deque<std::string> selected;
};

// A rendered suffix ready to attach onto a published prefix checkpoint.
struct server_prefix_tail {
    llama_tokens suffix;
    size_t       framing        = 0; // leading template delimiter tokens eligible for boundary overlap dedup
    int64_t      opening        = 0; // suffix tokens through the opening user messages
    int64_t      context_end    = 0; // optional suffix checkpoint at the end of the reusable context prefix
    int64_t      context_branch = 0; // optional branch point inside context_end (after user system context, before env)

    bool empty() const { return suffix.empty(); }
};

// Caller-selected published prefix plan built from the converter's already-classified prompt spans.
// Always pins the base prefix to the published cache when available; when optional user-owned context
// (custom skills, MCP tools, project reminders) pushes estimated first-turn prefill to or past
// max_prefill_seconds, trims down to `trimmed` while preserving runtime environment and full dialogue.
struct server_adaptive_prefill {
    static constexpr double max_prefill_seconds = 40.0;

    enum class splice_mode {
        none,
        system_context, // two leading system messages; user extras sit at end of messages[1]
        user_context,   // single system section; published cache ends inside first user message
        system_only,    // splice after last leading system message
    };

    std::string digest;
    splice_mode mode = splice_mode::none;

    server_prefix_tail full;            // published prefix + user extras + runtime env + dialogue
    server_prefix_tail trimmed;         // published prefix + runtime env + dialogue (user extras dropped)
    server_prefix_tail system_fallback; // user_context requests paired with a system-only published cache

    llama_tokens anchor;       // trailing tokens right before user extras (for checkpoint matching)
    llama_tokens system_close; // template delimiter closing the last leading system message
    llama_tokens user_open;    // template delimiter opening the first user message

    std::string conversation;
    bool        has_reply          = false; // true on turn 2+ (assistant or tool already present)
    bool        continuing         = false; // true when this conversation already trimmed user extras
    bool        pinned             = false; // true once `full` replaced the raw prompt on this task
    int64_t     prefill_elapsed_us = 0;     // accumulated prompt eval wall time across completed batches

    bool active() const { return !digest.empty() && mode != splice_mode::none && !full.empty(); }
    bool has_trimmed() const { return !trimmed.empty() && trimmed.suffix.size() < full.suffix.size(); }

    bool worth_trimming(double estimated_seconds, int remaining_tokens) const;

    // Build `tokens`, `points` and `conversation_prefix` by attaching `use_trimmed ? trimmed : full`
    // onto a validated restorable checkpoint of `published`. Returns false if no valid cut fits.
    bool build_prompt(const server_prompt_cache::published_entry & published,
                      bool use_trimmed,
                      size_t context_limit,
                      server_tokens & out_tokens,
                      server_prompt_points & out_points,
                      int64_t & out_conversation_prefix,
                      bool * out_used_trimmed = nullptr) const;

    static bool append_tail(server_tokens & prefix,
                            const server_prefix_tail & tail,
                            size_t context_limit,
                            int64_t & out_conversation_prefix,
                            int64_t & out_context_prefix,
                            int64_t * out_context_branch = nullptr);
};

// Returns the validated 64-char lowercase hex digest from X-WiCi-Prefill-Prefix, or empty.
std::string server_pinned_prefix_header(const server_http_req & req);

// Builds a prefix plan directly from `data` produced by oaicompat_chat_params_parse().
server_adaptive_prefill server_client_prefix(const server_http_req & req,
                                             const nlohmann::ordered_json & data,
                                             const llama_vocab * vocab,
                                             const server_adaptive_sessions & sessions);

// Extracts the 0-based layer index from standard end-of-layer graph tensor names
// ("l_out-<il>", "l_last-<il>"), or returns -1 if `name` is not a layer output in [0, n_layer).
int server_prefill_layer_index(const char * name, int n_layer);

// Estimates full first-turn prefill wall time from sparse synchronized layer checkpoints on the
// real n_ubatch graph, aborting early (GGML_STATUS_ABORTED) only when projected total time reaches
// `max_seconds` and restarting with the trimmed tail requires fewer tokens than finishing `full`.
struct server_prefill_monitor {
    static constexpr double min_sample_seconds   = 0.5;
    static constexpr double warmup_abort_seconds = 5.0;

    int    n_layer            = 0;
    int    n_ubatch           = 0;
    int    total_uncached     = 0;
    int    batch_start_done   = 0;
    int    batch_tokens       = 0;
    int    trimmed_tokens     = 0;
    double max_seconds        = server_adaptive_prefill::max_prefill_seconds;
    double prior_elapsed_s    = 0.0;
    double min_sample_s       = min_sample_seconds;

    int64_t call_start_us      = 0;
    int64_t anchor_us          = 0;
    double  anchor_work_tokens = 0.0;
    int     ubatch_done_tokens = 0;
    int     ubatch_tokens      = 0;
    int     max_layer_seen     = -1;
    int     stride             = 1;
    int     anchor_layer       = -1;
    int     next_target_layer  = 0;
    int     pending_layer      = -1;
    bool    has_anchor         = false;
    bool    ubatch_overflow    = false;
    bool    disarmed           = true;
    bool    triggered          = false;
    double  estimated_seconds  = 0.0;
    double  measured_tps       = 0.0;

    using ubatch_tokens_fn = int (*)(void *);

    ubatch_tokens_fn                 ubatch_fn        = nullptr;
    void *                           ubatch_user_data = nullptr;
    ggml_backend_sched_eval_callback prev_cb          = nullptr;
    void *                           prev_user_data   = nullptr;
    const struct ggml_tensor *       prev_target      = nullptr;
    const struct ggml_tensor *       self_target      = nullptr;

    void begin(int n_layer, int n_ubatch, int total_uncached, int batch_start_done,
               int batch_tokens, int trimmed_tokens, double prior_elapsed_s,
               int64_t now_us, double max_seconds = server_adaptive_prefill::max_prefill_seconds,
               double min_sample_s = min_sample_seconds);

    bool armed() const { return !disarmed; }

    // Called during graph split node scan (`ask == true`). `actual_ubatch_tokens`, when > 0,
    // supplies the true token count of the currently executing physical ubatch (e.g. after
    // prefill_refit dynamically shrinks n_ubatch inside llama_decode).
    bool want_layer(int il, int actual_ubatch_tokens = 0);

    // Called after layer `il` has completed and synchronized (`ask == false`).
    // Returns true to continue computing, false to abort (`triggered == true`).
    bool on_layer_done(int il, int64_t now_us);

    // ggml_backend_sched_eval_callback entrypoint (chains to `prev_cb` if non-null).
    static bool eval_callback(struct ggml_tensor * t, bool ask, void * user_data);

    // Fallback check between completed prompt batches (e.g. concurrent multi-slot batches).
    static bool check_between_batches(int total_uncached, int done_tokens, int trimmed_tokens,
                                      double elapsed_s, double max_seconds,
                                      double & out_estimated_seconds, double & out_tps);
};
