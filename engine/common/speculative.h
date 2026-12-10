#pragma once

#include "llama.h"
#include "common.h"

struct common_speculative;
struct common_speculative_adapt;

// comma separated list of all types
std::string common_speculative_type_name_str();

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

common_speculative * common_speculative_init(
        common_params_speculative & params,
        llama_context             * ctx_tgt);

// Resolve the paired speculative mode (DFlash / DFlash2 / DSpark) of a loaded draft model,
// or COMMON_SPECULATIVE_TYPE_NONE for non-paired draft models.
enum common_speculative_type common_speculative_paired_type(const llama_model * model_dft);

// True if TYPE is a paired target-conditioned draft mode (DFlash / DFlash2 / DSpark).
bool common_speculative_is_paired(enum common_speculative_type type);

// True if SPEC has an active paired draft implementation (DFlash / DFlash2 / DSpark).
bool common_speculative_has_paired(const common_speculative * spec);

// True if SPEC has any adaptive draft implementation (MTP or paired DFlash / DFlash2 / DSpark).
bool common_speculative_has_adaptive(const common_speculative * spec);

// True if SPEC's most recent draft was produced by an adaptive implementation.
bool common_speculative_curr_is_adaptive(const common_speculative * spec);

// True if SPEC's most recent draft or target-batch ingest incurred a compute graph rebuild.
bool common_speculative_last_graph_rebuilt(const common_speculative * spec);

// Context parameters for a paired draft model (DFlash / DFlash2 / DSpark) tied to target.
llama_context_params common_speculative_paired_context(
        llama_context_params cparams,
        llama_context      * target);

void common_speculative_free(common_speculative * spec);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, const llama_tokens & prompt);

// Feed a successfully decoded target batch into target-conditioned drafters.
bool common_speculative_process(
        common_speculative * spec,
        const llama_batch & batch,
        llama_seq_id target_seq_id);

// Synchronize any asynchronous backend work queued on draft contexts.
void common_speculative_synchronize(common_speculative * spec);

// Total target tokens ingested into paired draft contexts (for probe/test verification).
size_t common_speculative_paired_ingested_tokens(const common_speculative * spec);

// sample up to n_draft tokens and add them to the batch using the draft model.
// When adapt is non-null, adaptive implementations (MTP and paired DFlash/DFlash2/DSpark)
// consult adapt->choose() within [n_min, min(impl_n_max, n_draft_cap)], record empty drafts
// via adapt->on_empty(), write the chosen length to *adapt_len, and mark adapt interrupted
// when an earlier non-adaptive implementation (e.g. n-gram) handles the step.
// pos0 is the target's position of id_last, the position after the prompt's last. A prompt with media has positions
// its text tokens do not count (an image's n_pos), so the caller gives it (the server: its prompt's pos_next());
// -1 takes the prompt's size, which is right for a prompt of text alone. A draft head run in the target's context
// (MTP) steps from it.
llama_tokens common_speculative_draft(
                     common_speculative * spec,
        const common_params_speculative & params,
                     const llama_tokens & prompt,
                            llama_token   id_last,
               common_speculative_adapt * adapt       = nullptr,
                                int32_t   n_draft_cap = -1,
                                  int *   adapt_len   = nullptr,
                              llama_pos   pos0        = -1);

// informs the speculative decoder that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, uint16_t n_accepted);

int32_t common_speculative_n_max(const common_speculative * spec, const common_params_speculative & params);
int32_t common_speculative_n_min(const common_speculative * spec, const common_params_speculative & params);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

// A step of the model's MTP draft head (draft-mtp) in the target's context: TOKEN at position POS of SEQ_ID, read with H,
// the hidden state of the position before it. On success H holds the hidden state the step left when NEED_H_NEXT is true
// (which the next step reads), BEST is the head's most likely next token, and P is its softmax probability when NEED_PROB
// is true (1.0 otherwise); false when the step failed.
bool common_speculative_mtp_step(llama_context * ctx, llama_batch & batch, std::vector<float> & h, llama_token token,
        llama_pos pos, llama_seq_id seq_id, llama_token & best, double & p,
        bool need_prob = false, bool need_h_next = true);

// The draft length that pays on this machine, for a draft head whose steps cost time (MTP). Each length 0 .. n_max
// keeps the tokens a step at that length gave and the time it took, draft steps included, as measured, and the
// length that gives the most tokens a second runs. A length runs in steps of its own: when at least 3 lengths are
// eligible, warm-up probes {n_max, n_max - 1} first and skips lower lengths unless acceptance is poor or extra rows
// are cost-dominated (saving verify graph captures on healthy runs); unprobed lower lengths remain eligible for
// periodic re-probe. Every probe_every steps an eligible non-best length runs for a burst again (prioritizing
// stalest, then adjacent, then highest-rate lengths, with exponential backoff on dominated lengths and automatic
// reset on regime shifts), so each stays measured and the choice follows the machine and the text. The step after a
// change of length skips timing (what a change costs once is no measure of a length that keeps running) while still
// counting tokens produced (acceptance is independent of switch latency). One-time graph rebuilds or device graph
// captures mid-burst (e.g. KV/kpool padding growth, unseen verify row count, or CUDA graph capture/instantiate) are
// likewise skipped up to max_rebuild_skips consecutive times (extending the active burst so it still collects clean
// timing samples). A periodic re-probe caps prior sample weight to reprobe_prior_cap rather than zeroing history so
// recent bursts adapt smoothly without discarding steady-state measurements on 3 unlucky tokens.
// The lengths it chooses from are n_min .. n_max: a minimum equal to the maximum fixes the length, so the drafts do
// not depend on how long the steps took.
struct common_speculative_adapt {
    static constexpr int    burst             = 3;
    static constexpr int    probe_every       = 64;
    static constexpr int    max_rebuild_skips = 2;    // cap consecutive graph-rebuild skips so non-reusing configs still measure
    static constexpr int    reprobe_prior_cap = 4;    // cap retained prior weight on periodic re-probe instead of zeroing history
    static constexpr double rate              = 0.1;  // timing EWMA floor once a length has 1 / rate samples
    static constexpr double token_rate        = 0.03; // acceptance EWMA floor (smoother under temp > 0 stochastic variance)
    static constexpr double dominate_ratio    = 0.88; // re-probed length below this fraction of best rate backs off
    static constexpr int    max_backoff       = 2;    // max backoff exponent (skip up to (1 << max_backoff) - 1 probe slots)

    std::vector<double> t_len;         // ms a step at length n took, index n; 0 while unmeasured
    std::vector<double> n_len;         // tokens it gave
    std::vector<int>    c_len;         // timing sample weight (capped on re-probe)
    std::vector<int>    cn_len;        // token/acceptance sample weight (capped on re-probe)
    std::vector<int>    probe_backoff; // exponential backoff exponent per length [0..max_backoff]
    std::vector<int>    probe_wait;    // probe slots to skip before re-probing this length again
    std::vector<int>    probe_gen;     // logical clock of last probe of this length
    int    held             = -1;      // the length running, and its steps left before the next choice
    int    hold             = 0;
    int    n_warm           = 0;       // lengths run so far for their first burst
    int    n_probe          = 0;
    int    n_best           = 0;       // steps at the best length since the last probe
    int    last             = -1;      // the length of the step before: a step at another length skips timing
    int    pending          = -1;      // a length whose head proposed nothing: the step decodes without drafts after its draft
    double pending_ms       = 0.0;
    bool   pending_rebuilt  = false;
    int    rebuild_skips    = 0;       // consecutive graph-rebuild skips at the current length
    bool   in_burst         = false;   // currently executing a warm-up or re-probe burst
    int    burst_len        = -1;      // length measured in the active burst
    bool   burst_is_reprobe = false;   // true iff the active burst is a re-probe (not warm-up)
    int    burst_samples    = 0;       // clean timing samples collected inside the active burst
    int    probe_clock      = 0;       // logical counter stamped into probe_gen
    int    best_prev        = -1;      // previous best length seen in steady state
    double best_ref_rate    = 0.0;     // reference rate of best_prev for regime-change detection
    bool   warm_high_first  = true;    // when true and n_lens >= 3, warm {n_max, n_max - 1} first with early exit

    // the draft length for a step that drafts from n_min to n_max tokens
    int choose(int n_min, int n_max);

    // true while warming up, inside a burst, or due to launch a scheduled re-probe on the next choose()
    bool is_probing(int n_min, int n_max) const;

    // a step decoded without drafts in ms: length 0's, or the length whose head proposed nothing (on_empty)
    void on_plain(double ms, bool graph_rebuilt = false);
    // the head drafted at length n_len and proposed nothing, its steps taking draft_ms
    void on_empty(int n_len, double draft_ms, bool graph_rebuilt = false);
    // a step at length n_len verified drafts: n_accepted of them accepted, ms with the draft steps
    void on_block(int n_len, int n_accepted, double ms, bool graph_rebuilt = false);
    // forget the step before (a prompt came between): the next step is not measured
    void interrupt() { last = -1; pending = -1; pending_ms = 0.0; pending_rebuilt = false; rebuild_skips = 0; }

    // the tokens a second length n gave, 0 while unmeasured
    double rate_of(int n) const;
    int    best(int n_min, int n_max) const;
};

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;
