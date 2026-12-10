// SPDX-License-Identifier: Apache-2.0
// Pure-C++17 host unit tests for common_suffix_drafter (speculative-suffix.h):
//   - 4-gram consensus filter (accepts unique 4-gram, rejects ambiguous 4-gram, accepts 5-gram over ambiguous 4-gram)
//   - longest-match preference and most-recent tie-breaking
//   - exact off-by-one continuation boundaries and periodic repetition
//   - incremental indexing, prompt reset (begin), and prefix divergence rebuild
//   - adaptive EWMA tightening (4 -> 5 -> 6 -> cooldown -> 5) and recovery (5 -> 4)

#include "speculative-suffix.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {

void require(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "test-speculative-suffix FAILED: %s\n", msg);
        std::abort();
    }
}

void test_consensus_filter_and_five_gram() {
    common_suffix_drafter d;
    std::vector<int32_t> out;

    // Unique 4-gram (10, 11, 12, 13) followed by (100, 101, 102).
    const std::vector<int32_t> unique_prompt = {
        1, 2, 10, 11, 12, 13, 100, 101, 102, 50, 51, 52, 10, 11, 12
    };
    d.begin(unique_prompt);
    require(d.draft(unique_prompt, /*id_last=*/13, /*target_len=*/3, out),
            "unique 4-gram should draft");
    require(out == std::vector<int32_t>({ 100, 101, 102 }),
            "unique 4-gram emits exact continuation");

    // Repeated 4-gram (10, 11, 12, 13) with identical next token 100 is NOT ambiguous.
    const std::vector<int32_t> consistent_prompt = {
        1, 10, 11, 12, 13, 100, 101, 102, 40,
        2, 10, 11, 12, 13, 100, 201, 202, 50,
        3, 10, 11, 12
    };
    d.begin(consistent_prompt);
    require(d.draft(consistent_prompt, 13, 3, out),
            "consistent 4-gram next token passes consensus filter");
    require(out == std::vector<int32_t>({ 100, 201, 202 }),
            "equal-length 4-gram tie breaks by most recent occurrence");

    // Ambiguous 4-gram (10, 11, 12, 13) followed by 100 earlier and 200 later -> reject L == 4.
    const std::vector<int32_t> ambiguous_prompt = {
        1, 10, 11, 12, 13, 100, 101, 102, 40,
        2, 10, 11, 12, 13, 200, 201, 202, 50,
        3, 10, 11, 12
    };
    d.begin(ambiguous_prompt);
    require(!d.draft(ambiguous_prompt, 13, 3, out) && out.empty(),
            "ambiguous 4-gram with L == 4 must be rejected");

    // Same ambiguous 4-gram, but query ends with (1, 10, 11, 12, 13) -> exact 5-gram match accepted!
    const std::vector<int32_t> five_gram_prompt = {
        1, 10, 11, 12, 13, 100, 101, 102, 40,
        2, 10, 11, 12, 13, 200, 201, 202, 50,
        1, 10, 11, 12
    };
    d.begin(five_gram_prompt);
    require(d.draft(five_gram_prompt, 13, 3, out),
            "5-gram match overrides ambiguous 4-gram filter");
    require(out == std::vector<int32_t>({ 100, 101, 102 }),
            "5-gram selects the matching longer prefix over the more recent 4-gram");

    // Conflicting 4-gram even too close to end to supply full target_len still flags ambiguity.
    const std::vector<int32_t> near_end_conflict = {
        1, 10, 11, 12, 13, 100, 101, 102, 40,
        2, 10, 11, 12, 13, 999,
        3, 10, 11, 12
    };
    d.begin(near_end_conflict);
    require(!d.draft(near_end_conflict, 13, 3, out),
            "ambiguous 4-gram near prompt tail still rejects L == 4");
}

void test_longest_match_and_recency_tiebreak() {
    common_suffix_drafter d;
    std::vector<int32_t> out;

    // Three matches for (..., 10, 11, 12, 13):
    //   pos A: 6-gram (7, 8, 10, 11, 12, 13) -> (301, 302, 303)
    //   pos B: 6-gram (7, 8, 10, 11, 12, 13) -> (401, 402, 403) (more recent tie!)
    //   pos C: 5-gram (9, 8, 10, 11, 12, 13) -> (501, 502, 503) (most recent, shorter)
    const std::vector<int32_t> prompt = {
        7, 8, 10, 11, 12, 13, 301, 302, 303, 90,
        7, 8, 10, 11, 12, 13, 401, 402, 403, 91,
        9, 8, 10, 11, 12, 13, 501, 502, 503, 92,
        7, 8, 10, 11, 12
    };
    d.begin(prompt);
    require(d.draft(prompt, 13, 3, out), "expected 6-gram match");
    require(out == std::vector<int32_t>({ 401, 402, 403 }),
            "longest match beats shorter recent match, and tie breaks to most recent");
}

void test_continuation_boundaries_and_repetition() {
    common_suffix_drafter d;
    std::vector<int32_t> out;

    // Minimum valid length for target_len = 3: n = 7, match_pos = 3, continuation = [4, 5, 6].
    // Sequence S = [1, 2, 3, 4, 1, 2, 3] + id_last=4 (periodic period-4 cycle).
    const std::vector<int32_t> min_valid = { 1, 2, 3, 4, 1, 2, 3 };
    d.begin(min_valid);
    require(d.draft(min_valid, 4, 3, out), "exact boundary match_pos + target_len == n - 1 succeeds");
    require(out == std::vector<int32_t>({ 1, 2, 3 }), "periodic continuation matches");

    // Requesting target_len = 4 with match_pos = 3, n = 7 -> 3 + 4 == 7 >= n -> rejected (no partial draft).
    require(!d.draft(min_valid, 4, 4, out) && out.empty(),
            "insufficient continuation tokens strictly before id_last must reject without partial draft");

    // Exact width target_len = 2 and target_len = 0.
    require(d.draft(min_valid, 4, 2, out) && out == std::vector<int32_t>({ 1, 2 }),
            "exact target_len = 2 draft");
    require(!d.draft(min_valid, 4, 0, out) && out.empty(),
            "target_len = 0 returns empty");
}

void test_incremental_indexing_reset_and_divergence() {
    common_suffix_drafter d;
    std::vector<int32_t> out;

    std::vector<int32_t> seq = { 10, 20, 30, 40, 50, 60, 70, 80 };
    d.begin(seq);
    require(d.indexed_tokens.size() == seq.size(), "begin indexes initial prompt");
    require(d.rebuild_count == 0, "begin starts with zero divergence rebuilds");

    // Append tokens incrementally across decode steps without rebuilding.
    seq.push_back(10);
    seq.push_back(20);
    seq.push_back(30);
    require(d.draft(seq, 40, 3, out), "incremental append finds prior 4-gram");
    require(out == std::vector<int32_t>({ 50, 60, 70 }), "incremental draft matches");
    require(d.rebuild_count == 0, "append-only growth must not trigger full rebuild");

    // Prefix shrinks (slot reset or rollback without begin) -> rebuilds automatically.
    std::vector<int32_t> shorter = { 5, 6, 7, 8, 9, 10, 11, 5, 6, 7 };
    require(d.draft(shorter, 8, 2, out), "shrunk sequence triggers rebuild and finds new match");
    require(out == std::vector<int32_t>({ 9, 10 }), "rebuilt index returns new continuation");
    require(d.rebuild_count == 1, "shrunk sequence incremented rebuild_count");

    // Same-or-longer sequence with replaced prefix (context shift without begin) -> rebuilds.
    std::vector<int32_t> shifted = { 99, 98, 97, 96, 71, 72, 73, 44, 99, 98, 97 };
    require(d.draft(shifted, 96, 3, out), "diverged prefix triggers rebuild and matches new pattern");
    require(out == std::vector<int32_t>({ 71, 72, 73 }), "shifted prompt emits exact tokens");
    require(d.rebuild_count == 2, "diverged prefix incremented rebuild_count");

    // Old pattern from before divergence must NOT match.
    shifted.push_back(5);
    shifted.push_back(6);
    shifted.push_back(7);
    require(!d.draft(shifted, 8, 2, out), "stale 4-gram cleared after rebuild");

    // Tail edit inside last 8 tokens of previously indexed prefix -> rebuilds.
    std::vector<int32_t> edited = shifted;
    edited[edited.size() - 2] = 777;
    (void) d.draft(edited, 8, 2, out);
    require(d.rebuild_count == 3, "tail prefix edit triggers rebuild");
}

void test_adaptive_ewma_guard_and_cooldown() {
    common_suffix_drafter d;
    std::vector<int32_t> out;

    // Prompt containing a unique 6-gram (1, 2, 3, 4, 5, 6) -> (201, 202, 203).
    const std::vector<int32_t> p6 = {
        1, 2, 3, 4, 5, 6, 201, 202, 203, 99,
        1, 2, 3, 4, 5
    };
    // Prompt containing ONLY a 4-gram (3, 4, 5, 6) -> (201, 202, 203).
    const std::vector<int32_t> p4 = {
        1, 2, 3, 4, 5, 6, 201, 202, 203, 99,
        77, 88, 3, 4, 5
    };
    // Prompt containing ONLY a 5-gram (2, 3, 4, 5, 6) -> (201, 202, 203).
    const std::vector<int32_t> p5 = {
        1, 2, 3, 4, 5, 6, 201, 202, 203, 99,
        77, 2, 3, 4, 5
    };

    d.begin(p6);
    require(d.min_match == 4 && d.cooldown == 0, "starts at min_match=4, cooldown=0");

    // 3 low-acceptance attempts (1/3 = 0.333 < 0.55) tighten 4 -> 5.
    for (int i = 0; i < 3; ++i) {
        require(d.draft(p6, 6, 3, out), "draft at min_match=4");
        d.on_accept(1);
    }
    require(d.min_match == 5 && d.cooldown == 0, "3 poor attempts tighten min_match 4 -> 5");
    require(!d.draft(p4, 6, 3, out), "4-gram rejected once min_match == 5");
    require(d.draft(p5, 6, 3, out), "5-gram accepted at min_match == 5");
    d.last_draft_len = 0; // discard probe draft without scoring

    // 3 low-acceptance attempts (0/3 = 0.0 < 0.55) tighten 5 -> 6.
    for (int i = 0; i < 3; ++i) {
        require(d.draft(p6, 6, 3, out), "draft at min_match=5");
        d.on_accept(0);
    }
    require(d.min_match == 6 && d.cooldown == 0, "3 zero-accept attempts tighten min_match 5 -> 6");
    require(!d.draft(p5, 6, 3, out), "5-gram rejected once min_match == 6");

    // 3 low-acceptance attempts (1/3 = 0.333 < 0.50) at min_match=6 enter cooldown=16 and reset min_match=5.
    for (int i = 0; i < 3; ++i) {
        require(d.draft(p6, 6, 3, out), "draft at min_match=6");
        d.on_accept(1);
    }
    require(d.cooldown == common_suffix_drafter::kCooldownSteps && d.min_match == 5,
            "poor acceptance at min_match=6 enters 16-step cooldown with min_match=5");

    // All 16 cooldown steps must skip drafting, and step 17 retries at min_match=5.
    for (int i = 0; i < common_suffix_drafter::kCooldownSteps; ++i) {
        require(!d.draft(p6, 6, 3, out), "draft suppressed during cooldown");
    }
    require(d.cooldown == 0, "cooldown expired after 16 steps");
    require(d.draft(p5, 6, 3, out), "resumes after cooldown at min_match=5");
    d.on_accept(3); // 1.0

    // 2 more strong attempts (>= 0.70) relax min_match 5 -> 4.
    for (int i = 0; i < 2; ++i) {
        require(d.draft(p5, 6, 3, out), "strong draft at min_match=5");
        d.on_accept(3);
    }
    require(d.min_match == 4, "high acceptance (>= 0.70) relaxes min_match 5 -> 4");
    require(d.draft(p4, 6, 3, out), "4-gram accepted again after relaxation");

    // begin() resets adaptive precision guard for a new request.
    d.min_match = 6;
    d.cooldown  = 10;
    d.begin(p4);
    require(d.min_match == 4 && d.cooldown == 0 && d.window_attempts == 0,
            "begin() resets adaptive guard for new request");

    // Calling on_accept without a pending draft is a safe no-op.
    const uint64_t prev_att = d.attempts;
    d.on_accept(0);
    d.on_accept(3);
    require(d.attempts == prev_att, "spurious on_accept ignored when last_draft_len == 0");
}

} // namespace

int main() {
    test_consensus_filter_and_five_gram();
    test_longest_match_and_recency_tiebreak();
    test_continuation_boundaries_and_repetition();
    test_incremental_indexing_reset_and_divergence();
    test_adaptive_ewma_guard_and_cooldown();
    std::fprintf(stderr, "test-speculative-suffix: ALL PASSED\n");
    return 0;
}
