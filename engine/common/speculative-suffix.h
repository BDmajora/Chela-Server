// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <vector>

// Lightweight O(1)-amortized incremental 4-gram suffix drafter.
// Indexes token history incrementally with a 64 KiB fixed hash table (head[16384]) and
// a position-indexed intrusive chain (prev[pos]), checks backwards matches up to kMaxMatch,
// rejects ambiguous 4-gram matches via a consensus filter across the probe window, and
// adapts min_match (4 -> 5 -> 6 -> cooldown -> 5, relaxing back toward 4 on recovery)
// from exact per-draft acceptance EWMA.
struct common_suffix_drafter {
    static constexpr size_t kHashSize      = 16384; // power of 2 (~64 KiB per slot)
    static constexpr size_t kHashMask      = kHashSize - 1;
    static constexpr int    kBaseNgram     = 4;
    static constexpr int    kMaxMatch      = 32;
    static constexpr int    kMaxProbes     = 16;
    static constexpr int    kMinMatchFloor = 4;
    static constexpr int    kMinMatchCeil  = 6;
    static constexpr int    kMinWindowAtt  = 3;
    static constexpr int    kCooldownSteps = 16;
    static constexpr double kEwmaAlpha     = 0.25;
    static constexpr double kTightenThresh = 0.55;
    static constexpr double kCoolThresh    = 0.50;
    static constexpr double kRelaxThresh   = 0.70;

    std::vector<int32_t> head;
    std::vector<int32_t> prev;
    std::vector<int32_t> indexed_tokens;

    int      min_match       = kMinMatchFloor;
    int      cooldown        = 0;
    uint32_t last_draft_len  = 0;
    uint64_t attempts        = 0;
    uint64_t window_attempts = 0;
    uint64_t total_drafted   = 0;
    uint64_t total_accepted  = 0;
    uint64_t rebuild_count   = 0;
    double   acc_ewma        = 0.0;

    static uint64_t splitmix64(uint64_t x) {
        x += 0x9e3779b97f4a7c15ULL;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        return x ^ (x >> 31);
    }

    static uint32_t hash_4gram(int32_t t0, int32_t t1, int32_t t2, int32_t t3) {
        uint64_t h = splitmix64(
            (uint64_t) (uint32_t) t0 | ((uint64_t) (uint32_t) t1 << 32));
        h = splitmix64(
            h ^ ((uint64_t) (uint32_t) t2 | ((uint64_t) (uint32_t) t3 << 32)));
        return (uint32_t) (h & kHashMask);
    }

    void ensure_table() {
        if (head.size() != kHashSize) {
            head.assign(kHashSize, -1);
        }
    }

    void clear_index() {
        if (head.size() == kHashSize) {
            std::fill(head.begin(), head.end(), -1);
        } else {
            head.assign(kHashSize, -1);
        }
        prev.clear();
        indexed_tokens.clear();
        last_draft_len = 0;
    }

    // Full request reset: clears token index and resets the adaptive precision guard.
    void reset() {
        clear_index();
        min_match       = kMinMatchFloor;
        cooldown        = 0;
        window_attempts = 0;
        acc_ewma        = 0.0;
    }

    void begin(const int32_t * tokens, size_t n) {
        reset();
        append_range(tokens, 0, n);
    }

    void begin(const std::vector<int32_t> & tokens) {
        begin(tokens.data(), tokens.size());
    }

    bool prefix_diverged(const int32_t * tokens, size_t n) const {
        const size_t m = indexed_tokens.size();
        if (n < m) {
            return true;
        }
        if (m == 0) {
            return false;
        }
        if (indexed_tokens[0] != tokens[0] ||
                indexed_tokens[m - 1] != tokens[m - 1] ||
                indexed_tokens[m / 2] != tokens[m / 2] ||
                indexed_tokens[m / 4] != tokens[m / 4] ||
                indexed_tokens[(3 * m) / 4] != tokens[(3 * m) / 4]) {
            return true;
        }
        const size_t tail_start = m > 8 ? m - 8 : 0;
        for (size_t i = tail_start; i < m; ++i) {
            if (indexed_tokens[i] != tokens[i]) {
                return true;
            }
        }
        return false;
    }

    void append_range(const int32_t * tokens, size_t start, size_t end) {
        if (end <= start) {
            return;
        }
        ensure_table();
        indexed_tokens.insert(indexed_tokens.end(), tokens + start, tokens + end);
        prev.resize(end, -1);
        const size_t first_pos = std::max<size_t>(start, (size_t) (kBaseNgram - 1));
        for (size_t p = first_pos; p < end; ++p) {
            if (p > (size_t) INT32_MAX) {
                break;
            }
            const uint32_t h = hash_4gram(tokens[p - 3], tokens[p - 2], tokens[p - 1], tokens[p]);
            prev[p] = head[h];
            head[h] = (int32_t) p;
        }
    }

    // Incrementally syncs the index to tokens[0..n-1]; rebuilds (preserving adaptive guard state)
    // if the prefix shrunk or diverged.
    void sync_index(const int32_t * tokens, size_t n) {
        if (prefix_diverged(tokens, n)) {
            clear_index();
            ++rebuild_count;
            append_range(tokens, 0, n);
            return;
        }
        if (n > indexed_tokens.size()) {
            append_range(tokens, indexed_tokens.size(), n);
        }
    }

    // Attempts to draft exactly target_len continuation tokens following (tokens[0..n-1], id_last).
    // Returns true and writes target_len tokens to out on hit; returns false (with out empty) on miss.
    bool draft(
            const int32_t * tokens,
            size_t n,
            int32_t id_last,
            int32_t target_len,
            std::vector<int32_t> & out) {
        out.clear();
        last_draft_len = 0;

        sync_index(tokens, n);

        if (cooldown > 0) {
            --cooldown;
            return false;
        }
        if (target_len <= 0 || n < (size_t) kBaseNgram + (size_t) target_len) {
            return false;
        }

        const int32_t q0 = tokens[n - 3];
        const int32_t q1 = tokens[n - 2];
        const int32_t q2 = tokens[n - 1];
        const int32_t q3 = id_last;
        const uint32_t h = hash_4gram(q0, q1, q2, q3);

        int32_t best_pos         = -1;
        int     best_len         = 0;
        bool    has_4gram_next   = false;
        int32_t first_4gram_next = 0;
        bool    ambiguous_4gram  = false;

        int32_t p = head[h];
        for (int probes = 0; p >= kBaseNgram - 1 && probes < kMaxProbes; p = prev[(size_t) p], ++probes) {
            const size_t up = (size_t) p;
            if (up >= n) {
                continue;
            }
            if (tokens[up] != q3 || tokens[up - 1] != q2 ||
                    tokens[up - 2] != q1 || tokens[up - 3] != q0) {
                continue;
            }
            // Track 4-gram continuation consensus across all exact occurrences in the probe window.
            if (up + 1 < n) {
                const int32_t next_tok = tokens[up + 1];
                if (!has_4gram_next) {
                    has_4gram_next   = true;
                    first_4gram_next = next_tok;
                } else if (next_tok != first_4gram_next) {
                    ambiguous_4gram = true;
                }
            }
            // Require all target_len continuation tokens strictly before current end (seq_len = n + 1).
            if (up + (size_t) target_len >= n) {
                continue;
            }
            int len = kBaseNgram;
            while (len < kMaxMatch && up >= (size_t) len && n >= (size_t) len &&
                   tokens[up - (size_t) len] == tokens[n - (size_t) len]) {
                ++len;
            }
            // Chain is walked strictly most-recent-first, so strict '>' breaks ties by recency.
            if (len > best_len) {
                best_len = len;
                best_pos = p;
                if (best_len == kMaxMatch) {
                    break;
                }
            }
        }

        const int eff_min = (best_len == kBaseNgram && ambiguous_4gram)
            ? std::max(min_match, kBaseNgram + 1)
            : min_match;
        if (best_pos < 0 || best_len < eff_min) {
            return false;
        }

        out.resize((size_t) target_len);
        const size_t start = (size_t) best_pos + 1;
        for (int32_t j = 0; j < target_len; ++j) {
            out[(size_t) j] = tokens[start + (size_t) j];
        }
        last_draft_len = (uint32_t) target_len;
        return true;
    }

    bool draft(
            const std::vector<int32_t> & tokens,
            int32_t id_last,
            int32_t target_len,
            std::vector<int32_t> & out) {
        return draft(tokens.data(), tokens.size(), id_last, target_len, out);
    }

    void on_accept(uint16_t n_accepted) {
        if (last_draft_len == 0) {
            return;
        }
        const uint32_t drafted  = last_draft_len;
        const uint32_t accepted = std::min<uint32_t>(n_accepted, drafted);
        last_draft_len = 0;

        const double rate = double(accepted) / double(drafted);
        ++attempts;
        ++window_attempts;
        total_drafted  += drafted;
        total_accepted += accepted;

        if (window_attempts == 1) {
            acc_ewma = rate;
        } else {
            const double alpha = std::max(kEwmaAlpha, 1.0 / double(window_attempts));
            acc_ewma += alpha * (rate - acc_ewma);
        }

        if (window_attempts >= (uint64_t) kMinWindowAtt) {
            if (min_match < kMinMatchCeil && acc_ewma < kTightenThresh) {
                ++min_match;
                window_attempts = 0;
            } else if (min_match == kMinMatchCeil && acc_ewma < kCoolThresh) {
                cooldown        = kCooldownSteps;
                min_match       = kMinMatchCeil - 1;
                window_attempts = 0;
            } else if (min_match > kMinMatchFloor && acc_ewma >= kRelaxThresh) {
                --min_match;
                window_attempts = 0;
            }
        }
    }
};
