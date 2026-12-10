// SPDX-License-Identifier: MIT
#pragma once

#include "../server-common.h"
#include "../server-ssd-reservation.h"
#include "common.h"
#include "llama.h"
#include "platform/file.h"

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

// Host memory for the bytes of a state or a checkpoint: tens or hundreds of MiB, read back from the device or copied
// whole. A plain vector zeroes them first, which faults in every 4 KiB page: 38 ms of the 43 ms that reading back a
// 62.8 MiB checkpoint took on an RTX 5090, where the copy itself takes 5 ms. These are not zeroed (whatever fills them
// writes them all). A block of at least 2 MiB freed is kept for the next of its size: a request drops the checkpoints
// of the slot's last prompt and takes new ones of the same size, which then go into pages that are there already
// instead of fresh ones the kernel faults in and zeroes. The server releases what is left once no slot is processing.
// On Linux such a block is a mapping of its own with transparent huge pages advised, for the first one of a size.
void * server_state_bytes_allocate(size_t bytes);
void   server_state_bytes_free(void * p, size_t bytes) noexcept;
// releases the blocks kept for reuse; returns their bytes
size_t server_state_bytes_release() noexcept;
// A thread whose freed blocks go back to the system instead of waiting for reuse (the writer of
// server_prompt_cache::fill_kept, which frees its states while the server sleeps).
void   server_state_bytes_no_reuse_on_this_thread() noexcept;
// Host memory for bytes of a state: the blocks kept for reuse are memory the server can give back, so a reservation
// the budget refuses is tried again once they are released.
server_ssd_reservation server_state_reserve(llama_context * ctx, size_t bytes);

template <typename T>
struct server_state_allocator {
    using value_type = T;

    server_state_allocator() noexcept = default;
    template <typename U>
    server_state_allocator(const server_state_allocator<U> &) noexcept {}

    T * allocate(size_t n) {
        return static_cast<T *>(server_state_bytes_allocate(n * sizeof(T)));
    }
    void deallocate(T * p, size_t n) noexcept {
        server_state_bytes_free(p, n * sizeof(T));
    }
    // default initialization: a resize leaves the bytes as they are
    template <typename U>
    void construct(U * p) noexcept(std::is_nothrow_default_constructible<U>::value) {
        ::new (static_cast<void *>(p)) U;
    }
    template <typename U, typename... Args>
    void construct(U * p, Args &&... args) {
        ::new (static_cast<void *>(p)) U(std::forward<Args>(args)...);
    }
};

template <typename T, typename U>
bool operator==(const server_state_allocator<T> &, const server_state_allocator<U> &) noexcept { return true; }
template <typename T, typename U>
bool operator!=(const server_state_allocator<T> &, const server_state_allocator<U> &) noexcept { return false; }

using server_state_bytes = std::vector<uint8_t, server_state_allocator<uint8_t>>;

// Copy-on-write shared buffer for serialized state/checkpoint bytes.
// Copying shares the immutable server_state_bytes in O(1) without duplicating tens of MiB;
// mutating calls detach when shared so background disk writers can safely read concurrently.
struct server_state_buffer {
    std::shared_ptr<server_state_bytes> ptr;

    server_state_buffer() = default;
    server_state_buffer(server_state_bytes && bytes) {
        if (!bytes.empty()) {
            ptr = std::make_shared<server_state_bytes>(std::move(bytes));
        }
    }
    server_state_buffer(const server_state_bytes & bytes) {
        if (!bytes.empty()) {
            ptr = std::make_shared<server_state_bytes>(bytes);
        }
    }
    explicit server_state_buffer(std::shared_ptr<server_state_bytes> p) : ptr(std::move(p)) {
        if (ptr && ptr->empty()) {
            ptr.reset();
        }
    }
    explicit server_state_buffer(size_t n) {
        if (n > 0) {
            ptr = std::make_shared<server_state_bytes>(n);
        }
    }
    server_state_buffer(std::initializer_list<uint8_t> init) {
        if (init.size() > 0) {
            ptr = std::make_shared<server_state_bytes>(init);
        }
    }

    bool empty() const noexcept {
        return !ptr || ptr->empty();
    }

    size_t size() const noexcept {
        return ptr ? ptr->size() : 0;
    }

    const uint8_t * cdata() const noexcept {
        return ptr ? ptr->data() : nullptr;
    }

    const uint8_t * data() const noexcept {
        return cdata();
    }

    uint8_t * data() {
        if (!ptr) {
            return nullptr;
        }
        detach();
        return ptr->data();
    }

    void resize(size_t n) {
        if (n == 0) {
            ptr.reset();
            return;
        }
        if (!ptr) {
            ptr = std::make_shared<server_state_bytes>(n);
            return;
        }
        detach();
        ptr->resize(n);
    }

    void clear() noexcept {
        ptr.reset();
    }

    template <typename It>
    void assign(It first, It last) {
        if (first == last) {
            ptr.reset();
            return;
        }
        ptr = std::make_shared<server_state_bytes>(first, last);
    }

    void swap(server_state_buffer & other) noexcept {
        ptr.swap(other.ptr);
    }

    std::shared_ptr<const server_state_bytes> share() const noexcept {
        return ptr;
    }

    bool shares_storage_with(const server_state_buffer & other) const noexcept {
        return ptr && ptr == other.ptr;
    }

    const uint8_t * begin() const noexcept { return cdata(); }
    const uint8_t * end()   const noexcept { return cdata() ? cdata() + size() : nullptr; }

    bool operator==(const server_state_bytes & rhs) const noexcept {
        return size() == rhs.size() && (size() == 0 || std::memcmp(cdata(), rhs.data(), size()) == 0);
    }
    bool operator!=(const server_state_bytes & rhs) const noexcept {
        return !(*this == rhs);
    }
    bool operator==(const server_state_buffer & rhs) const noexcept {
        if (ptr == rhs.ptr) {
            return true;
        }
        return size() == rhs.size() && (size() == 0 || std::memcmp(cdata(), rhs.cdata(), size()) == 0);
    }
    bool operator!=(const server_state_buffer & rhs) const noexcept {
        return !(*this == rhs);
    }

private:
    void detach() {
        if (ptr && ptr.use_count() > 1) {
            ptr = std::make_shared<server_state_bytes>(*ptr);
        }
    }
};

// A request the server is reading, rendering or answering: the prompt cache adds a kept checkpoint to a file
// (server_prompt_cache::fill_kept) only while there is none and no slot is processing. Each response of the HTTP
// routes holds one.
struct server_request_in_flight {
    server_request_in_flight() noexcept;
    ~server_request_in_flight();
    server_request_in_flight(const server_request_in_flight &)             = delete;
    server_request_in_flight & operator=(const server_request_in_flight &) = delete;
};

struct server_prompt_checkpoint {
    llama_pos pos_min;
    llama_pos pos_max;

    int64_t n_tokens;

    server_state_buffer data;

    // a checkpoint of a prompt the cache keeps on disk has its data in the prompt's file instead
    size_t file_offset = 0;
    size_t file_size   = 0;

    // A slot's checkpoint at a state the memory kept inside a batch (llama_state_seq_keep_at). It has no data while
    // the memory holds it (in_memory()), and gets them when the slot restores it, from the memory while the memory
    // still has it (llama_state_seq_can_save_at). A save leaves it out, so that it writes what it writes without the
    // memory's kept state; the file of a prefix the slot keeps gets it afterwards, while the server is idle
    // (server_prompt_cache::fill_kept).
    bool kept = false;

    // True for an in-batch end checkpoint (n_prompt - 4) captured via llama_state_seq_keep_at:
    // stays GPU-resident during TTFT (0 ms D2H copy) and is materialized into a regular host checkpoint
    // (clearing kept and materialize_on_save) before prompt_save(), idle staging, or another keep_at.
    bool materialize_on_save = false;

    bool in_memory() const {
        return kept && data.empty();
    }

    size_t size() const {
        return data.empty() ? file_size : data.size();
    }

    bool empty() const {
        return size() == 0;
    }

    void clear() {
        pos_min = 0;
        pos_max = 0;
        n_tokens = 0;
        data.clear();
        file_offset = 0;
        file_size   = 0;
        kept        = false;
        materialize_on_save = false;
    }
};

struct server_prompt {
    server_tokens tokens;

    server_state_buffer data;

    std::list<server_prompt_checkpoint> checkpoints;

    // a prompt the cache keeps on disk: its state and its checkpoints' data are in this file instead
    std::string file;
    size_t      file_data_offset = 0;
    size_t      file_data_size   = 0;

    // Non-zero while an async disk save of this entry is still in flight on the background writer thread.
    // While non-zero, `data` (and checkpoint `data`) holds the immutable serialized bytes in RAM so reads
    // hit directly from RAM with zero disk wait.
    uint64_t    pending_write_id = 0;

    // how many of the tokens every state of this prompt's conversation starts with: the prefix other conversations
    // share (the leading system messages and tools) and the user messages before the first reply; 0 if unknown
    // (not a chat prompt, no system message, or a prompt as the cache found it on disk)
    int64_t n_conversation = 0;

    // a prefix cache (server_prompt_cache::use_prefix_dir): made by another server for this model, read from its
    // file and never written, removed or counted against the cache's limits
    bool read_only = false;

    // After a context shift or --cache-reuse moves rows, the number of leading tokens whose rows
    // remain in place (-1 when no rows have moved). Moved rows depend on discarded or earlier
    // tokens, so the state is never saved and later prompts reuse at most n_in_place tokens.
    int64_t n_in_place = -1;

    bool rows_in_place() const {
        return n_in_place < 0 || n_in_place >= n_tokens();
    }

    // Empty for the base model. No key means the slot's state cannot be shared.
    std::optional<std::string> adapter_key = std::string();
    std::optional<ssd::platform::file_identity> prefix_identity;
    // Checked section offsets belong to this file version and this server context.
    struct format_checks {
        const llama_context * ctx = nullptr;
        std::optional<ssd::platform::file_identity> file;
        std::map<std::pair<size_t, llama_state_seq_flags>, bool> sections;
    };
    format_checks checked;

    size_t size() const {
        size_t res = file.empty() ? data.size() : file_data_size;

        for (const auto & checkpoint : checkpoints) {
            res += checkpoint.size();
        }

        return res;
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            data,
            checkpoints,
            file,
            file_data_offset,
            file_data_size,
            0,
            n_conversation,
            read_only,
            n_in_place,
            adapter_key,
            prefix_identity,
            {},
        };
    }
};

// For a state that cannot be rolled back: how many tokens of `tokens_new` a prompt lets a slot skip, restoring its
// whole state (when that is a prefix of tokens_new) or else its last checkpoint inside the common prefix,
// leaving a token of tokens_new for logits unless this is a prewarm; -1 if neither fits. *checkpoint is the checkpoint to
// restore, nullptr for the whole state.
int64_t server_prompt_reuse_full(
        const server_prompt              & prompt,
        const server_tokens              & tokens_new,
        const server_prompt_checkpoint ** checkpoint, bool prewarm = false);

// The places of a prompt where the server keeps a state for later prompts (oaicompat_chat_params_parse): the end of
// the shared prefix (the leading system messages and the tools, which every conversation with the app's setup starts
// with) and of the context prefix (with the user's context too: the second system message of a Responses request and
// the environment Codex sends after it up to its date, or the environment Claude's apps send, up to the date that ends
// it or else the user's words), whose states go to the prompt cache, and the branch points inside them, where the
// prompt of another user or setup is likely to part from this one (where a group of tools ends, where the data in the
// user's context starts and where the user's own data starts after a detail mode's), which the slot keeps
// checkpoints at when the memory can save an earlier state after a batch (a memory that cannot, a recurrent one, keeps
// those in the user's context inside the batch when it can: llama_state_seq_keep_at), and the states kept in the
// prompt cache carry. 0 for none.
struct server_prompt_points {
    int64_t              n_shared  = 0;
    int64_t              n_context = 0;
    std::vector<int64_t> branch;         // sorted, each inside the shared or the context prefix
    std::vector<int64_t> context_branch; // those of branch in the user's context (where its data, and the user's own data, starts), sorted

    // every point, sorted
    std::vector<int64_t> all() const {
        std::vector<int64_t> out = branch;
        for (const int64_t n : { n_shared, n_context }) {
            if (n > 0) {
                out.push_back(n);
            }
        }
        std::sort(out.begin(), out.end());
        out.erase(std::unique(out.begin(), out.end()), out.end());
        return out;
    }

    // whether n is a point, rounded down to a multiple of align (the positions a memory can save an earlier state at)
    bool has(int64_t n, int64_t align = 1) const {
        const auto at = [&](int64_t p) { return p > 0 && p - p % std::max<int64_t>(1, align) == n; };
        return at(n_shared) || at(n_context) || std::any_of(branch.begin(), branch.end(), at);
    }

    // whether the state at n, rounded as above, goes to the prompt cache
    bool kept(int64_t n, int64_t align = 1) const {
        const auto at = [&](int64_t p) { return p > 0 && p - p % std::max<int64_t>(1, align) == n; };
        return at(n_shared) || at(n_context);
    }

    // the last branch point in the user's context in (n0, n1), the tokens of a batch past its first: where a memory
    // that cannot save an earlier state keeps one inside the batch; 0 for none. The points there are where the data
    // starts, which a prompt of another detail mode parts at, and where the user's own data starts, after the mode's
    // sections, which a prompt of the same mode and other data of the user's parts at; the prefix caches are made
    // for each mode, so a batch that holds both keeps the later one.
    int64_t context_branch_in(int64_t n0, int64_t n1) const {
        for (auto it = context_branch.rbegin(); it != context_branch.rend(); ++it) {
            if (*it > n0 && *it < n1) {
                return *it;
            }
        }
        return 0;
    }

    // The prompt's tokens [n_before, replaced_end) became others, delta more (server_tokens_reuse_text): a point after
    // them moves with them, one inside them is lost.
    void replaced(int64_t n_before, int64_t replaced_end, int64_t delta) {
        const auto move = [&](int64_t & n) {
            if (n >= replaced_end) {
                n += delta;
            } else if (n > n_before) {
                n = 0;
            }
        };
        move(n_shared);
        move(n_context);
        for (auto * points : { &branch, &context_branch }) {
            for (int64_t & n : *points) {
                move(n);
            }
            points->erase(std::remove(points->begin(), points->end(), 0), points->end());
        }
    }
};

// Whether the state a slot holds goes to the prompt cache before a new prompt that shares n_common of its n_state
// tokens takes the slot, so that its conversation can go on from it later: when the new prompt keeps less than half of
// it (f_keep, upstream's rule), and for a state that cannot be rolled back whenever the new prompt parts from it. Such
// a state is kept only up to its end and its checkpoints, so the new prompt keeps none of its tail; another
// conversation behind the same system prompt and tools keeps more than half and would let it go.
inline bool server_prompt_save_before_switch(float f_keep, common_context_seq_rm_type seq_rm_type, int64_t n_common,
                                             int64_t n_state) {
    return f_keep < 0.5f || (seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL && n_common < n_state);
}

// For a memory that is checkpointed only between batches: whether a prompt batch stops after n_done of the prompt's
// n_prompt tokens, so that a checkpoint can be taken there. It stops at the end of the shared and of the context prefix
// and 4 tokens before the end of the prompt (the generation prompt may be rendered differently in the next turn). It
// does not stop at the branch points unless asked to (at_branch, --checkpoint-branch-points, for a server that makes
// prefix caches): each stop reads the model's weights once more, a cost every new prompt pays for a state that serves
// only some later ones; a memory that can save an earlier state keeps them after the batch, and a recurrent one keeps
// the last of those in the user's context inside it when it can (llama_state_seq_keep_at,
// server_prompt_points::context_branch_in).
inline bool server_prompt_batch_stops(int64_t n_done, int64_t n_prompt, const server_prompt_points & points,
                                      int64_t n_batch, bool at_branch = false, bool stop_at_end = true) {
    const int64_t n_end = n_prompt - std::min<int64_t>(n_batch, 4);
    return (stop_at_end && n_done == n_end && n_end >= 64) ||
           (n_done >= 64 && n_done < n_end && (at_branch ? points.has(n_done) : points.kept(n_done)));
}

// For a memory that saves an earlier state after the batch that went past it (llama_state_seq_at_align): whether the
// batch ends after n_in_batch of its tokens, once it holds one of the prompt's points (past_point). Such a state is
// there only while the batch's last ubatch is the one that went past it: a sliding window gives the cells the state
// needs to the positions of a later ubatch. So a batch that holds a point ends with the ubatch that holds it.
inline bool server_prompt_batch_ends_for_point(bool past_point, int64_t n_in_batch, int64_t n_ubatch) {
    return past_point && n_ubatch > 0 && n_in_batch % n_ubatch == 0;
}

// The checkpoint that goes to make room by count for a new one after n_new tokens, when the slot keeps at most n_max
// checkpoints that are not at one of the prompt's points: the oldest of those, while they are n_max, and none when the
// new one is at a point. The checkpoints at points are as many as the points, and they serve the prompts that part
// there, so they are kept, within the memory limit like the others. end() when none goes.
inline std::list<server_prompt_checkpoint>::iterator server_prompt_checkpoint_over_count(
        std::list<server_prompt_checkpoint> & checkpoints, const server_prompt_points & points, int64_t align,
        int64_t n_new, int32_t n_max) {
    if (points.has(n_new, align)) {
        return checkpoints.end();
    }
    const auto ordinary = [&](const server_prompt_checkpoint & cp) { return !points.has(cp.n_tokens, align); };
    if (std::count_if(checkpoints.begin(), checkpoints.end(), ordinary) < n_max) {
        return checkpoints.end();
    }
    return std::find_if(checkpoints.begin(), checkpoints.end(), ordinary);
}

// Whether `prompt` is a newer state of the conversation that the cached prompt `old` is a state of, and takes its
// place in the prompt cache. The two are states of one conversation when they share the conversation's opening
// (prompt.n_conversation tokens): the system messages, the tools and the user messages before the first reply. A
// conversation that only starts behind the same system messages and tools parts from the prompt before that, and
// the shared prefix kept for all of them is shorter than it. The newer state replaces only one that is not longer:
// a short request made beside a long conversation, with the same opening, leaves the long state in place.
inline bool server_prompt_supersedes(const server_prompt & prompt, const server_prompt & old) {
    const int64_t n = prompt.n_conversation;
    if (prompt.adapter_key != old.adapter_key || n <= 0 || n >= prompt.n_tokens() || old.n_tokens() > prompt.n_tokens()) {
        return false;
    }
    return (int64_t) old.tokens.get_common_prefix(prompt.tokens) >= n;
}

inline const server_prompt_checkpoint * server_prompt_find_checkpoint_before_pos(
        const server_prompt & prompt,
        llama_pos             p0) {
    for (auto it = prompt.checkpoints.rbegin(); it != prompt.checkpoints.rend(); ++it) {
        if (it->pos_max < p0 && it->n_tokens >= 0 && (size_t) it->n_tokens <= prompt.tokens.size()) {
            return &*it;
        }
    }

    return nullptr;
}

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
        this->prefill_pause_max_pending_bytes = this->limit_size > 0
            ? std::min<size_t>(default_prefill_pause_max_pending_bytes, this->limit_size)
            : default_prefill_pause_max_pending_bytes;
    }
    // completes the file it is adding a kept checkpoint to (fill_kept)
    ~server_prompt_cache();

    // Keep the prompts in files under `dir` instead of in memory. They outlive the server: prompts saved by a server
    // for the same model, runtime settings, exact MTP head and adapter provenance are found again on start across
    // compatible engine builds, while incompatible or foreign files are removed. Loading a prompt leaves its file in
    // place, so a shared prefix serves every conversation that starts with it.
    void use_dir(const std::string & dir, const std::string & fingerprint);

    bool on_disk() const {
        return !dir.empty();
    }

    // Also restore from the prefix caches in `dir`: cached prompts that another server made for this model and that
    // came with it (a download), each the state after the shared prefix of an app's requests: files of that server's
    // prompt cache on disk, whose fingerprint is `fingerprint` (the model, not where it is) and the build that saved
    // them, any build. The cache only reads them: it
    // neither removes them nor counts them against its limits, and it reads the directory again when the directory
    // changes, so a file put there while the server runs serves the next request.
    void use_prefix_dir(const std::string & dir, const std::string & fingerprint);

    std::list<server_prompt> states; // least recently used first

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit (memory only)
    size_t limit_tokens = 0;

    std::string dir;
    int         dir_lock = -1;   // held while the cache has the directory (ssd::platform::lock_exclusive)
    std::string fingerprint;

    std::string prefix_dir;
    std::string prefix_fingerprint;

    // of the cache's own states, not the prefix caches
    size_t size() const;

    size_t n_tokens() const;

    // Save the slot's state for `prompt`, with the prompt's checkpoints, unless the cache can already restore it.
    // The older states of the same conversation go (server_prompt_supersedes): a conversation whose history is
    // rendered or sent differently from one turn to the next leaves states that no later prompt extends.
    // The state is the current one (current = true) or the one the sequence had after prompt.tokens, which needs a
    // memory that can save an earlier state (llama_state_seq_can_save_at). A checkpoint at a state the memory kept is
    // left out; the file of a prefix the slot keeps (with_kept) gets it later, while the server is idle (fill_kept).
    bool save(
            const server_prompt        & prompt,
            bool                         current,
            llama_context              * ctx,
            int32_t                      id_slot,
            common_context_seq_rm_type   seq_rm_type,
            bool                         with_kept = false,
            bool                         async_disk = false,
            const server_state_buffer  * staged_data = nullptr,
            const std::list<server_prompt_checkpoint> * staged_checkpoints = nullptr);

    // Whether `prompt` is already restorable from the cache (thread-safe index query).
    bool has_cached(
            const server_prompt        & prompt,
            common_context_seq_rm_type   seq_rm_type,
            const llama_context        * ctx = nullptr);

    // Block until all queued async full-file disk writes finish (must not be called while holding index_mutex).
    // Overrides any active prefill pause so callers never deadlock.
    void flush_pending_writes();

    // Refcounted pause for background async disk writes while any server slot is in active prompt prefill,
    // keeping immutable RAM state buffers live for instant hits without contending with cold SSD reads.
    // Destruction, flush_pending_writes(), abandoned-job reclamation, and the pending RAM safety cap bypass
    // the pause so memory stays bounded on unified-memory systems.
    void begin_prefill_pause();
    void end_prefill_pause();

    // Load into the slot the cached state that lets it skip the most of `tokens_new`, if that is more than
    // `n_reuse_slot`, the number of tokens the slot can already reuse.
    bool load(
            server_prompt              & prompt,
            const server_tokens        & tokens_new,
            int64_t                      n_reuse_slot,
            llama_context              * ctx,
            int32_t                      id_slot,
            common_context_seq_rm_type   seq_rm_type, bool prewarm = false, bool prefer_longest = false);

    // Validated published entry tokens and sorted restorable checkpoint token counts (< tokens.size()).
    struct published_entry {
        server_tokens        tokens;
        std::vector<int64_t> checkpoints;
    };

    // Tokens of a validated published entry, or empty if absent for this model.
    server_tokens published_tokens(const std::string & digest);

    // Tokens and restorable checkpoints of a validated published entry, or empty tokens if absent.
    published_entry published_prefix(const std::string & digest);

    void update();

    // A file of a prefix the slot keeps is saved as any other, without the checkpoint at the state the memory kept;
    // the file can get it afterwards. Once the slot's request is done, this takes that state from the memory (a
    // checkpoint the slot already took into host memory is copied at the save), and a writer thread, only while the
    // server is idle (set_idle), writes the file with the checkpoint under another name and syncs it. If the cache
    // still has the file as it saved it, the writer gives the new file its name, the index takes its layout and size,
    // and the cache drops what its limits no longer hold, as after any save; the state goes with the writer's work.
    // One state waits for the writer: a newer one takes the place of one it has not added. A state the memory no
    // longer has (an operation changed the sequence before it) is not added, and the file stays as saved in every
    // case but the last step. Call it for a slot once its request is done or before the slot takes another task, and
    // for every slot (id_slot -1) before asking the memory to keep another state.
    void fill_kept(llama_context * ctx, int32_t id_slot);

    // whether no slot is processing: the writer of fill_kept works only while none is and no request is in flight
    // (server_request_in_flight); a stopping cache completes its file
    void set_idle(bool idle);

private:
    struct kept_file {
        server_prompt      entry;           // the file as the cache saved it
        ssd::platform::file_identity version; // and which file that is (server_prompt_same_file)
        int32_t            id_slot  = -1;
        server_prompt_checkpoint checkpoint; // the kept state's place (pos_min, pos_max, n_tokens)
        size_t             size   = 0;
        server_state_buffer data;           // the state, taken from the memory
        std::string        tmp;             // the file with the checkpoint, so far
        bool               taken     = false; // data holds the state
        bool               abandoned = false; // a newer state took its place, or the cache removed the file
    };
    struct pending_disk_checkpoint {
        llama_pos           pos_min  = 0;
        llama_pos           pos_max  = 0;
        int64_t             n_tokens = 0;
        server_state_buffer data;
    };
    struct pending_disk_write {
        uint64_t                             id = 0;
        std::string                          path;
        std::string                          tmp;
        std::string                          file_fingerprint;
        llama_tokens                         tokens;
        server_state_buffer                  state_data;
        std::vector<pending_disk_checkpoint> checkpoints;
        std::vector<std::string>             superseded_files; // accessed under kept_mutex
        size_t                               total_bytes = 0;  // state + checkpoint bytes; guarded by kept_mutex
        bool                                 abandoned = false;
    };
    // Conservative safety cap on deferred async disk writes while prefill-paused so back-to-back
    // prompts cannot accumulate unbounded RAM or trigger swapout on unified-memory systems.
    static constexpr size_t default_prefill_pause_max_pending_bytes = size_t(512) << 20;
    static constexpr size_t default_prefill_pause_max_pending_jobs  = 2;

    std::list<kept_file>          kept_files;     // the writer erases one once it is done with it
    std::list<pending_disk_write> pending_writes; // full-file disk saves serviced on the writer thread (paused during prefill)
    std::mutex                    kept_mutex;     // after index_mutex, where both are taken
    std::condition_variable       kept_cv;
    std::thread                   kept_writer;
    bool                          kept_stop  = false;
    bool                          kept_idle  = true;
    size_t                        prefill_pause_count = 0;
    size_t                        flush_waiters       = 0;
    size_t                        prefill_pause_max_pending_bytes = default_prefill_pause_max_pending_bytes;
    size_t                        prefill_pause_max_pending_jobs  = default_prefill_pause_max_pending_jobs;
    uint64_t                      kept_count = 0;
    uint64_t                      pending_write_seq = 0;
    // the index (states) and its limits: the public calls and the writer's last step take it
    mutable std::recursive_mutex index_mutex;
    bool should_pause_pending_write_locked() const;
    bool drop_abandoned_pending_locked(std::unique_lock<std::mutex> & lock,
                                       const pending_disk_write * exclude = nullptr);
    void write_kept();     // the writer thread
    bool add_kept(kept_file & kept, std::unique_lock<std::mutex> & lock); // the writer's work on one file
    void write_pending_disk(pending_disk_write & job, std::unique_lock<std::mutex> & lock);

    friend struct server_prompt_cache_testing; // Explicit metadata-only unit fixture; no production admission shortcut.
    // the cached prompt that lets the slot skip the most of tokens_new, if more than n_reuse_slot (end() if none),
    // with the checkpoint it starts from (nullptr for its whole state) and the tokens it lets the slot skip
    std::list<server_prompt>::iterator best_to_load(const server_prompt & prompt, const server_tokens & tokens_new,
                                                    int64_t n_reuse_slot, common_context_seq_rm_type seq_rm_type,
                                                    llama_context * ctx,
                                                    const server_prompt_checkpoint ** checkpoint, int64_t * n_tokens,
                                                    const std::vector<const server_prompt *> & refused = {},
                                                    bool prewarm = false, bool prefer_longest = false);
    enum class take_result { restored, stale_index, resource_refused, resource_refused_dirty, restore_failed };
    // stale_index and resource_refused leave the sequence untouched. resource_refused_dirty keeps the cached
    // entry for retry while signaling that the slot may have been partially overwritten and must be cleared.
    // restore_failed removes an unusable entry and signals that the slot may have been overwritten.
    take_result take(std::list<server_prompt>::iterator it_best, const server_prompt_checkpoint * checkpoint_best,
              int64_t n_tokens_best, server_prompt & prompt, llama_context * ctx, int32_t id_slot);
    void remove_obsolete(const server_prompt & prompt, common_context_seq_rm_type seq_rm_type);
    // removes the states `prompt` supersedes, except `saved`, the cache's own entry of it
    void remove_superseded(const server_prompt & prompt, const server_prompt * saved);
    bool contains(const server_prompt & prompt, common_context_seq_rm_type seq_rm_type,
                  const llama_context * ctx = nullptr);
    void remove(std::list<server_prompt>::iterator it);
    // reads the prefix cache directory again if it changed since the last read
    void scan_prefix_dir();
    int64_t prefix_dir_time = -1;
    // Present file versions that failed header validation or native restore. A replacement is tried again.
    std::unordered_map<std::string, ssd::platform::file_identity> prefix_unusable;
};

// The model's identity in a prefix cache's fingerprint: the size and the header (metadata and tensor list) of each
// file it loads from, the files of a split model included. Neither the path nor the time of a file is in it.
std::string server_model_files_identity(const std::vector<std::string> & paths);

// Hash of runtime settings that alter computed state values (GGUF metadata overrides, RoPE/YaRN
// settings, attention type, control vectors, quantized KV rotation disable, and LongRoPE
// short/long factor selection). Empty when all settings are at model defaults.
std::string server_prompt_settings_identity(const common_params & params, int32_t rope_factors_long = -1);

std::string server_adapter_file_identity(const std::string & path);
std::optional<std::string> server_prompt_adapter_key(const std::vector<std::string> & identities,
        const std::vector<common_adapter_lora_info> & adapters);
