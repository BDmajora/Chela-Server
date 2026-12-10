#include "llama-memory-recurrent.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-io.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <new>
#include <stdexcept>

//
// llama_memory_recurrent
//



static constexpr uint32_t RECR_STATE_MTP_SHIFT = 8;

llama_memory_recurrent::llama_memory_recurrent(
        const llama_model & model,
                ggml_type   type_r,
                ggml_type   type_s,
                     bool   offload,
                 uint32_t   mem_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
    const layer_filter_cb & filter) : arch(model.arch), hparams(model.hparams), n_seq_max(n_seq_max) {
    const int32_t n_layer = hparams.n_layer;

    head = 0;
    size = mem_size;
    used = 0;
    this->n_rs_seq = n_rs_seq;
    rs_idx.assign(mem_size, 0);
    // every state tensor holds 1 + n_rs_seq planes of `size` rows
    const int64_t n_rows = int64_t(mem_size) * (1 + n_rs_seq);

    cells.clear();
    cells.resize(mem_size);

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(((hparams.ple_conv_state() > 0 ? 3u : 2u)*n_layer + hparams.n_mtp)*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    p_l.resize(n_layer);
    r_l.resize(n_layer);
    s_l.resize(n_layer);
    p_keep.assign(n_layer, nullptr);
    r_keep.assign(n_layer, nullptr);
    s_keep.assign(n_layer, nullptr);
    h_keep.assign(hparams.n_layer_all(), nullptr);
    keep_supported = model.arch == LLM_ARCH_QWEN3NEXT || model.arch == LLM_ARCH_QWEN35 ||
                     model.arch == LLM_ARCH_QWEN35MOE || model.arch == LLM_ARCH_QWEN4EXP;

    for (int i = 0; i < n_layer; i++) {
        if (filter && !filter(i)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: skipped\n", __func__, i);
            continue;
        }

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(i);

            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s, layer %3d: dev = %s\n", __func__, i, dev_name);

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for rs cache");
        }

        ggml_tensor * r = ggml_new_tensor_2d(ctx, type_r, hparams.n_embd_r(), n_rows);
        ggml_tensor * s = ggml_new_tensor_2d(ctx, type_s, hparams.n_embd_s(), n_rows);
        ggml_format_name(r, "cache_r_l%d", i);
        ggml_format_name(s, "cache_s_l%d", i);
        r_l[i] = r;
        s_l[i] = s;
        if (hparams.ple_conv_state() > 0 && hparams.is_ple(i)) {
            ggml_tensor * p = ggml_new_tensor_2d(ctx, type_r, hparams.ple_conv_state(), n_rows);
            ggml_format_name(p, "cache_ple_r_l%d", i);
            p_l[i] = p;
        }
    }

    // The MTP head reads the hidden state of the position before each token: a sequence's last one is a state as
    // the conv histories are, with their rollback planes, and a new sequence's is zero.
    h_l.resize(hparams.n_layer_all());
    for (uint32_t i = hparams.n_layer; i < hparams.n_layer_all(); i++) {
        ggml_backend_buffer_type_t buft = offload ? ggml_backend_dev_buffer_type(model.dev_layer(i)) : ggml_backend_cpu_buffer_type();
        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for rs cache");
        }
        ggml_tensor * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hparams.n_embd_h(), n_rows);
        ggml_format_name(h, "cache_mtp_h_l%u", i);
        h_l[i] = h;
    }

    // allocate tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = hparams.sizes_only() ? ggml_backend_buft_alloc_buffer(buft, 0) :
            ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft);
        if (!buf) {
            throw std::runtime_error("failed to allocate buffer for rs cache");
        }
        if (hparams.sizes_only()) {
            for (auto * t = ggml_get_first_tensor(ctx.get()); t; t = ggml_get_next_tensor(ctx.get(), t)) {
                t->buffer = buf;
            }
        } else {
            ggml_backend_buffer_clear(buf, 0);
        }
        if (llama_memory_probe::depth() == 0) LLAMA_LOG_INFO("%s: %10s RS buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
        ctxs_bufs.emplace_back(std::move(ctx), buf);
    }

    if (llama_memory_probe::depth() == 0) {
        const size_t memory_size_r = size_r_bytes();
        const size_t memory_size_s = size_s_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u seqs, %u rollback planes), R (%s): %7.2f MiB, S (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_r + memory_size_s) / (1024.0f * 1024.0f), mem_size, n_layer, n_seq_max, n_rs_seq,
                ggml_type_name(type_r), (float)memory_size_r / (1024.0f * 1024.0f),
                ggml_type_name(type_s), (float)memory_size_s / (1024.0f * 1024.0f));
    }
}

void llama_memory_recurrent::clear(bool data) {
    for (int32_t i = 0; i < (int32_t) size; ++i) {
        cells[i].pos = -1;
        cells[i].seq_id.clear();
        cells[i].src = -1;
        cells[i].tail = -1;
        cells[i].rs_max = 0;
    }
    std::fill(rs_idx.begin(), rs_idx.end(), 0);
    keep_changed(-1, 0, std::numeric_limits<llama_pos>::max(), 0);

    head = 0;
    used = 0;

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
        for (auto & [_, buf] : keep_bufs) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
}

bool llama_memory_recurrent::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    //printf("[DEBUG] calling llama_memory_recurrent::seq_rm` with `seq_id=%d, p0=%d, p1=%d`\n", seq_id, p0, p1);
    uint32_t new_head = size;

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // models like Mamba or RWKV can't have a state partially erased at the end
    // of the sequence because their state isn't preserved for previous tokens
    if (seq_id >= (int64_t) size) {
        // could be fatal
        return false;
    }
    // partial intersection is invalid if it includes the final pos, unless the state's planes go back that far
    // (the rows of a draft its verification rejected): the next ubatch reads the plane of the kept position
    llama_pos back = 0;
    if (0 <= seq_id) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            const auto & cell = cells[tail_id];
            if (0 < p0 && p0 <= cell.pos && p1 > cell.pos) {
                back = cell.pos - (p0 - 1);
                if (cell.seq_id.size() != 1 || back < 1 || (uint32_t) back > cell.rs_max) {
                    return false;
                }
            }
        }
    } else {
        // seq_id is negative, then the range should include everything or nothing
        if (p0 != p1 && (p0 != 0 || p1 != std::numeric_limits<llama_pos>::max())) {
            //printf("[DEBUG] inside `llama_memory_recurrent::seq_rm`: `seq_id` is negative, so returning false\n");
            return false;
        }
    }

    // the removal happens (one rejected above changes nothing)
    keep_changed(seq_id, p0, p1, p0);

    if (0 <= seq_id) {
        int32_t & tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (back > 0) {
                rs_idx[seq_id] += (uint32_t) back;
                cell.rs_max -= (uint32_t) back;
                cell.pos = p0 - 1;
                return true;
            }
            // invalidate tails which will be cleared
            if (p0 <= cell.pos && cell.pos < p1) {
                tail_id = -1;
            }
        }
    }

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].pos >= p0 && cells[i].pos < p1) {
            if (seq_id < 0) {
                cells[i].seq_id.clear();
            } else if (cells[i].has_seq_id(seq_id)) {
                cells[i].seq_id.erase(seq_id);
            } else {
                continue;
            }
            if (cells[i].is_empty()) {
                // keep count of the number of used cells
                if (cells[i].pos >= 0) {
                    used--;
                }
                cells[i].pos = -1;
                cells[i].src = -1;
                if (new_head == size) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }
    // a sequence without a state has nothing to roll back
    for (uint32_t s = 0; s < size; ++s) {
        if ((seq_id < 0 || (llama_seq_id) s == seq_id) && cells[s].tail < 0) {
            rs_idx[s] = 0;
        }
    }
    for (auto & cell : cells) {
        if (cell.is_empty()) { cell.rs_max = 0; }
    }

    return true;
}

void llama_memory_recurrent::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    if (seq_id_src == seq_id_dst) {
        return;
    }
    // the destination's state becomes the source's
    keep_changed(seq_id_dst, 0, std::numeric_limits<llama_pos>::max(), 0);

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if ((uint32_t) seq_id_dst < size && (uint32_t) seq_id_src < size) {
        auto & tail_src = cells[seq_id_src];
        auto & tail_dst = cells[seq_id_dst];
        if (tail_dst.tail >= 0) {
            // clear destination seq_id if it wasn't empty
            auto & cell_dst = cells[tail_dst.tail];

            cell_dst.seq_id.erase(seq_id_dst);
            tail_dst.tail = -1;
            if (cell_dst.seq_id.empty()) {
                cell_dst.pos = -1;
                cell_dst.src = -1;
                used -= 1;
            }
        }
        if (tail_src.tail >= 0) {
            auto & cell_src = cells[tail_src.tail];

            cell_src.seq_id.insert(seq_id_dst);
            tail_dst.tail = tail_src.tail;
        }
        // the copy reads the state the source does, a pending rollback's plane too
        rs_idx[seq_id_dst] = tail_src.tail >= 0 ? rs_idx[seq_id_src] : 0;
    }
}

void llama_memory_recurrent::seq_keep(llama_seq_id seq_id) {
    uint32_t new_head = size;
    // every other sequence goes
    if (keep.seq_id != seq_id) {
        keep_changed(keep.seq_id, 0, std::numeric_limits<llama_pos>::max(), 0);
    }

    for (uint32_t i = 0; i < size; ++i) {
        if ((llama_seq_id) i != seq_id) {
            cells[i].tail = -1;
        }

        if (!cells[i].has_seq_id(seq_id)) {
            if (cells[i].pos >= 0) {
                used--;
            }

            cells[i].pos = -1;
            cells[i].src = -1;
            cells[i].seq_id.clear();

            if (new_head == size){
                new_head = i;
            }
        } else {
            cells[i].seq_id.clear();
            cells[i].seq_id.insert(seq_id);
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != size && new_head < head) {
        head = new_head;
    }
}

void llama_memory_recurrent::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    if (shift == 0) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the
    if (p0 == p1) {
        return;
    }

    keep_changed(seq_id, p0, p1, p0 + shift);

    // for Mamba-like or RWKV models, only the pos needs to be shifted
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                if (seq_id != keep.seq_id && cell.has_seq_id(keep.seq_id)) {
                    keep_moved(cell.pos, cell.pos + shift); // the kept sequence's too
                }
                cell.pos += shift;
            }
        }
    }
}

void llama_memory_recurrent::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    keep_changed(seq_id, p0, p1, p0 / d);

    // for Mamba-like or RWKV models, only the pos needs to be changed
    if (0 <= seq_id && seq_id < (int64_t) size) {
        const int32_t tail_id = cells[seq_id].tail;
        if (tail_id >= 0) {
            auto & cell = cells[tail_id];
            if (cell.has_seq_id(seq_id) && p0 <= cell.pos && cell.pos < p1) {
                if (seq_id != keep.seq_id && cell.has_seq_id(keep.seq_id)) {
                    keep_moved(cell.pos, cell.pos / d); // the kept sequence's too
                }
                cell.pos /= d;
            }
        }
    }
}

llama_pos llama_memory_recurrent::seq_pos_min(llama_seq_id seq_id) const {
    llama_pos result = std::numeric_limits<llama_pos>::max();

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::min(result, cells[i].pos);
        }
    }

    if (result == std::numeric_limits<llama_pos>::max()) {
        result = -1;
    }

    return result;
}

llama_pos llama_memory_recurrent::seq_pos_max(llama_seq_id seq_id) const {
    llama_pos result = -1;

    for (uint32_t i = 0; i < size; ++i) {
        if (cells[i].has_seq_id(seq_id)) {
            result = std::max(result, cells[i].pos);
        }
    }

    return result;
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_recurrent::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : ctxs_bufs) {
        auto * buft = ggml_backend_buffer_get_type(buf.get());
        ret[buft] += hparams.sizes_only() ? ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft) :
            ggml_backend_buffer_get_size(buf.get());
    }
    for (const auto & [ctx, buf] : keep_bufs) {
        ret[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
    }
    return ret;
}

llama_memory_context_ptr llama_memory_recurrent::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // TODO: non-sequential equal split can be done if using unified KV cache
                //       for simplicity, we always use sequential equal split for now
                ubatch = balloc.split_equal(n_ubatch, true);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        if (!prepare(ubatches)) {
            break;
        }

        return std::make_unique<llama_memory_recurrent_context>(this, std::move(ubatches));
    } while (false);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_recurrent::init_full() {
    return std::make_unique<llama_memory_recurrent_context>(this);
}

llama_memory_context_ptr llama_memory_recurrent::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(lctx);
    GGML_UNUSED(optimize);

    return std::make_unique<llama_memory_recurrent_context>(LLAMA_MEMORY_STATUS_NO_UPDATE);
}

bool llama_memory_recurrent::prepare(const std::vector<llama_ubatch> & ubatches) {
    // simply remember the full state because it is very small for this type of cache
    // TODO: optimize
    auto org_cells = cells;
    auto org_used = used;
    auto org_head = head;
    auto org_rs_idx = rs_idx; // find_slot consumes a pending rollback

    bool success = true;

    for (const auto & ubatch : ubatches) {
        if (!find_slot(ubatch)) {
            success = false;
            break;
        }
    }

    // restore the original state
    cells = std::move(org_cells);
    used = org_used;
    head = org_head;
    rs_idx = std::move(org_rs_idx);

    return success;
}

bool llama_memory_recurrent::find_slot(const llama_ubatch & ubatch) {
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;
    const uint32_t n_seqs       = ubatch.n_seqs;
    // Evaluate before mutating cells: a ubatch that keeps an in-batch state takes the keep path
    // instead of writing rollback planes, so its cell cannot advertise rollback planes.
    const bool keep_in_ubatch = keep_index(ubatch) >= 0;

    // if we have enough unused cells before the current head ->
    //   better to start searching from the beginning of the cache, hoping to fill it
    if (head > used + 2*n_seqs) {
        head = 0;
    }

    // For recurrent state architectures (like Mamba or RWKV),
    // each cache cell can store the state for a whole sequence.
    // A slot should be always be contiguous.

    // can only process batches with an equal number of new tokens in each sequence
    GGML_ASSERT(ubatch.equal_seqs());

    int32_t min = size - 1;
    int32_t max = 0;

    // everything should fit if all seq_ids are smaller than the max
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens; // first token of sequence set s
        const uint32_t n_seq_id = ubatch.n_seq_id[i];

        for (uint32_t j = 0; j < n_seq_id; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];

            if (seq_id < 0 || (uint32_t) seq_id >= size) {
                // too big seq_id
                // TODO: would it be possible to resize the cache instead?
                LLAMA_LOG_ERROR("%s: seq_id=%d >= n_seq_max=%u Try using a bigger --parallel value\n", __func__, seq_id, n_seq_max);
                return false;
            }
            if (j > 0) {
                auto & seq = cells[seq_id];
                if (seq.tail >= 0) {
                    auto & cell = cells[seq.tail];
                    // clear cells from seq_ids that become shared
                    // (should not normally happen, but let's handle it anyway)
                    cell.seq_id.erase(seq_id);
                    seq.tail = -1;
                    if (cell.seq_id.empty()) {
                        cell.pos = -1;
                        cell.src = -1;
                        used -= 1;
                    }
                }
            }
        }
    }

#ifndef NDEBUG
    {
        std::vector<int32_t> tails_verif;
        tails_verif.assign(size, -1);
        for (uint32_t i = 0; i < size; ++i) {
            auto & cell = cells[i];
            for (llama_seq_id seq_id : cell.seq_id) {
                if (tails_verif[seq_id] != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tails_verif[seq_id]);
                }
                tails_verif[seq_id] = i;
            }
        }
        for (uint32_t i = 0; i < size; ++i) {
            if (tails_verif[i] != cells[i].tail) {
                LLAMA_LOG_ERROR("%s: wrong tail for seq_id %d, (%d instead of %d)\n", __func__, i, cells[i].tail, tails_verif[i]);
            }
        }
    }
#endif

    // find next empty cell
    uint32_t next_empty_cell = head;

    for (uint32_t i = 0; i < size; ++i) {
        if (next_empty_cell >= size) { next_empty_cell -= size; }
        auto & cell = cells[next_empty_cell];
        if (cell.is_empty()) { break; }
        next_empty_cell += 1;
    }

    // find usable cell range
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const llama_seq_id seq_id = ubatch.seq_id[i][0];
        auto & seq_meta = cells[seq_id];
        bool has_cell = false;
        if (seq_meta.tail >= 0) {
            auto & cell = cells[seq_meta.tail];
            GGML_ASSERT(cell.has_seq_id(seq_id));
            // does this seq_id "own" the cell?
            if (cell.seq_id.size() == 1) { has_cell = true; }
        }
        if (!has_cell) {
            auto & empty_cell = cells[next_empty_cell];
            GGML_ASSERT(empty_cell.is_empty());
            // copy old tail into the empty cell
            if (seq_meta.tail >= 0) {
                auto & orig_cell = cells[seq_meta.tail];
                empty_cell.pos = orig_cell.pos;
                empty_cell.src = orig_cell.src;
                empty_cell.rs_max = orig_cell.rs_max;
                orig_cell.seq_id.erase(seq_id);
                empty_cell.seq_id.insert(seq_id); // will be overwritten
                GGML_ASSERT(!orig_cell.is_empty()); // has at least one remaining seq_id
            }
            seq_meta.tail = next_empty_cell;
            // find next empty cell
            if (s + 1 < n_seqs) {
                for (uint32_t j = 0; j < size; ++j) {
                    next_empty_cell += 1;
                    if (next_empty_cell >= size) { next_empty_cell -= size; }
                    auto & cell = cells[next_empty_cell];
                    if (cell.is_empty()) { break; }
                }
            }
        }
        if (min > seq_meta.tail) { min = seq_meta.tail; }
        if (max < seq_meta.tail) { max = seq_meta.tail; }
    }

    // gather and re-order
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const int32_t dst_id = s + min;
        const int32_t src_id = cells[ubatch.seq_id[i][0]].tail;
        if (dst_id != src_id) {
            auto & dst_cell = cells[dst_id];
            auto & src_cell = cells[src_id];

            std::swap(dst_cell.pos, src_cell.pos);
            std::swap(dst_cell.src, src_cell.src);
            std::swap(dst_cell.rs_max, src_cell.rs_max);
            std::swap(dst_cell.seq_id, src_cell.seq_id);

            // swap tails
            for (uint32_t j = 0; j < size; ++j) {
                int32_t & tail = cells[j].tail;
                if (tail == src_id) {
                    tail = dst_id;
                } else if (tail == dst_id) {
                    tail = src_id;
                }
            }
        }
    }

    // update the pos of the used seqs
    for (uint32_t s = 0; s < n_seqs; ++s) {
        const uint32_t i = s*n_seq_tokens;
        const llama_pos last_pos = ubatch.pos[i + n_seq_tokens - 1];
        const int32_t cell_id = s + min;
        auto & cell = cells[cell_id];

        if (cell.pos >= 0 && last_pos != cell.pos + (llama_pos) n_seq_tokens) {
            // What should happen when the pos backtracks or skips a value?
            // Clearing the state mid-batch would require special-casing which isn't done.
            LLAMA_LOG_WARN("%s: non-consecutive token position %d after %d for sequence %d with %u new tokens\n",
                __func__, last_pos, cell.pos, ubatch.seq_id[i][0], n_seq_tokens);
        }
        cell.pos = last_pos;
        // the graph writes the planes of a short ubatch (a draft's verification) unless it keeps an in-batch state
        cell.rs_max = (keeps_planes(n_seq_tokens) && !keep_in_ubatch) ? n_seq_tokens - 1 : 0;
        cell.seq_id.clear();
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            const llama_seq_id seq_id = ubatch.seq_id[i][j];
            cell.seq_id.insert(seq_id);
            cells[seq_id].tail = cell_id;
        }
    }

    // Find first cell without src refs, to use as the zero-ed state
    {
        // TODO: bake-in src refcounts in the cell metadata
        std::vector<int32_t> refcounts(size, 0);
        for (size_t i = 0; i < size; ++i) {
            const int32_t src = cells[i].src;
            if (src >= 0) {
                refcounts[src] += 1;
            }
        }

        rs_z = -1;
        for (int i = min; i <= max; ++i) {
            if (refcounts[i] == 0) {
                rs_z = i;
                break;
            }
        }

        for (int i = min; i <= max; ++i) {
            if (cells[i].src < 0) {
                GGML_ASSERT(rs_z >= 0);
                cells[i].src0 = rs_z;
            } else {
                // Stage the source ids for all used cells to allow correct seq_* behavior
                // and still make these values available when setting the inputs
                cells[i].src0 = cells[i].src;
                // a rolled back sequence reads its state from the plane of the position it kept
                if (n_rs_seq > 0 && cells[i].seq_id.size() == 1) {
                    const llama_seq_id seq = *cells[i].seq_id.begin();
                    if (seq >= 0 && (uint32_t) seq < rs_idx.size() && rs_idx[seq] > 0) {
                        cells[i].src0 += int32_t(rs_idx[seq] * size);
                        rs_idx[seq] = 0;
                    }
                }
            }
            cells[i].src = i; // avoid moving or clearing twice
        }
    }

    // allow getting the range of used cells, from head to head + n
    head = min;
    n    = max - min + 1;
    used = std::count_if(cells.begin(), cells.end(),
        [](const mem_cell & cell){ return !cell.is_empty(); });

    // sanity check
    return n >= n_seqs;
}

std::unique_ptr<llama_memory_recurrent::metadata_undo> llama_memory_recurrent::save_metadata() const {
    auto saved = std::make_unique<metadata_undo>();
    saved->head  = head;
    saved->used  = used;
    saved->n     = n;
    saved->rs_z  = rs_z;
    saved->cells = cells;
    saved->rs_idx = rs_idx;
    saved->keep  = keep;
    return saved;
}

void llama_memory_recurrent::restore_metadata(metadata_undo & saved) noexcept {
    head = saved.head;
    used = saved.used;
    n    = saved.n;
    rs_z = saved.rs_z;
    // the cell count never changes, so the copy always has as many cells
    cells.swap(saved.cells);
    rs_idx.swap(saved.rs_idx);
    keep = saved.keep;
}

bool llama_memory_recurrent::get_can_shift() const {
    // shifting the pos is trivial for recurrent models
    return true;
}

size_t llama_memory_recurrent::total_size() const {
    size_t size = 0;
    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_memory_recurrent::size_r_bytes() const {
    size_t size_r_bytes = 0;

    for (const auto & r : r_l) {
        if (r != nullptr) {
            size_r_bytes += ggml_nbytes(r);
        }
    }

    for (const auto & p : p_l) { if (p) size_r_bytes += ggml_nbytes(p); }
    for (const auto & h : h_l) { if (h) size_r_bytes += ggml_nbytes(h); }
    return size_r_bytes;
}

size_t llama_memory_recurrent::size_s_bytes() const {
    size_t size_s_bytes = 0;

    for (const auto & s : s_l) {
        if (s != nullptr) {
            size_s_bytes += ggml_nbytes(s);
        }
    }

    return size_s_bytes;
}

void llama_memory_recurrent::state_admit(const llama_state_rows & rows, llama_seq_id dest) {
    const auto it = rows.find(this);
    if (it == rows.end() || it->second == 0) {
        return;
    }
    if (dest < 0 || uint32_t(dest) >= size ||
        std::none_of(cells.begin(), cells.end(), [&](const mem_cell & cell) {
            return cell.is_empty() || (cell.seq_id.size() == 1 && cell.has_seq_id(dest));
        })) {
        throw llama_state_capacity_error("no recurrent cell for the saved sequence");
    }
}

uint32_t llama_memory_recurrent::n_mtp_states() const {
    uint32_t n = 0;
    for (const auto * h : h_l) {
        if (h != nullptr) {
            ++n;
        }
    }
    return n;
}

bool llama_memory_recurrent::can_skip_mtp_state(uint32_t saved_n_mtp) const {
    return arch == LLM_ARCH_QWEN4EXP && n_mtp_states() == 0 && saved_n_mtp == 1 && hparams.n_embd_h() > 0;
}

void llama_memory_recurrent::state_check_data(llama_state_format_reader & io, uint32_t cell_count) const {
    const uint32_t s_trans_header = io.next_u32();
    if ((s_trans_header & 0xFFu) != 0) {
        throw std::runtime_error("incompatible s transposition");
    }
    const uint32_t saved_n_mtp = s_trans_header >> RECR_STATE_MTP_SHIFT;
    const uint32_t own_n_mtp   = n_mtp_states();
    const bool     skip_mtp    = saved_n_mtp != own_n_mtp && can_skip_mtp_state(saved_n_mtp);
    if (saved_n_mtp != own_n_mtp && !skip_mtp) {
        throw std::runtime_error("mismatched MTP hidden state count");
    }

    const uint32_t n_layer = hparams.n_layer;
    io.write(&n_layer, sizeof(n_layer));

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (r_l[il] == nullptr) continue;

        const int32_t r_type_i = (int32_t) r_l[il]->type;
        io.write(&r_type_i, sizeof(r_type_i));

        const uint64_t r_size_row = ggml_row_size(r_l[il]->type, hparams.n_embd_r());
        io.write(&r_size_row, sizeof(r_size_row));

        io.write_tensor(nullptr, 0, size_t(cell_count) * r_size_row);

        if (p_l[il] != nullptr) {
            const uint64_t p_size_row = ggml_row_size(p_l[il]->type, hparams.ple_conv_state());
            io.write(&p_size_row, sizeof(p_size_row));
            io.write_tensor(nullptr, 0, size_t(cell_count) * p_size_row);
        }
    }

    if (skip_mtp) {
        const uint64_t h_size_row = ggml_row_size(GGML_TYPE_F32, hparams.n_embd_h());
        for (uint32_t i = 0; i < saved_n_mtp; ++i) {
            io.write(&h_size_row, sizeof(h_size_row));
            io.write_tensor(nullptr, 0, size_t(cell_count) * h_size_row);
        }
    } else {
        for (const auto * h : h_l) {
            if (h == nullptr) continue;
            const uint64_t h_size_row = h->nb[1];
            io.write(&h_size_row, sizeof(h_size_row));
            io.write_tensor(nullptr, 0, size_t(cell_count) * h_size_row);
        }
    }

    for (uint32_t il = 0; il < n_layer; ++il) {
        if (s_l[il] == nullptr) continue;

        const int32_t s_type_i = (int32_t) s_l[il]->type;
        io.write(&s_type_i, sizeof(s_type_i));

        const uint64_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
        io.write(&s_size_row, sizeof(s_size_row));

        io.write_tensor(nullptr, 0, size_t(cell_count) * s_size_row);
    }
}

void llama_memory_recurrent::state_check(llama_state_format_reader & io, llama_state_seq_flags flags) const {
    GGML_UNUSED(flags);
    const uint32_t count = io.next_u32();
    if (count > 1) {
        throw std::runtime_error("too many recurrent cells in sequence state");
    }
    io.note_rows(this, count);
    io.cells(count, 0, 0);
    state_check_data(io, count);
}

void llama_memory_recurrent::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    GGML_UNUSED(flags);

    std::vector<std::pair<uint32_t, uint32_t>> cell_ranges; // ranges, from inclusive, to exclusive
    uint32_t cell_count = 0;

    // Count the number of cells with the specified seq_id
    // Find all the ranges of cells with this seq id (or all, when -1)
    uint32_t cell_range_begin = size;
    for (uint32_t i = 0; i < size; ++i) {
        const auto & cell = cells[i];
        if ((seq_id == -1 && !cell.is_empty()) || cell.has_seq_id(seq_id)) {
            ++cell_count;
            if (cell_range_begin == size) {
                cell_range_begin = i;
            }
        } else {
            if (cell_range_begin != size) {
                cell_ranges.emplace_back(cell_range_begin, i);
                cell_range_begin = size;
            }
        }
    }
    if (cell_range_begin != size) {
        cell_ranges.emplace_back(cell_range_begin, size);
    }

    // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
    uint32_t cell_count_check = 0;
    for (const auto & range : cell_ranges) {
        cell_count_check += range.second - range.first;
    }
    GGML_ASSERT(cell_count == cell_count_check);

    io.write(&cell_count, sizeof(cell_count));

    // The rows the states are in: a rolled back sequence's is in the plane of the position it kept.
    std::vector<std::pair<uint32_t, uint32_t>> data_ranges;
    for (const auto & range : cell_ranges) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            uint32_t plane = 0;
            if (n_rs_seq > 0) {
                const auto & cell = cells[i];
                bool first = true;
                for (const llama_seq_id seq : cell.seq_id) {
                    if (seq_id != -1 && seq != seq_id) { continue; }
                    const uint32_t idx = seq >= 0 && (size_t) seq < rs_idx.size() ? rs_idx[seq] : 0;
                    if (!first && idx != plane) {
                        GGML_ABORT("a recurrent state shared by sequences with different rollbacks");
                    }
                    plane = idx;
                    first = false;
                }
            }
            const uint32_t row = plane * size + i;
            if (!data_ranges.empty() && data_ranges.back().second == row) {
                data_ranges.back().second++;
            } else {
                data_ranges.emplace_back(row, row + 1);
            }
        }
    }

    state_write_meta(io, cell_ranges, seq_id);
    state_write_data(io, data_ranges);
}

void llama_memory_recurrent::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    GGML_UNUSED(flags);
    // the sequence's state (every sequence's for -1) becomes the one read
    keep_changed(seq_id, 0, std::numeric_limits<llama_pos>::max(), 0);

    uint32_t cell_count;
    io.read_to(&cell_count, sizeof(cell_count));

    bool res = true;
    bool capacity_error = false;
    std::string err_msg;

    try {
        res = res && state_read_meta(io, cell_count, seq_id);
        res = res && state_read_data(io, cell_count);
    } catch (const llama_state_capacity_error & err) {
        capacity_error = true;
        err_msg = err.what();
        res = false;
    } catch (const std::bad_alloc & err) {
        capacity_error = true;
        err_msg = err.what();
        res = false;
    } catch (const std::exception & err) {
        err_msg = err.what();
        capacity_error =
            std::strstr(err_msg.c_str(), "ErrorOutOfDeviceMemory") != nullptr ||
            std::strstr(err_msg.c_str(), "ErrorOutOfHostMemory") != nullptr ||
            std::strstr(err_msg.c_str(), "OutOfMemory") != nullptr ||
            std::strstr(err_msg.c_str(), "out of memory") != nullptr;
        res = false;
    } catch (...) {
        res = false;
    }

    if (!res) {
        if (!err_msg.empty()) {
            LLAMA_LOG_ERROR("%s: failed to restore recurrent state: %s\n", __func__, err_msg.c_str());
        }
        if (seq_id == -1) {
            clear(true);
        } else {
            seq_rm(seq_id, -1, -1);
        }
        if (capacity_error) {
            throw llama_state_capacity_error(err_msg.empty() ? "failed to restore recurrent state: out of memory" : err_msg);
        }
        throw std::runtime_error(err_msg.empty() ? "failed to restore kv cache" : "failed to restore kv cache: " + err_msg);
    }
    // a restored state is the state itself: nothing to roll back to
    for (uint32_t s = 0; s < size; ++s) {
        if (seq_id == -1 || (llama_seq_id) s == seq_id) {
            rs_idx[s] = 0;
        }
    }
    for (auto & cell : cells) {
        if (seq_id == -1 || cell.has_seq_id(seq_id)) { cell.rs_max = 0; }
    }
}

bool llama_memory_recurrent::alloc_keep() {
    if (!keep_bufs.empty()) {
        return true;
    }
    if (hparams.sizes_only()) {
        return false;
    }
    // Prepare one row per state on its original backend. Publish the rows together after their buffers are admitted.
    decltype(p_keep) p(p_l.size(), nullptr);
    decltype(h_keep) h(h_l.size(), nullptr);
    decltype(r_keep) r(r_l.size(), nullptr);
    decltype(s_keep) s(s_l.size(), nullptr);
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctxs;
    const auto ensure_ctx = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto & ctx = ctxs[buft];
        if (!ctx) {
            const size_t n_tensors = 3 * r_l.size() + h_l.size();
            ctx.reset(ggml_init({ n_tensors * ggml_tensor_overhead(), nullptr, true }));
        }
        return ctx.get();
    };
    const auto prepare = [&]() {
        p.assign(p_l.size(), nullptr);
        h.assign(h_l.size(), nullptr);
        r.assign(r_l.size(), nullptr);
        s.assign(s_l.size(), nullptr);
        for (size_t il = 0; il < r_l.size(); ++il) {
            if (!r_l[il] || !s_l[il]) {
                continue;
            }
            ggml_context * ctx = ensure_ctx(ggml_backend_buffer_get_type(r_l[il]->buffer));
            if (!ctx) {
                return false;
            }
            r[il] = ggml_new_tensor_2d(ctx, r_l[il]->type, hparams.n_embd_r(), 1);
            s[il] = ggml_new_tensor_2d(ctx, s_l[il]->type, hparams.n_embd_s(), 1);
            ggml_format_name(r[il], "cache_r_keep_l%zu", il);
            ggml_format_name(s[il], "cache_s_keep_l%zu", il);
            if (p_l[il] != nullptr) {
                ggml_context * pctx = ensure_ctx(ggml_backend_buffer_get_type(p_l[il]->buffer));
                if (!pctx) {
                    return false;
                }
                p[il] = ggml_new_tensor_2d(pctx, p_l[il]->type, hparams.ple_conv_state(), 1);
                ggml_format_name(p[il], "cache_ple_r_keep_l%zu", il);
            }
        }
        for (size_t il = 0; il < h_l.size(); ++il) {
            if (!h_l[il]) {
                continue;
            }
            ggml_context * ctx = ensure_ctx(ggml_backend_buffer_get_type(h_l[il]->buffer));
            if (!ctx) {
                return false;
            }
            h[il] = ggml_new_tensor_2d(ctx, h_l[il]->type, hparams.n_embd_h(), 1);
            ggml_format_name(h[il], "cache_mtp_h_keep_l%zu", il);
        }
        return true;
    };
    if (!prepare()) {
        return false;
    }

    const auto allocate = [&]() {
        // The admission callback can retry after releasing device memory. A failed ggml allocation may have
        // bound some tensors already, so each retry starts with fresh tensor descriptors.
        if (ctxs.empty() && !prepare()) {
            return false;
        }
        decltype(keep_bufs) bufs;
        for (auto & [buft, ctx] : ctxs) {
            ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
            if (!buf) {
                LLAMA_LOG_WARN("%s: no memory for a kept recurrent state on %s\n", __func__, ggml_backend_buft_name(buft));
                ctxs.clear();
                return false;
            }
            ggml_backend_buffer_clear(buf.get(), 0);
            LLAMA_LOG_INFO("%s: %10s kept state buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf.get()),
                    ggml_backend_buffer_get_size(buf.get())/1024.0/1024.0);
            bufs.emplace_back(std::move(ctx), std::move(buf));
        }
        p_keep = std::move(p);
        h_keep = std::move(h);
        r_keep = std::move(r);
        s_keep = std::move(s);
        keep_bufs = std::move(bufs);
        return true;
    };
    if (!commit) {
        return allocate();
    }
    size_t host = 0, device = 0;
    for (const auto & [buft, ctx] : ctxs) {
        (ggml_backend_buft_is_host(buft) ? host : device) += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
    }
    return commit(host, device, false, allocate);
}

// The one rule for the kept state, for every operation that changes a sequence: it is lost when the operation
// changes a token before its place or moves one there, and stays otherwise (see keep_request).
void llama_memory_recurrent::keep_changed(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos q0) {
    if (keep.seq_id < 0 || p0 >= p1 || (seq_id >= 0 && seq_id != keep.seq_id)) {
        return;
    }
    if (std::min(p0, q0) < keep.n_tokens) {
        keep = {};
    }
}

void llama_memory_recurrent::keep_moved(llama_pos from, llama_pos to) {
    if (keep.seq_id >= 0 && std::min(from, to) < keep.n_tokens) {
        keep = {};
    }
}

bool llama_memory_recurrent::state_can_keep_at() const {
    return keep_supported && !hparams.sizes_only();
}

bool llama_memory_recurrent::state_keep_at(llama_seq_id seq_id, llama_pos n_tokens) {
    if (!keep_supported || seq_id < 0 || (uint32_t) seq_id >= size || n_tokens <= 0 || !alloc_keep()) {
        return false;
    }
    keep = { seq_id, n_tokens, false };
    return true;
}

int64_t llama_memory_recurrent::keep_index(const llama_ubatch & ubatch) const {
    if (keep.seq_id < 0 || keep.kept || ubatch.n_seqs != 1 || ubatch.pos == nullptr || ubatch.n_seq_id == nullptr ||
            ubatch.n_seq_id[0] != 1 || ubatch.seq_id[0][0] != keep.seq_id) {
        return -1;
    }
    // the tokens before the place: whether they are the sequence's first n_tokens, at positions 0 .. n_tokens - 1,
    // is the hybrid memory's to check where the state is used (llama_memory_hybrid::prefix_at_indices)
    const int64_t i = int64_t(keep.n_tokens) - ubatch.pos[0];
    return i > 0 && i <= (int64_t) ubatch.n_seq_tokens ? i : -1;
}

bool llama_memory_recurrent::state_can_write_at(llama_seq_id seq_id, llama_pos n_tokens) const {
    if (seq_id < 0) {
        return false;
    }
    const llama_pos pos_max = seq_pos_max(seq_id);
    if (n_tokens == pos_max + 1) {
        return true;
    }
    return keep.kept && keep.seq_id == seq_id && keep.n_tokens == n_tokens && n_tokens <= pos_max;
}

void llama_memory_recurrent::state_write_at(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos n_tokens) const {
    if (!state_can_write_at(seq_id, n_tokens)) {
        throw std::runtime_error("the recurrent memory cannot save this earlier state of the sequence");
    }
    if (n_tokens == seq_pos_max(seq_id) + 1) {
        state_write(io, seq_id, flags);
        return;
    }
    // the sequence's one cell as state_write() writes it, with the kept state at its place
    const uint32_t  cell_count = 1;
    const llama_pos pos        = n_tokens - 1;
    const uint32_t  n_seq_id   = 0;
    io.write(&cell_count, sizeof(cell_count));
    io.write(&pos,        sizeof(pos));
    io.write(&n_seq_id,   sizeof(n_seq_id));
    state_write_data(io, { { 0, 1 } }, r_keep, p_keep, h_keep, s_keep);
}

void llama_memory_recurrent::state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id) const {
    for (const auto & range : cell_ranges) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            const auto & cell = cells[i];
            const llama_pos pos      = cell.pos;
            const uint32_t  n_seq_id = seq_id == -1 ? cell.seq_id.size() : 0;

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id) {
                for (auto seq_id : cell.seq_id) {
                    io.write(&seq_id, sizeof(seq_id));
                }
            }
        }
    }
}

void llama_memory_recurrent::state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges) const {
    state_write_data(io, cell_ranges, r_l, p_l, h_l, s_l);
}

// the rows of `r`, `p`, `h` and `s` in cell_ranges (those of *_l, or the kept state's)
void llama_memory_recurrent::state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges,
                                              const std::vector<ggml_tensor *> & r, const std::vector<ggml_tensor *> & p,
                                              const std::vector<ggml_tensor *> & h, const std::vector<ggml_tensor *> & s) const {
    const uint32_t s_trans = 0;
    const uint32_t s_trans_header = (s_trans ? 1u : 0u) | (n_mtp_states() << RECR_STATE_MTP_SHIFT);
    const uint32_t n_layer = hparams.n_layer;

    io.write(&s_trans_header, sizeof(s_trans_header));
    io.write(&n_layer,        sizeof(n_layer));

    // Iterate and write all the R tensors first, each row is a cell
    // Get whole range at a time
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
        if (r[il] == nullptr) continue;

        // Write R tensor type
        const int32_t r_type_i = (int32_t)r[il]->type;
        io.write(&r_type_i, sizeof(r_type_i));

        // Write row size of R tensor
        const uint64_t r_size_row = ggml_row_size(r[il]->type, hparams.n_embd_r());
        io.write(&r_size_row, sizeof(r_size_row));

        // Write each range of cells of r_size_row length
        for (const auto & range : cell_ranges) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * r_size_row;
            io.write_tensor(r[il], range.first * r_size_row, buf_size);
        }
        // PLE history accompanies the GDN row.
        if (p[il] != nullptr) {
            const uint64_t p_size_row = ggml_row_size(p[il]->type, hparams.ple_conv_state());
            io.write(&p_size_row, sizeof(p_size_row));

            for (const auto & range : cell_ranges) {
                const size_t range_size = range.second - range.first;
                io.write_tensor(p[il], range.first * p_size_row, range_size * p_size_row);
            }
        }

    }

    // the MTP head's hidden states
    for (const auto * h_t : h) {
        if (h_t == nullptr) continue;
        const uint64_t h_size_row = h_t->nb[1];
        io.write(&h_size_row, sizeof(h_size_row));
        for (const auto & range : cell_ranges) {
            io.write_tensor(h_t, range.first * h_size_row, (range.second - range.first) * h_size_row);
        }
    }

    if (!s_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s[il] == nullptr) continue;

            // Write S tensor type
            const int32_t s_type_i = (int32_t)s[il]->type;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write row size of S tensor
            const uint64_t s_size_row = ggml_row_size(s[il]->type, hparams.n_embd_s());
            io.write(&s_size_row, sizeof(s_size_row));

            // Write each range of S tensor rows
            for (const auto & range : cell_ranges) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * s_size_row;
                io.write_tensor(s[il], range.first * s_size_row, buf_size);
            }
        }
    } else {
        // When S tensor is transposed, we also need the element size and get the element ranges from each row
        const uint32_t mem_size = size;
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers (read_data will handle this by checking "r_l" and "s_l" for null)
            if (s[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s();

            // Write S tensor type
            const int32_t s_type_i = (int32_t)s[il]->type;
            io.write(&s_type_i, sizeof(s_type_i));

            // Write element size
            const uint32_t s_size_el = ggml_type_size(s[il]->type);
            io.write(&s_size_el, sizeof(s_size_el));

            // Write GQA embedding size
            io.write(&n_embd_s, sizeof(n_embd_s));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_s; ++j) {
                // Write each range of cells of s_size_el length
                for (const auto & range : cell_ranges) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * mem_size) * s_size_el;
                    const size_t buf_size = range_size * s_size_el;
                    io.write_tensor(s[il], src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_memory_recurrent::state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id) {
    if (dest_seq_id != -1) {
        // single sequence
        seq_rm(dest_seq_id, -1, -1);

        if (cell_count == 0) {
            return true;
        }

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read_to(&pos,      sizeof(pos));
            io.read_to(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 0) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            ubatch.pos[i] = pos;
        }
        ubatch.n_seq_id[0] = 1;
        ubatch.seq_id[0] = &dest_seq_id;

        if (!find_slot(ubatch)) {
            throw llama_state_capacity_error("not enough free recurrent cells for the saved sequence");
        }

        // DEBUG CHECK: kv.head should be our first cell, kv.head + cell_count - 1 should be our last cell (verify seq_id and pos values)
        // Assume that this is one contiguous block of cells
        GGML_ASSERT(head + cell_count <= size);
        GGML_ASSERT(cells[head].pos == ubatch.pos[0]);
        GGML_ASSERT(cells[head + cell_count - 1].pos == ubatch.pos[cell_count - 1]);
        GGML_ASSERT(cells[head].has_seq_id(dest_seq_id));
        GGML_ASSERT(cells[head + cell_count - 1].has_seq_id(dest_seq_id));
    } else {
        // whole KV cache restore

        if (cell_count > size) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        clear(true);

        for (uint32_t i = 0; i < cell_count; ++i) {
            auto & cell = cells[i];

            llama_pos pos;
            uint32_t  n_seq_id;

            io.read_to(&pos,      sizeof(pos));
            io.read_to(&n_seq_id, sizeof(n_seq_id));

            cell.pos = pos;

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read_to(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= this->n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, this->n_seq_max);
                    return false;
                }

                cell.seq_id.insert(seq_id);

                int32_t & tail = cells[seq_id].tail;
                if (tail != -1) {
                    LLAMA_LOG_ERROR("%s: duplicate tail for seq_id %d in cell %d and %d\n", __func__, seq_id, i, tail);
                    return false;
                }
                tail = i;
            }
        }

        head = 0;
        used = cell_count;
    }

    for (uint32_t i = 0; i < cell_count; ++i) {
        uint32_t cell_id = head + i;
        // make sure the recurrent states will keep their restored state
        cells[cell_id].src = cell_id;
    }

    return true;
}

bool llama_memory_recurrent::state_read_data(llama_io_read_i & io, uint32_t cell_count) {
    uint32_t s_trans_header;
    uint32_t n_layer;
    io.read_to(&s_trans_header, sizeof(s_trans_header));
    io.read_to(&n_layer,        sizeof(n_layer));

    if (n_layer != hparams.n_layer) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, hparams.n_layer);
        return false;
    }
    if (cell_count > size) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, size);
        return false;
    }
    const uint32_t s_trans     = s_trans_header & 1u;
    const uint32_t saved_n_mtp = s_trans_header >> RECR_STATE_MTP_SHIFT;
    if ((s_trans_header & 0xFEu) != 0 || false != (bool) s_trans) {
        LLAMA_LOG_ERROR("%s: incompatible s transposition\n", __func__);
        return false;
    }
    const uint32_t own_n_mtp = n_mtp_states();
    const bool     skip_mtp  = saved_n_mtp != own_n_mtp && can_skip_mtp_state(saved_n_mtp);
    if (saved_n_mtp != own_n_mtp && !skip_mtp) {
        LLAMA_LOG_ERROR("%s: mismatched MTP hidden state count (%u instead of %u)\n", __func__, saved_n_mtp, own_n_mtp);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (uint32_t il = 0; il < n_layer; ++il) {
        // skip null layers
        if (r_l[il] == nullptr) continue;

        // Read type of key
        int32_t r_type_i_ref;
        io.read_to(&r_type_i_ref, sizeof(r_type_i_ref));
        const int32_t r_type_i = (int32_t) r_l[il]->type;
        if (r_type_i != r_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched r type (%d != %d, layer %d)\n", __func__, r_type_i, r_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t r_size_row_ref;
        io.read_to(&r_size_row_ref, sizeof(r_size_row_ref));
        const size_t r_size_row = ggml_row_size(r_l[il]->type, hparams.n_embd_r());
        if (r_size_row != r_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched r row size (%zu != %zu, layer %d)\n", __func__, r_size_row, (size_t) r_size_row_ref, il);
            return false;
        }

        if (cell_count) {
            // Read and set the keys for the whole cell range
            ggml_backend_tensor_set(r_l[il], io.read(cell_count * r_size_row), head * r_size_row, cell_count * r_size_row);
        }
        if (p_l[il] != nullptr) {
            uint64_t p_size_row_ref;
            io.read_to(&p_size_row_ref, sizeof(p_size_row_ref));
            const size_t p_size_row = ggml_row_size(p_l[il]->type, hparams.ple_conv_state());
            if (p_size_row != p_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched ple row size (%zu != %zu, layer %d)\n", __func__, p_size_row, (size_t) p_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                ggml_backend_tensor_set(p_l[il], io.read(cell_count * p_size_row), head * p_size_row, cell_count * p_size_row);
            }
        }

    }

    if (skip_mtp) {
        const size_t h_size_row = ggml_row_size(GGML_TYPE_F32, hparams.n_embd_h());
        for (uint32_t i = 0; i < saved_n_mtp; ++i) {
            uint64_t h_size_row_ref;
            io.read_to(&h_size_row_ref, sizeof(h_size_row_ref));
            if (h_size_row != h_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched trailing MTP hidden state row size (%zu != %zu)\n", __func__, h_size_row, (size_t) h_size_row_ref);
                return false;
            }
            if (cell_count) {
                io.skip(size_t(cell_count) * h_size_row);
            }
        }
    } else {
        for (auto * h : h_l) {
            if (h == nullptr) continue;
            uint64_t h_size_row_ref;
            io.read_to(&h_size_row_ref, sizeof(h_size_row_ref));
            const size_t h_size_row = h->nb[1];
            if (h_size_row != h_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched MTP hidden state row size (%zu != %zu)\n", __func__, h_size_row, (size_t) h_size_row_ref);
                return false;
            }
            if (cell_count) {
                ggml_backend_tensor_set(h, io.read(cell_count * h_size_row), head * h_size_row, cell_count * h_size_row);
            }
        }
    }

    if (!s_trans) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            // Read type of value
            int32_t s_type_i_ref;
            io.read_to(&s_type_i_ref, sizeof(s_type_i_ref));
            const int32_t s_type_i = (int32_t)s_l[il]->type;

            if (s_type_i != s_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t s_size_row_ref;
            io.read_to(&s_size_row_ref, sizeof(s_size_row_ref));
            const size_t s_size_row = ggml_row_size(s_l[il]->type, hparams.n_embd_s());
            if (s_size_row != s_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s row size (%zu != %zu, layer %d)\n", __func__, s_size_row, (size_t) s_size_row_ref, il);
                return false;
            }

            if (cell_count) {
                // Read and set the values for the whole cell range
                ggml_backend_tensor_set(s_l[il], io.read(cell_count * s_size_row), head * s_size_row, cell_count * s_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (uint32_t il = 0; il < n_layer; ++il) {
            // skip null layers
            if (s_l[il] == nullptr) continue;

            const uint32_t n_embd_s = hparams.n_embd_s();

            // Read type of value
            int32_t s_type_i_ref;
            io.read_to(&s_type_i_ref, sizeof(s_type_i_ref));
            const int32_t s_type_i = (int32_t)s_l[il]->type;
            if (s_type_i != s_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s type (%d != %d, layer %d)\n", __func__, s_type_i, s_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t s_size_el_ref;
            io.read_to(&s_size_el_ref, sizeof(s_size_el_ref));
            const size_t s_size_el = ggml_type_size(s_l[il]->type);
            if (s_size_el != s_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s element size (%zu != %zu, layer %d)\n", __func__, s_size_el, (size_t) s_size_el_ref, il);
                return false;
            }

            // Read state embedding size
            uint32_t n_embd_s_ref;
            io.read_to(&n_embd_s_ref, sizeof(n_embd_s_ref));
            if (n_embd_s != n_embd_s_ref) {
                LLAMA_LOG_ERROR("%s: mismatched s embedding size (%u != %u, layer %d)\n", __func__, n_embd_s, n_embd_s_ref, il);
                return false;
            }

            if (cell_count) {
                // For each row in the transposed matrix, read the values for the whole cell range
                for (uint32_t j = 0; j < n_embd_s; ++j) {
                    const size_t dst_offset = (head + j * size) * s_size_el;
                    ggml_backend_tensor_set(s_l[il], io.read(cell_count * s_size_el), dst_offset, cell_count * s_size_el);
                }
            }
        }
    }

    return true;
}

//
// llama_memory_recurrent_context
//

llama_memory_recurrent_context::llama_memory_recurrent_context(llama_memory_status status) : status(status) {}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), is_full(true) {
}

llama_memory_recurrent_context::llama_memory_recurrent_context(
        llama_memory_recurrent * mem,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), mem(mem), ubatches(std::move(ubatches)) {}

llama_memory_recurrent_context::~llama_memory_recurrent_context() = default;

bool llama_memory_recurrent_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_recurrent_context::save_precompute() {
    if (ubatches.empty()) { return false; }
    precompute_undo = mem->save_metadata();
    return true;
}

bool llama_memory_recurrent_context::restore_precompute() noexcept {
    if (!precompute_undo) { return true; }
    mem->restore_metadata(*precompute_undo);
    precompute_undo.reset();
    return true;
}

void llama_memory_recurrent_context::discard_precompute() noexcept { precompute_undo.reset(); }

bool llama_memory_recurrent_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is an update
    if (ubatches.empty()) {
        // recurrent cache never performs updates
        assert(status == LLAMA_MEMORY_STATUS_NO_UPDATE);

        return true;
    }

    mem->find_slot(ubatches[i_next]);

    // the graph built for this ubatch keeps the requested state if the ubatch goes past its place
    keep_cur = mem->keep_index(ubatches[i_next]);
    if (keep_cur >= 0) {
        mem->keep.kept = true;
    }

    return true;
}

llama_memory_status llama_memory_recurrent_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_recurrent_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

uint32_t llama_memory_recurrent_context::get_n_rs() const {
    return is_full ? mem->size : mem->n;
}

uint32_t llama_memory_recurrent_context::get_head() const {
    return is_full ? 0 : mem->head;
}

int32_t llama_memory_recurrent_context::get_rs_z() const {
    return is_full ? 0 : mem->rs_z;
}

uint32_t llama_memory_recurrent_context::get_size() const {
    return mem->size;
}

int64_t llama_memory_recurrent_context::get_keep() const {
    return is_full ? -1 : keep_cur;
}

ggml_tensor * llama_memory_recurrent_context::get_p_keep(int32_t il) const {
    return mem->p_keep[il];
}

ggml_tensor * llama_memory_recurrent_context::get_h_keep(int32_t il) const {
    return mem->h_keep.at(il);
}

ggml_tensor * llama_memory_recurrent_context::get_r_keep(int32_t il) const {
    return mem->r_keep[il];
}

ggml_tensor * llama_memory_recurrent_context::get_s_keep(int32_t il) const {
    return mem->s_keep[il];
}

ggml_tensor * llama_memory_recurrent_context::get_r_l(int32_t il) const {
    return mem->r_l[il];
}

ggml_tensor * llama_memory_recurrent_context::get_s_l(int32_t il) const {
    return mem->s_l[il];
}

int32_t llama_memory_recurrent_context::s_copy(int i) const {
    return  mem->cells[i + mem->head].src0;
}

ggml_tensor * llama_memory_recurrent_context::get_p_l(int32_t il) const { return mem->p_l[il]; }
ggml_tensor * llama_memory_recurrent_context::get_h_l(int32_t il) const { return mem->h_l.at(il); }
