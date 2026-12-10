// SPDX-License-Identifier: Apache-2.0
#include "expert-homes.h"
#include "llama-impl.h"
#include "llama-mmap.h"
#include "ggml-ssd/gpu/shared-memory.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <unordered_map>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {

struct aligned_bounce_buffer {
    void * ptr = nullptr;
    size_t cap = 0;

    aligned_bounce_buffer() = default;
    aligned_bounce_buffer(size_t align, size_t bytes) {
        if (bytes == 0) {
            return;
        }
        const size_t eff_align = std::max<size_t>(align, 64);
        const size_t aligned_bytes = (bytes + eff_align - 1) & ~(eff_align - 1);
#if defined(_WIN32)
        ptr = _aligned_malloc(aligned_bytes, eff_align);
        if (!ptr) {
            throw std::bad_alloc();
        }
#else
        if (posix_memalign(&ptr, eff_align, aligned_bytes) != 0 || !ptr) {
            throw std::bad_alloc();
        }
#endif
        cap = aligned_bytes;
    }

    aligned_bounce_buffer(const aligned_bounce_buffer &) = delete;
    aligned_bounce_buffer & operator=(const aligned_bounce_buffer &) = delete;

    ~aligned_bounce_buffer() {
        if (ptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            std::free(ptr);
#endif
        }
    }
};

struct load_span {
    uint32_t file_idx = 0;
    size_t file_offs = 0;
    ggml_tensor * tensor = nullptr;
    size_t tensor_offs = 0;
    void * host_accessible_dst = nullptr;
    size_t len = 0;
};

} // namespace

llama_expert_homes::~llama_expert_homes() {
    for (auto & l : layers_) {
        if (l.copy) {
            restore_layer_to_host(l);
            ggml_backend_buffer_free(l.copy);
            l.copy = nullptr;
        }
    }
    n_held_ = 0;
}

void llama_expert_homes::restore_layer_to_host(layer & l) noexcept {
    for (auto & m : l.matrices) {
        if (m.tensor) {
            m.tensor->buffer = m.host_buffer;
            m.tensor->data = m.host_data;
        }
    }
}

void llama_expert_homes::add_tensor(
        int il,
        ggml_backend_buffer_type_t preferred_buft,
        ggml_tensor * tensor,
        uint32_t file_idx,
        size_t file_offs) {
    if (il < 0 || !tensor) {
        return;
    }
    if (layers_.size() <= size_t(il)) {
        layers_.resize(size_t(il) + 1);
    }
    layer & l = layers_[size_t(il)];
    l.il = il;
    l.present = true;

    matrix m;
    m.tensor = tensor;
    m.host_buffer = tensor->buffer;
    m.host_data = tensor->data;
    m.preferred_buft = preferred_buft;
    m.file_idx = file_idx;
    m.file_offs = file_offs;
    l.matrices.push_back(m);
}

void llama_expert_homes::finish() {
    order_.clear();
    devices_.clear();
    total_layers_ = 0;
    total_bytes_ = 0;
    largest_layer_bytes_ = 0;

    for (size_t i = 0; i < layers_.size(); ++i) {
        layer & l = layers_[i];
        if (!l.present || l.matrices.empty()) {
            l.eligible = false;
            continue;
        }
        ++total_layers_;

        bool ok = true;
        ggml_backend_buffer_type_t layer_buft = nullptr;
        ggml_backend_dev_t layer_dev = nullptr;

        for (const auto & m : l.matrices) {
            if (!m.tensor || !m.host_buffer || !m.host_data || !ggml_backend_buffer_is_host(m.host_buffer)) {
                ok = false;
                break;
            }
            if (!m.preferred_buft || ggml_backend_buft_is_host(m.preferred_buft)) {
                ok = false;
                break;
            }
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(m.preferred_buft);
            if (!dev) {
                ok = false;
                break;
            }
            const auto dev_type = ggml_backend_dev_type(dev);
            if (dev_type != GGML_BACKEND_DEVICE_TYPE_GPU && dev_type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                ok = false;
                break;
            }
            if (!layer_buft) {
                layer_buft = m.preferred_buft;
                layer_dev = dev;
            } else if (m.preferred_buft != layer_buft || dev != layer_dev) {
                ok = false;
                break;
            }
        }

        if (!ok || !layer_buft || !layer_dev) {
            l.eligible = false;
            continue;
        }

        const size_t align = std::max<size_t>(1, ggml_backend_buft_get_alignment(layer_buft));
        size_t bytes = 0;
        for (const auto & m : l.matrices) {
            const size_t alloc_sz = ggml_backend_buft_get_alloc_size(layer_buft, m.tensor);
            bytes += GGML_PAD(alloc_sz, align);
        }
        if (bytes == 0) {
            l.eligible = false;
            continue;
        }

        l.eligible = true;
        l.dev = layer_dev;
        l.buft = layer_buft;
        l.unified = ssd::gpu::shares_host_memory(layer_dev);
        l.device_bytes = bytes;
        order_.push_back(i);
        total_bytes_ += bytes;
        largest_layer_bytes_ = std::max(largest_layer_bytes_, bytes);
        if (std::find(devices_.begin(), devices_.end(), layer_dev) == devices_.end()) {
            devices_.push_back(layer_dev);
        }
    }
}

size_t llama_expert_homes::total_bytes_on(ggml_backend_dev_t dev) const {
    size_t bytes = 0;
    for (size_t idx : order_) {
        const layer & l = layers_[idx];
        if (!dev || l.dev == dev) {
            bytes += l.device_bytes;
        }
    }
    return bytes;
}

size_t llama_expert_homes::held_bytes() const {
    size_t bytes = 0;
    for (size_t i = 0; i < n_held_; ++i) {
        bytes += layers_[order_[i]].device_bytes;
    }
    return bytes;
}

size_t llama_expert_homes::held_bytes_on(ggml_backend_dev_t dev) const {
    size_t bytes = 0;
    for (size_t i = 0; i < n_held_; ++i) {
        const layer & l = layers_[order_[i]];
        if (!dev || l.dev == dev) {
            bytes += l.device_bytes;
        }
    }
    return bytes;
}

size_t llama_expert_homes::held_unified_bytes() const {
    size_t bytes = 0;
    for (size_t i = 0; i < n_held_; ++i) {
        const layer & l = layers_[order_[i]];
        if (l.unified) {
            bytes += l.device_bytes;
        }
    }
    return bytes;
}

size_t llama_expert_homes::unheld_bytes_on(ggml_backend_dev_t dev) const {
    size_t bytes = 0;
    for (size_t i = n_held_; i < order_.size(); ++i) {
        const layer & l = layers_[order_[i]];
        if (!dev || l.dev == dev) {
            bytes += l.device_bytes;
        }
    }
    return bytes;
}

size_t llama_expert_homes::unheld_unified_bytes() const {
    size_t bytes = 0;
    for (size_t i = n_held_; i < order_.size(); ++i) {
        const layer & l = layers_[order_[i]];
        if (l.unified) {
            bytes += l.device_bytes;
        }
    }
    return bytes;
}

size_t llama_expert_homes::total_layers_before(int max_layer) const {
    if (max_layer <= 0) {
        return 0;
    }
    const size_t limit = std::min(layers_.size(), size_t(max_layer));
    size_t count = 0;
    for (size_t i = 0; i < limit; ++i) {
        if (layers_[i].present && !layers_[i].matrices.empty()) {
            ++count;
        }
    }
    return count;
}

size_t llama_expert_homes::eligible_layers_before(int max_layer) const {
    if (max_layer <= 0) {
        return 0;
    }
    size_t count = 0;
    for (size_t idx : order_) {
        if (idx < size_t(max_layer)) {
            ++count;
        }
    }
    return count;
}

size_t llama_expert_homes::held_layers_before(int max_layer) const {
    if (max_layer <= 0) {
        return 0;
    }
    size_t count = 0;
    for (size_t i = 0; i < n_held_; ++i) {
        if (order_[i] < size_t(max_layer)) {
            ++count;
        }
    }
    return count;
}

size_t llama_expert_homes::unheld_bytes_before_on(int max_layer, ggml_backend_dev_t dev) const {
    if (max_layer <= 0) {
        return 0;
    }
    size_t bytes = 0;
    for (size_t i = n_held_; i < order_.size(); ++i) {
        const size_t idx = order_[i];
        if (idx >= size_t(max_layer)) {
            continue;
        }
        const layer & l = layers_[idx];
        if (!dev || l.dev == dev) {
            bytes += l.device_bytes;
        }
    }
    return bytes;
}

size_t llama_expert_homes::next_bytes() const {
    return n_held_ < order_.size() ? layers_[order_[n_held_]].device_bytes : 0;
}

ggml_backend_dev_t llama_expert_homes::next_device() const {
    return n_held_ < order_.size() ? layers_[order_[n_held_]].dev : nullptr;
}

size_t llama_expert_homes::order_layer_bytes(size_t order_idx) const {
    return order_idx < order_.size() ? layers_[order_[order_idx]].device_bytes : 0;
}

ggml_backend_dev_t llama_expert_homes::order_layer_dev(size_t order_idx) const {
    return order_idx < order_.size() ? layers_[order_[order_idx]].dev : nullptr;
}

int llama_expert_homes::order_layer_id(size_t order_idx) const {
    return order_idx < order_.size() ? layers_[order_[order_idx]].il : -1;
}

size_t llama_expert_homes::plan_hold(
        const std::map<ggml_backend_dev_t, size_t> & dev_budget,
        size_t total_budget,
        size_t max_layers,
        size_t * planned_unified_bytes) const {
    const size_t limit = std::min(order_.size(), max_layers);
    size_t planned = n_held_;
    size_t used_total = 0;
    size_t used_unified = 0;
    std::map<ggml_backend_dev_t, size_t> used_dev;

    while (planned < limit) {
        const layer & l = layers_[order_[planned]];
        const auto it = dev_budget.find(l.dev);
        const size_t avail_dev = it != dev_budget.end() ? it->second : 0;
        if (l.device_bytes > total_budget - used_total) {
            break;
        }
        if (l.device_bytes > avail_dev - used_dev[l.dev]) {
            break;
        }
        used_total += l.device_bytes;
        used_dev[l.dev] += l.device_bytes;
        if (l.unified) {
            used_unified += l.device_bytes;
        }
        ++planned;
    }
    if (planned_unified_bytes) {
        *planned_unified_bytes = used_unified;
    }
    return planned;
}

size_t llama_expert_homes::hold_to(size_t target_held) {
    target_held = std::min(target_held, order_.size());
    if (target_held <= n_held_) {
        return 0;
    }

    const auto t_start = std::chrono::steady_clock::now();
    const size_t first_new = n_held_;
    size_t allocated_end = first_new;

    struct staged_layer {
        size_t order_idx = 0;
        ggml_backend_buffer_t copy = nullptr;
    };
    std::vector<staged_layer> staged;
    staged.reserve(target_held - first_new);

    auto rollback_staged = [&]() noexcept {
        for (auto & s : staged) {
            layer & l = layers_[order_[s.order_idx]];
            restore_layer_to_host(l);
            if (s.copy) {
                ggml_backend_buffer_free(s.copy);
                s.copy = nullptr;
            }
        }
        staged.clear();
    };

    // Phase 1: allocate per-layer GPU buffers and initialize tensor placements.
    for (size_t i = first_new; i < target_held; ++i) {
        layer & l = layers_[order_[i]];
        ggml_backend_buffer_t copy = ggml_backend_buft_alloc_buffer(l.buft, l.device_bytes);
        if (!copy) {
            break;
        }
        ggml_backend_buffer_set_usage(copy, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        const size_t align = std::max<size_t>(1, ggml_backend_buft_get_alignment(l.buft));
        char * base = static_cast<char *>(ggml_backend_buffer_get_base(copy));
        size_t offset = 0;
        bool placed = true;
        for (auto & m : l.matrices) {
            ggml_tensor * t = m.tensor;
            t->buffer = copy;
            t->data = base + offset;
            if (ggml_backend_buffer_init_tensor(copy, t) != GGML_STATUS_SUCCESS) {
                placed = false;
                break;
            }
            offset += GGML_PAD(ggml_backend_buft_get_alloc_size(l.buft, t), align);
        }
        if (!placed) {
            restore_layer_to_host(l);
            ggml_backend_buffer_free(copy);
            break;
        }
        staged.push_back({ i, copy });
        allocated_end = i + 1;
    }

    if (staged.empty()) {
        return 0;
    }

    // Phase 2: populate weights. Prefer direct I/O from the backing GGUF files to avoid polluting
    // the OS page cache and achieve full NVMe throughput; fall back to host_data copy otherwise.
    bool can_use_files = !files_.empty();
    std::unordered_map<uint32_t, std::unique_ptr<llama_file>> direct_files;
    if (can_use_files) {
        for (const auto & s : staged) {
            const layer & l = layers_[order_[s.order_idx]];
            for (const auto & m : l.matrices) {
                if (m.file_idx >= files_.size()) {
                    can_use_files = false;
                    break;
                }
            }
            if (!can_use_files) {
                break;
            }
        }
    }

    bool all_direct = false;
    bool all_concurrent = false;
    size_t max_align = 1;
    if (can_use_files) {
        all_direct = true;
        all_concurrent = true;
        try {
            for (const auto & s : staged) {
                const layer & l = layers_[order_[s.order_idx]];
                for (const auto & m : l.matrices) {
                    if (direct_files.count(m.file_idx)) {
                        continue;
                    }
                    auto f = std::make_unique<llama_file>(files_[m.file_idx].c_str(), "rb", /*use_direct_io=*/true);
                    if (!f->has_direct_io()) {
                        all_direct = false;
                        break;
                    }
                    max_align = std::max(max_align, f->read_alignment());
                    if (!f->supports_concurrent_read()) {
                        all_concurrent = false;
                    }
                    direct_files.emplace(m.file_idx, std::move(f));
                }
                if (!all_direct) {
                    break;
                }
            }
        } catch (const std::exception &) {
            all_direct = false;
            direct_files.clear();
        }
        if (!all_direct) {
            direct_files.clear();
        }
    }

    try {
        if (all_direct) {
            constexpr size_t chunk_unaligned = 16ULL << 20;
            constexpr size_t chunk_aligned   =  8ULL << 20;
            const size_t chunk_cap = max_align == 1 ? chunk_unaligned : chunk_aligned;

            std::vector<load_span> direct_host_spans;
            std::vector<load_span> discrete_spans;

            for (const auto & s : staged) {
                const layer & l = layers_[order_[s.order_idx]];
                const bool host_accessible = ggml_backend_buffer_is_host_accessible(s.copy);
                for (const auto & m : l.matrices) {
                    const size_t nbytes = ggml_nbytes(m.tensor);
                    for (size_t off = 0; off < nbytes; off += chunk_cap) {
                        const size_t chunk = std::min(nbytes - off, chunk_cap);
                        load_span sp;
                        sp.file_idx = m.file_idx;
                        sp.file_offs = m.file_offs + off;
                        sp.tensor = m.tensor;
                        sp.tensor_offs = off;
                        sp.len = chunk;
                        if (host_accessible && m.tensor->view_src == nullptr && m.tensor->data != nullptr) {
                            sp.host_accessible_dst = static_cast<uint8_t *>(m.tensor->data) + off;
                            direct_host_spans.push_back(sp);
                        } else {
                            discrete_spans.push_back(sp);
                        }
                    }
                }
            }

            auto span_order = [](const load_span & a, const load_span & b) {
                if (a.file_idx != b.file_idx) {
                    return a.file_idx < b.file_idx;
                }
                return a.file_offs < b.file_offs;
            };

            // 2a. Host-accessible device buffers (Metal UMA, Vulkan UMA/host-visible):
            // parallel zero-copy direct reads straight into GPU buffer memory.
            if (!direct_host_spans.empty()) {
                std::sort(direct_host_spans.begin(), direct_host_spans.end(), span_order);
                const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
                const size_t n_workers = all_concurrent
                    ? std::min<size_t>({ size_t(4), hw, direct_host_spans.size() })
                    : size_t(1);

                if (n_workers <= 1) {
                    aligned_bounce_buffer scratch(max_align > 1 ? max_align : 0,
                        max_align > 1 ? chunk_cap + 2 * max_align : 0);
                    for (const auto & sp : direct_host_spans) {
                        direct_files.at(sp.file_idx)->read_raw_at(
                            sp.host_accessible_dst, sp.file_offs, sp.len, scratch.ptr, scratch.cap);
                    }
                } else {
                    std::atomic<size_t> next{0};
                    std::atomic<bool> failed{false};
                    std::mutex err_mu;
                    std::exception_ptr first_err;
                    std::vector<std::thread> workers;
                    workers.reserve(n_workers);

                    for (size_t w = 0; w < n_workers; ++w) {
                        workers.emplace_back([&]() {
                            try {
                                aligned_bounce_buffer scratch(max_align > 1 ? max_align : 0,
                                    max_align > 1 ? chunk_cap + 2 * max_align : 0);
                                while (!failed.load(std::memory_order_relaxed)) {
                                    const size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                                    if (idx >= direct_host_spans.size()) {
                                        break;
                                    }
                                    const auto & sp = direct_host_spans[idx];
                                    direct_files.at(sp.file_idx)->read_raw_at(
                                        sp.host_accessible_dst, sp.file_offs, sp.len, scratch.ptr, scratch.cap);
                                }
                            } catch (...) {
                                failed.store(true, std::memory_order_relaxed);
                                std::lock_guard<std::mutex> lock(err_mu);
                                if (!first_err) {
                                    first_err = std::current_exception();
                                }
                            }
                        });
                    }
                    for (auto & t : workers) {
                        t.join();
                    }
                    if (first_err) {
                        std::rethrow_exception(first_err);
                    }
                }
            }

            // 2b. Discrete GPU buffers: parallel direct-I/O producer ring feeding ggml_backend_tensor_set.
            if (!discrete_spans.empty()) {
                std::sort(discrete_spans.begin(), discrete_spans.end(), span_order);
                constexpr size_t n_slots = 4;
                const size_t slot_align = std::max<size_t>(max_align, 4096);
                const size_t slot_bytes = chunk_cap + 2 * slot_align;

                const size_t hw = std::max<size_t>(1, std::thread::hardware_concurrency());
                const size_t n_readers = all_concurrent
                    ? std::min<size_t>({ size_t(2), hw, discrete_spans.size() })
                    : size_t(1);

                if (n_readers <= 1 || discrete_spans.size() == 1) {
                    aligned_bounce_buffer data_buf(slot_align, chunk_cap);
                    aligned_bounce_buffer io_scratch(max_align > 1 ? max_align : 0,
                        max_align > 1 ? slot_bytes : 0);
                    for (const auto & sp : discrete_spans) {
                        direct_files.at(sp.file_idx)->read_raw_at(
                            data_buf.ptr, sp.file_offs, sp.len, io_scratch.ptr, io_scratch.cap);
                        ggml_backend_tensor_set(sp.tensor, data_buf.ptr, sp.tensor_offs, sp.len);
                    }
                } else {
                    struct slot {
                        aligned_bounce_buffer data;
                        size_t span_idx = 0;
                        bool ready = false;
                        bool busy = false;
                        slot(size_t align, size_t bytes) : data(align, bytes) {}
                    };
                    std::vector<std::unique_ptr<slot>> ring;
                    ring.reserve(n_slots);
                    for (size_t i = 0; i < n_slots; ++i) {
                        ring.push_back(std::make_unique<slot>(slot_align, chunk_cap));
                    }

                    std::mutex mu;
                    std::condition_variable cv;
                    size_t next_read = 0;
                    size_t uploaded = 0;
                    bool stop = false;
                    std::exception_ptr first_err;

                    std::vector<std::thread> readers;
                    readers.reserve(n_readers);
                    for (size_t r = 0; r < n_readers; ++r) {
                        readers.emplace_back([&]() {
                            try {
                                aligned_bounce_buffer io_scratch(max_align > 1 ? max_align : 0,
                                    max_align > 1 ? slot_bytes : 0);
                                for (;;) {
                                    size_t slot_id = n_slots;
                                    size_t span_id = 0;
                                    {
                                        std::unique_lock<std::mutex> lock(mu);
                                        cv.wait(lock, [&]() {
                                            if (stop || next_read >= discrete_spans.size()) {
                                                return true;
                                            }
                                            for (size_t s = 0; s < n_slots; ++s) {
                                                if (!ring[s]->busy && !ring[s]->ready) {
                                                    return true;
                                                }
                                            }
                                            return false;
                                        });
                                        if (stop || next_read >= discrete_spans.size()) {
                                            break;
                                        }
                                        for (size_t s = 0; s < n_slots; ++s) {
                                            if (!ring[s]->busy && !ring[s]->ready) {
                                                slot_id = s;
                                                break;
                                            }
                                        }
                                        span_id = next_read++;
                                        ring[slot_id]->busy = true;
                                        ring[slot_id]->span_idx = span_id;
                                    }
                                    const auto & sp = discrete_spans[span_id];
                                    direct_files.at(sp.file_idx)->read_raw_at(
                                        ring[slot_id]->data.ptr, sp.file_offs, sp.len,
                                        io_scratch.ptr, io_scratch.cap);
                                    {
                                        std::lock_guard<std::mutex> lock(mu);
                                        ring[slot_id]->busy = false;
                                        ring[slot_id]->ready = true;
                                    }
                                    cv.notify_all();
                                }
                            } catch (...) {
                                std::lock_guard<std::mutex> lock(mu);
                                if (!first_err) {
                                    first_err = std::current_exception();
                                }
                                stop = true;
                                cv.notify_all();
                            }
                        });
                    }

                    try {
                        while (uploaded < discrete_spans.size()) {
                            size_t slot_id = n_slots;
                            size_t span_id = 0;
                            {
                                std::unique_lock<std::mutex> lock(mu);
                                cv.wait(lock, [&]() {
                                    if (stop) {
                                        return true;
                                    }
                                    for (size_t s = 0; s < n_slots; ++s) {
                                        if (ring[s]->ready) {
                                            return true;
                                        }
                                    }
                                    return false;
                                });
                                if (stop) {
                                    break;
                                }
                                for (size_t s = 0; s < n_slots; ++s) {
                                    if (ring[s]->ready) {
                                        slot_id = s;
                                        span_id = ring[s]->span_idx;
                                        break;
                                    }
                                }
                            }
                            const auto & sp = discrete_spans[span_id];
                            ggml_backend_tensor_set(sp.tensor, ring[slot_id]->data.ptr, sp.tensor_offs, sp.len);
                            {
                                std::lock_guard<std::mutex> lock(mu);
                                ring[slot_id]->ready = false;
                                ++uploaded;
                            }
                            cv.notify_all();
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lock(mu);
                        if (!first_err) {
                            first_err = std::current_exception();
                        }
                        stop = true;
                        cv.notify_all();
                    }

                    for (auto & t : readers) {
                        t.join();
                    }
                    if (first_err) {
                        std::rethrow_exception(first_err);
                    }
                }
            }
        } else {
            // Fallback: copy from host buffer (virtual/in-memory models or filesystems without direct I/O).
            for (const auto & s : staged) {
                const layer & l = layers_[order_[s.order_idx]];
                for (const auto & m : l.matrices) {
                    ggml_backend_tensor_set(m.tensor, m.host_data, 0, ggml_nbytes(m.tensor));
                }
            }
        }
    } catch (...) {
        rollback_staged();
        throw;
    }

    // Phase 3: commit staged layers and drop any residual mmap pages.
    size_t newly_held = 0;
    for (const auto & s : staged) {
        layer & l = layers_[order_[s.order_idx]];
        l.copy = s.copy;
        newly_held += l.device_bytes;
        if (drop_pages_) {
            for (const auto & m : l.matrices) {
                drop_pages_(m.host_data, ggml_nbytes(m.tensor));
            }
        }
    }
    n_held_ = allocated_end;
    ++generation_;

    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_start).count();
    LLAMA_LOG_INFO("%s: held %zu/%zu routed expert layers (+%zu layers, %.2f GiB in %.1f ms, %.2f GiB/s, %s)\n",
        __func__, n_held_, total_layers_, staged.size(),
        newly_held / 1073741824.0, elapsed_ms,
        elapsed_ms > 0.0 ? (newly_held / 1073741824.0) / (elapsed_ms / 1000.0) : 0.0,
        all_direct ? "direct I/O" : "host copy");

    return newly_held;
}

size_t llama_expert_homes::give_back(ggml_backend_dev_t dev, size_t bytes, bool unified_only) {
    if (bytes == 0 || n_held_ == 0) {
        return 0;
    }

    // Peel from the tail of the held prefix so the remaining held layers always form a
    // contiguous prefix [0 .. n_held_ - 1] with zero interior splits.
    size_t matched_freed = 0;
    size_t total_freed = 0;
    size_t evicted = 0;
    while (n_held_ > 0 && matched_freed < bytes) {
        // Check whether any remaining held layer matches the filter before evicting non-matching tail layers.
        if (dev || unified_only) {
            bool any_matching = false;
            for (size_t i = n_held_; i > 0; --i) {
                const layer & cand = layers_[order_[i - 1]];
                if ((!dev || cand.dev == dev) && (!unified_only || cand.unified)) {
                    any_matching = true;
                    break;
                }
            }
            if (!any_matching) {
                break;
            }
        }

        layer & l = layers_[order_[n_held_ - 1]];
        const size_t sz = l.device_bytes;
        const bool matches = (!dev || l.dev == dev) && (!unified_only || l.unified);

        restore_layer_to_host(l);
        if (l.copy) {
            ggml_backend_buffer_free(l.copy);
            l.copy = nullptr;
        }
        --n_held_;
        ++evicted;
        total_freed += sz;
        if (matches) {
            matched_freed += sz;
        }
    }

    if (evicted > 0) {
        ++generation_;
        LLAMA_LOG_INFO("%s: evicted %zu routed expert layers (%.2f GiB freed, %zu/%zu layers still held)\n",
            __func__, evicted, total_freed / 1073741824.0, n_held_, total_layers_);
    }
    return total_freed;
}
