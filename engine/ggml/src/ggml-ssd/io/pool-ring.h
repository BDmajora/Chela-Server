// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "../settings/result.h"
#include "ring-types.h"
#include <cstdint>
#include <memory>
#include <vector>

namespace ssd { namespace io {
// linux_ring's interface over persistent reader threads doing positional reads.
// The macOS ring (it has no kernel async-read queue like io_uring) and a
// fallback on any OS. One owner thread; buffers are borrowed until drain.
class pool_ring {
public:
    static constexpr unsigned max_readers = 32;
    pool_ring() noexcept;
    ~pool_ring();
    pool_ring(const pool_ring &) = delete;
    pool_ring & operator=(const pool_ring &) = delete;
    [[nodiscard]] result<void> init(unsigned depth, bool fixed) noexcept;
    void close_ring() noexcept;
    [[nodiscard]] result<void> register_buffers(const std::vector<buffer_span> & buffers) noexcept;
    [[nodiscard]] result<void> unregister_buffers() noexcept;
    [[nodiscard]] result<void> queue(const read_range &, void *, uint64_t, bool) noexcept;
    [[nodiscard]] result<void> submit(unsigned count) noexcept;
    [[nodiscard]] result<bool> pop(completion &) noexcept;
    [[nodiscard]] result<void> wait() noexcept;
    [[nodiscard]] result<void> drain(void *, void (*)(void *, const completion &)) noexcept;
    uint64_t pending() const noexcept;
    uint64_t completed() const noexcept;
    bool read_fixed() const noexcept;
    bool buffers_registered() const noexcept;
    const char * backend_name() const noexcept;
private:
    struct impl;
    std::unique_ptr<impl> state_;
};
}} // namespace ssd::io
