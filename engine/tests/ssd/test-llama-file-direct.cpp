#include "llama-mmap.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
    #define WIN32_LEAN_AND_MEAN
    #ifndef NOMINMAX
        #define NOMINMAX
    #endif
    #include <windows.h>
    #include <malloc.h>
    #include <process.h>
#else
    #include <fcntl.h>
    #include <sys/mman.h>
    #include <unistd.h>
#endif

static void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

struct aligned_buf {
    void * ptr = nullptr;
    size_t cap = 0;

    aligned_buf(size_t alignment, size_t bytes) {
        const size_t align = std::max<size_t>(alignment, 64);
        const size_t aligned_bytes = (bytes + align - 1) & ~(align - 1);
#if defined(_WIN32)
        ptr = _aligned_malloc(aligned_bytes, align);
        require(ptr != nullptr, "_aligned_malloc failed");
#else
        require(posix_memalign(&ptr, align, aligned_bytes) == 0 && ptr != nullptr, "posix_memalign failed");
#endif
        cap = aligned_bytes;
    }

    aligned_buf(const aligned_buf &) = delete;
    aligned_buf & operator=(const aligned_buf &) = delete;

    ~aligned_buf() {
        if (ptr) {
#if defined(_WIN32)
            _aligned_free(ptr);
#else
            free(ptr);
#endif
        }
    }
};

struct temp_fixture {
    std::string path;

    explicit temp_fixture(const std::vector<uint8_t> & data) {
        static std::atomic<uint64_t> counter{0};
        const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
#if defined(_WIN32)
        const unsigned long pid = static_cast<unsigned long>(_getpid());
        path = "test-llama-file-direct-" + std::to_string(pid) + "-" + std::to_string(seq) + ".bin";
        FILE * f = std::fopen(path.c_str(), "wb");
        require(f != nullptr, "failed to create temp fixture");
        require(std::fwrite(data.data(), 1, data.size(), f) == data.size(), "failed to write temp fixture");
        require(std::fflush(f) == 0, "failed to flush temp fixture");
        std::fclose(f);
#else
        const unsigned long pid = static_cast<unsigned long>(getpid());
        path = "test-llama-file-direct-" + std::to_string(pid) + "-" + std::to_string(seq) + ".bin";
        int fd = open(path.c_str(), O_CREAT | O_TRUNC | O_RDWR, 0600);
        require(fd >= 0, "failed to open temp fixture");
        size_t written = 0;
        while (written < data.size()) {
            const ssize_t r = write(fd, data.data() + written, data.size() - written);
            require(r > 0, "failed to write temp fixture");
            written += static_cast<size_t>(r);
        }
        require(fsync(fd) == 0, "failed to fsync temp fixture");
#if defined(__linux__)
        (void) posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
#endif
        close(fd);
#endif
    }

    ~temp_fixture() {
        if (!path.empty()) {
            std::remove(path.c_str());
        }
    }
};

int main() {
    try {
        // Intentionally non-block-aligned size (> 4 MiB) to exercise multi-window reads and unaligned EOF.
        constexpr size_t file_size = 4 * 1024 * 1024 + 1379;
        std::vector<uint8_t> expected(file_size);
        for (size_t i = 0; i < file_size; ++i) {
            expected[i] = static_cast<uint8_t>((i * 131 + (i >> 8) * 17 + (i >> 16) * 53 + 29) & 0xFF);
        }

        temp_fixture fixture(expected);
        llama_file file(fixture.path.c_str(), "rb", /*use_direct_io=*/ true);

        require(file.size() == file_size, "file size mismatch");
        const size_t align = file.read_alignment();
        require(align >= 1 && (align & (align - 1)) == 0, "alignment must be a power of two");

#if defined(_WIN32)
        require(file.has_direct_io(), "Windows direct I/O not active");
        require(align >= 4096, "Windows direct I/O alignment expected >= 4096");
        require(file.supports_concurrent_read(), "Windows direct I/O must support concurrent reads");
#elif defined(__APPLE__)
        require(file.has_direct_io(), "Darwin direct I/O not active");
        require(align == 1, "Darwin F_NOCACHE alignment expected == 1");
        require(file.supports_concurrent_read(), "Darwin direct I/O must support concurrent reads");
#elif defined(__linux__)
        if (file.has_direct_io()) {
            require(align >= 512, "Linux O_DIRECT alignment expected >= 512");
            require(file.supports_concurrent_read(), "Linux O_DIRECT must support concurrent reads");
        }
#endif

        // 1. Zero-length reads (including at EOF).
        {
            uint8_t sentinel = 0x5A;
            file.read_raw_at(&sentinel, 0, 0);
            file.read_raw_at(&sentinel, file_size, 0);
            require(sentinel == 0x5A, "zero-length read modified destination byte");
        }

        // 2. Aligned zero-copy direct read (aligned ptr, offset, len).
        {
            const size_t step = std::max<size_t>(align, 4096);
            const size_t len = 16 * step;
            aligned_buf dst(step, len + 2 * step);
            auto * bytes = static_cast<uint8_t *>(dst.ptr);
            std::memset(bytes, 0xCC, dst.cap);
            file.read_raw_at(bytes + step, 2 * step, len);
            require(std::memcmp(bytes + step, expected.data() + 2 * step, len) == 0, "aligned direct read mismatch");
            for (size_t i = 0; i < step; ++i) {
                require(bytes[i] == 0xCC, "aligned direct read overwrote leading guard");
                require(bytes[step + len + i] == 0xCC, "aligned direct read overwrote trailing guard");
            }
        }

        // 3. Unaligned destination, unaligned offset, boundary-straddling, and unaligned EOF spans.
        {
            aligned_buf scratch(std::max<size_t>(align, 4096), 64 * 1024);
            struct case_t {
                size_t offs;
                size_t len;
                size_t dst_misalign;
                bool use_scratch;
            };
            const std::vector<case_t> cases = {
                { 0, 1, 0, false },
                { 17, 100, 3, false },
                { 4090, 100, 5, true },
                { 4095, 1, 1, true },
                { 4095, 2, 7, false },
                { 4096, 8192, 13, true },
                { file_size - 1, 1, 2, true },
                { file_size - 1379, 1379, 0, false },
                { file_size - 5000, 5000, 11, true },
                { 3333, 256 * 1024 + 77, 9, true },
                { 0, file_size, 0, true },
            };
            for (const auto & c : cases) {
                const size_t guard = 64;
                std::vector<uint8_t> buf(guard + c.dst_misalign + c.len + guard, 0xA5);
                uint8_t * dst = buf.data() + guard + c.dst_misalign;
                file.read_raw_at(dst, c.offs, c.len,
                                 c.use_scratch ? scratch.ptr : nullptr,
                                 c.use_scratch ? scratch.cap : 0);
                require(std::memcmp(dst, expected.data() + c.offs, c.len) == 0, "unaligned read_raw_at mismatch");
                for (size_t i = 0; i < guard + c.dst_misalign; ++i) {
                    require(buf[i] == 0xA5, "unaligned read overwrote leading guard");
                }
                for (size_t i = 0; i < guard; ++i) {
                    require(dst[c.len + i] == 0xA5, "unaligned read overwrote trailing guard");
                }
            }
        }

        // 4. Alias safety: scratch == ptr must not corrupt output.
        {
            const size_t step = std::max<size_t>(align, 4096);
            aligned_buf aliased(step, 8 * step);
            std::memset(aliased.ptr, 0xEE, aliased.cap);
            const size_t len = 1379;
            file.read_raw_at(aliased.ptr, file_size - len, len, aliased.ptr, aliased.cap);
            require(std::memcmp(aliased.ptr, expected.data() + file_size - len, len) == 0, "scratch==ptr alias mismatch");
        }

        // 5. Sequential seek / tell / read_raw / read_raw_unsafe including aligned EOF tail.
        {
            file.seek(12345, SEEK_SET);
            require(file.tell() == 12345, "tell mismatch after SEEK_SET");
            std::vector<uint8_t> seq(9876, 0);
            file.read_raw(seq.data(), seq.size());
            require(std::memcmp(seq.data(), expected.data() + 12345, seq.size()) == 0, "sequential read_raw mismatch");
            require(file.tell() == 12345 + 9876, "tell mismatch after read_raw");

            const size_t mask = align - 1;
            const size_t tail_aligned_off = (file_size - 5000) & ~mask;
            const size_t tail_valid = file_size - tail_aligned_off;
            const size_t tail_aligned_len = (tail_valid + mask) & ~mask;
            aligned_buf tail_buf(std::max<size_t>(align, 4096), tail_aligned_len);
            std::memset(tail_buf.ptr, 0xFF, tail_aligned_len);
            file.seek(tail_aligned_off, SEEK_SET);
            file.read_raw_unsafe(tail_buf.ptr, tail_aligned_len);
            require(std::memcmp(tail_buf.ptr, expected.data() + tail_aligned_off, tail_valid) == 0,
                    "read_raw_unsafe EOF tail mismatch");
            for (size_t i = tail_valid; i < tail_aligned_len; ++i) {
                require(static_cast<const uint8_t *>(tail_buf.ptr)[i] == 0,
                        "read_raw_unsafe did not zero-pad past EOF");
            }
        }

        // 6. 4-thread concurrent stress over full file with mixed aligned/unaligned spans.
        {
            struct span_t {
                size_t offs;
                size_t len;
                bool use_scratch;
            };
            std::vector<span_t> spans;
            spans.push_back({ 0, 0, true });
            size_t cursor = 0;
            size_t step_idx = 0;
            while (cursor < file_size) {
                size_t raw_len = 0;
                if (step_idx % 4 == 0) {
                    raw_len = 64 * 1024; // aligned block size
                } else {
                    raw_len = ((step_idx % 7) + 1) * 16384 + (step_idx * 137 + 19) % 4093;
                }
                const size_t len = std::min(raw_len, file_size - cursor);
                spans.push_back({ cursor, len, (step_idx % 3) != 0 });
                cursor += len;
                ++step_idx;
            }
            require(spans.size() >= 32, "expected >= 32 spans for concurrent stress test");

            std::vector<uint8_t> got(file_size, 0x5A);
            if (file.supports_concurrent_read()) {
                std::atomic<size_t> next_span{0};
                std::mutex err_mutex;
                std::exception_ptr first_err;
                std::vector<std::thread> workers;
                for (size_t t = 0; t < 4; ++t) {
                    workers.emplace_back([&]() {
                        try {
                            aligned_buf scratch(std::max<size_t>(align, 4096), 256 * 1024);
                            while (true) {
                                const size_t idx = next_span.fetch_add(1, std::memory_order_relaxed);
                                if (idx >= spans.size()) {
                                    break;
                                }
                                const auto & s = spans[idx];
                                file.read_raw_at(
                                    got.data() + s.offs,
                                    s.offs,
                                    s.len,
                                    s.use_scratch ? scratch.ptr : nullptr,
                                    s.use_scratch ? scratch.cap : 0);
                            }
                        } catch (...) {
                            std::lock_guard<std::mutex> lock(err_mutex);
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
            } else {
                for (const auto & s : spans) {
                    file.read_raw_at(got.data() + s.offs, s.offs, s.len);
                }
            }
            require(std::memcmp(got.data(), expected.data(), file_size) == 0,
                    "4-thread concurrent read_raw_at bytes differ");
        }

        // 7. Out-of-bounds and integer-overflow error handling.
        {
            uint8_t byte = 0;
            const std::vector<std::pair<size_t, size_t>> bad_cases = {
                { file_size, 1 },
                { file_size + 16, 1 },
                { file_size - 10, 11 },
                { std::numeric_limits<size_t>::max() - 5, 10 },
            };
            for (const auto & bc : bad_cases) {
                bool threw = false;
                try {
                    file.read_raw_at(&byte, bc.first, bc.second);
                } catch (const std::runtime_error &) {
                    threw = true;
                }
                require(threw, "out-of-bounds read_raw_at did not throw");
            }
        }

#if defined(__linux__)
        // 8. On Linux O_DIRECT, verify zero pages of the fixture were populated into the page cache.
        // Use a raw fd + mmap (not buffered FILE*, whose fseek(SEEK_END) reads the trailing block).
        if (file.has_direct_io()) {
            const long page_long = sysconf(_SC_PAGESIZE);
            require(page_long > 0, "sysconf(_SC_PAGESIZE) failed");
            const size_t page = static_cast<size_t>(page_long);
            const int probe_fd = open(fixture.path.c_str(), O_RDONLY);
            require(probe_fd >= 0, "probe open failed");
            void * mapped = mmap(nullptr, file_size, PROT_READ, MAP_SHARED, probe_fd, 0);
            close(probe_fd);
            require(mapped != MAP_FAILED, "probe mmap failed");
            const size_t n_pages = (file_size + page - 1) / page;
            std::vector<unsigned char> residency(n_pages, 0);
            const int mc = mincore(mapped, file_size, residency.data());
            munmap(mapped, file_size);
            require(mc == 0, "mincore failed");
            size_t resident = 0;
            for (unsigned char b : residency) {
                if ((b & 1) != 0) {
                    ++resident;
                }
            }
            require(resident == 0, "Linux O_DIRECT concurrent read populated page cache");
        }
#endif

        std::printf("PASS llama_file direct concurrent read_raw_at (direct_io=%d align=%zu concurrent=%d)\n",
                    file.has_direct_io() ? 1 : 0, align, file.supports_concurrent_read() ? 1 : 0);
        return 0;
    } catch (const std::exception & err) {
        std::fprintf(stderr, "test-llama-file-direct: %s\n", err.what());
        return 1;
    }
}
