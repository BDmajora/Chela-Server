#include "llama-mmap.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

static void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static std::vector<uint8_t> page_residency(const void * base, size_t bytes, size_t page) {
    const size_t n_pages = (bytes + page - 1) / page;
    std::vector<uint8_t> pages(n_pages, 0);
#if defined(__APPLE__)
    require(mincore(reinterpret_cast<caddr_t>(const_cast<void *>(base)), bytes,
                    reinterpret_cast<char *>(pages.data())) == 0, "mincore failed");
#else
    require(mincore(const_cast<void *>(base), bytes, pages.data()) == 0, "mincore failed");
#endif
    return pages;
}

static bool page_is_resident(uint8_t state) {
#if defined(__APPLE__)
    return (state & MINCORE_INCORE) != 0;
#else
    return (state & 1u) != 0;
#endif
}

struct temporary_file {
    char path[64] = "/tmp/llama-mmap-dontneed-XXXXXX";
    int fd = -1;

    temporary_file() {
        fd = mkstemp(path);
        require(fd >= 0, "mkstemp failed");
    }

    ~temporary_file() {
        if (fd >= 0) {
            close(fd);
        }
        unlink(path);
    }
};

int main() {
    try {
        const long page_size_long = sysconf(_SC_PAGESIZE);
        require(page_size_long > 0, "sysconf(_SC_PAGESIZE) failed");
        const size_t page = size_t(page_size_long);
        std::vector<uint8_t> expected(5 * page);
        for (size_t i = 0; i < expected.size(); ++i) {
            expected[i] = uint8_t(i % 251);
        }
        temporary_file fixture;
        require(write(fixture.fd, expected.data(), expected.size()) == ssize_t(expected.size()), "fixture write failed");
        require(fsync(fixture.fd) == 0, "fixture fsync failed");
        llama_file file(fixture.path, "rb");
        llama_mmap mapping(&file, 0, false);
        const auto * base = static_cast<const uint8_t *>(mapping.addr());
        require(std::memcmp(base, expected.data(), expected.size()) == 0, "initial mapped data differs");
        {
            const auto before = page_residency(base, expected.size(), page);
            for (size_t i = 0; i < 5; ++i) {
                require(page_is_resident(before[i]), "expected touched fixture page to be resident");
            }
        }

        size_t advised = 0;
        require(mapping.dontneed_fragment(page + 17, 4 * page - 19, &advised), "dontneed_fragment failed");
        require(advised == page, "advice included a partial boundary page");
        require(mapping.addr() == base, "advice changed the mapping address");
        // On Linux 6.x, ext4/xfs page cache may pack a small sequential write into a large folio
        // (up to 2 MiB), so a single 4 KiB dontneed_fragment inside an otherwise-mapped folio
        // unmaps PTEs but cannot evict the shared folio until all pages of that folio are dropped.
        // Darwin UBC always uses single 16 KiB pages, so page 2 is evicted immediately.
        {
            const auto after = page_residency(base, expected.size(), page);
            require(page_is_resident(after[0]), "prefix page 0 evicted");
            require(page_is_resident(after[1]), "boundary page 1 evicted");
#if defined(__APPLE__)
            require(!page_is_resident(after[2]), "advised whole page 2 remained resident in UBC");
#endif
            require(page_is_resident(after[3]), "boundary page 3 evicted");
            require(page_is_resident(after[4]), "suffix page 4 evicted");
        }
        require(std::memcmp(base, expected.data(), expected.size()) == 0, "advice changed mapped data or boundary pages");
        advised = 1;
        require(mapping.dontneed_fragment(17, page - 19, &advised), "empty whole-page range failed");
        require(advised == 0, "partial-page range reported advice");

        // Unmapped range must fail dontneed_fragment (and on Darwin msync must report ENOMEM).
        mapping.unmap_fragment(2 * page, 3 * page);
        errno = 0;
        require(!mapping.dontneed_fragment(2 * page, 3 * page), "unmapped advice falsely reported success");
#if defined(__APPLE__)
        require(errno == ENOMEM, "unmapped advice did not report ENOMEM");
#endif
        require(std::memcmp(base, expected.data(), 2 * page) == 0, "prefix mapping changed");
        require(std::memcmp(base + 3 * page, expected.data() + 3 * page, 2 * page) == 0, "suffix mapping changed");

        // Verify PLE warming contract on both Linux and Darwin:
        // buffered pread on a separate fd populates the OS page cache visible via mincore() on a
        // MAP_SHARED + POSIX_MADV_RANDOM mapping, and dontneed_fragment() evicts those pages cleanly.
        // Use 2 MiB-aligned blocks so Linux 6.x large page-cache folios (up to PMD size) evict cleanly.
        {
            const size_t block = std::max<size_t>(2ull << 20, page);
            const size_t total = 3 * block; // 6 MiB: [0..2M) cold prefix, [2M..4M) kept, [4M..6M) tail-peeled
            const size_t n_pages = total / page;
            const size_t block_pages = block / page;
            std::vector<uint8_t> ple_expected(total);
            for (size_t i = 0; i < ple_expected.size(); ++i) {
                ple_expected[i] = uint8_t((i * 37 + 11) % 251);
            }
            temporary_file ple_fixture;
            size_t written = 0;
            while (written < ple_expected.size()) {
                const ssize_t n = write(ple_fixture.fd, ple_expected.data() + written,
                                        ple_expected.size() - written);
                require(n > 0, "PLE fixture write failed");
                written += size_t(n);
            }
            require(fsync(ple_fixture.fd) == 0, "PLE fixture fsync failed");

            llama_file ple_file(ple_fixture.path, "rb", false);
            llama_mmap ple_map(&ple_file, 0, false);
            size_t random_advised = 0;
            require(ple_map.advise_random_fragment(0, ple_expected.size(), &random_advised),
                    "advise_random_fragment failed on PLE fixture");
            require(random_advised == ple_expected.size(), "advise_random_fragment covered unexpected length");

            // Drop pages cached from fixture write and verify cold starting state.
            size_t dropped = 0;
            require(ple_map.dontneed_fragment(0, ple_expected.size(), &dropped) && dropped == ple_expected.size(),
                    "initial PLE fixture drop failed");
            {
                const auto cold = page_residency(ple_map.addr(), ple_expected.size(), page);
                for (size_t i = 0; i < n_pages; ++i) {
                    require(!page_is_resident(cold[i]), "initial cold PLE page remained resident");
                }
            }

            // Warm [2 MiB, 6 MiB) via a separate buffered fd pread (without touching ple_map.addr()).
            const int warm_fd = open(ple_fixture.path, O_RDONLY);
            require(warm_fd >= 0, "open buffered fd for PLE warm failed");
#if defined(__linux__)
            (void) posix_fadvise(warm_fd, off_t(block), off_t(2 * block), POSIX_FADV_SEQUENTIAL);
#endif
            std::vector<uint8_t> scratch(2 * block);
            size_t got_bytes = 0;
            while (got_bytes < scratch.size()) {
                const ssize_t n = pread(warm_fd, scratch.data() + got_bytes,
                                        scratch.size() - got_bytes, off_t(block + got_bytes));
                require(n > 0, "buffered pread for PLE warm failed");
                got_bytes += size_t(n);
            }
            close(warm_fd);
            require(std::memcmp(scratch.data(), ple_expected.data() + block, scratch.size()) == 0,
                    "buffered pread bytes differ");

            // Confirm pages in [2 MiB, 6 MiB) are now resident via mincore() on the MAP_SHARED mapping.
            {
                const auto warm = page_residency(ple_map.addr(), ple_expected.size(), page);
                for (size_t i = block_pages; i < 3 * block_pages; ++i) {
                    require(page_is_resident(warm[i]), "buffered pread page was not resident in mincore()");
                }
            }

            // Peel tail slice [4 MiB, 6 MiB) via dontneed_fragment: tail must evict to 0 while [2 MiB, 4 MiB) stays resident.
            dropped = 0;
            require(ple_map.dontneed_fragment(2 * block, 3 * block, &dropped) && dropped == block,
                    "tail PLE dontneed_fragment failed");
            {
                const auto trimmed = page_residency(ple_map.addr(), ple_expected.size(), page);
                for (size_t i = block_pages; i < 2 * block_pages; ++i) {
                    require(page_is_resident(trimmed[i]), "untrimmed prefix PLE page was evicted");
                }
                for (size_t i = 2 * block_pages; i < 3 * block_pages; ++i) {
                    require(!page_is_resident(trimmed[i]), "reclaimed tail PLE page remained resident");
                }
            }

            // Drop remaining warmed prefix [2 MiB, 4 MiB) and verify all warmed pages are evicted.
            dropped = 0;
            require(ple_map.dontneed_fragment(block, 2 * block, &dropped) && dropped == block,
                    "remaining PLE dontneed_fragment failed");
            {
                const auto empty = page_residency(ple_map.addr(), ple_expected.size(), page);
                for (size_t i = block_pages; i < 3 * block_pages; ++i) {
                    require(!page_is_resident(empty[i]), "dropped PLE page remained resident");
                }
            }
            require(std::memcmp(ple_map.addr(), ple_expected.data(), ple_expected.size()) == 0,
                    "mapped PLE data changed after eviction");
        }

#if defined(__APPLE__)
        // Verify llama_file direct I/O (F_NOCACHE) reads unaligned spans accurately without populating UBC.
        {
            temporary_file direct_fixture;
            require(fcntl(direct_fixture.fd, F_NOCACHE, 1) == 0, "F_NOCACHE on fixture write failed");
            std::vector<uint8_t> direct_expected(8 * page);
            for (size_t i = 0; i < direct_expected.size(); ++i) {
                direct_expected[i] = uint8_t((i * 7 + 13) % 251);
            }
            require(write(direct_fixture.fd, direct_expected.data(), direct_expected.size()) == ssize_t(direct_expected.size()),
                    "direct fixture write failed");
            require(fsync(direct_fixture.fd) == 0, "direct fixture fsync failed");

            llama_file direct_file(direct_fixture.path, "rb", true);
            require(direct_file.has_direct_io(), "llama_file direct I/O not active on Darwin");
            require(direct_file.read_alignment() == 1, "F_NOCACHE should not require alignment bounce buffers");
            require(direct_file.supports_concurrent_read(), "F_NOCACHE direct_file should support concurrent pread");
            const size_t offset = 17;
            const size_t span = 7 * page - 19;
            std::vector<uint8_t> got(span);
            direct_file.seek(offset, SEEK_SET);
            direct_file.read_raw(got.data(), span);
            require(std::memcmp(got.data(), direct_expected.data() + offset, span) == 0, "direct read bytes differ");

            llama_file probe_file(direct_fixture.path, "rb", false);
            llama_mmap probe_map(&probe_file, 0, false);
            const auto after_direct = page_residency(probe_map.addr(), direct_expected.size(), page);
            for (size_t i = 0; i < 8; ++i) {
                require(!page_is_resident(after_direct[i]), "direct I/O read populated UBC page");
            }
        }

        // Verify concurrent llama_file::read_raw_at() across 4 threads on unaligned/large spans
        // produces byte-exact results without populating UBC.
        {
            temporary_file mt_fixture;
            require(fcntl(mt_fixture.fd, F_NOCACHE, 1) == 0, "F_NOCACHE on MT fixture write failed");
            const size_t n_pages = 256; // 4 MiB on 16 KiB Apple Silicon pages
            std::vector<uint8_t> mt_expected(n_pages * page);
            for (size_t i = 0; i < mt_expected.size(); ++i) {
                mt_expected[i] = uint8_t((i * 131 + (i >> 8) * 17 + 29) & 0xFF);
            }
            require(write(mt_fixture.fd, mt_expected.data(), mt_expected.size()) == ssize_t(mt_expected.size()),
                    "MT fixture write failed");
            require(fsync(mt_fixture.fd) == 0, "MT fixture fsync failed");

            llama_file mt_file(mt_fixture.path, "rb", true);
            require(mt_file.has_direct_io(), "MT direct I/O not active on Darwin");
            require(mt_file.read_alignment() == 1, "MT F_NOCACHE should have alignment 1");
            require(mt_file.supports_concurrent_read(), "MT F_NOCACHE should support concurrent reads");

            struct span_t {
                size_t offs;
                size_t len;
            };
            std::vector<span_t> spans;
            // Partition the entire file into intentionally unaligned spans (varying from tiny to multi-page),
            // plus a zero-length span to test boundary handling.
            spans.push_back({ 0, 0 });
            size_t cursor = 0;
            size_t step_idx = 0;
            while (cursor < mt_expected.size()) {
                const size_t raw_len = ((step_idx % 5) + 1) * page + (step_idx * 137 + 19) % (page - 1);
                const size_t len = std::min(raw_len, mt_expected.size() - cursor);
                spans.push_back({ cursor, len });
                cursor += len;
                ++step_idx;
            }
            require(spans.size() >= 16, "expected at least 16 spans for concurrent read test");

            std::vector<uint8_t> mt_got(mt_expected.size(), 0xA5);
            std::atomic<size_t> next_span{0};
            std::mutex err_mutex;
            std::exception_ptr first_err;
            std::vector<std::thread> workers;
            for (size_t t = 0; t < 4; ++t) {
                workers.emplace_back([&]() {
                    while (true) {
                        const size_t idx = next_span.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= spans.size()) {
                            break;
                        }
                        try {
                            mt_file.read_raw_at(mt_got.data() + spans[idx].offs, spans[idx].offs, spans[idx].len);
                        } catch (...) {
                            std::lock_guard<std::mutex> lock(err_mutex);
                            if (!first_err) {
                                first_err = std::current_exception();
                            }
                            break;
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
            require(std::memcmp(mt_got.data(), mt_expected.data(), mt_expected.size()) == 0,
                    "concurrent read_raw_at bytes differ");

            // Out-of-bounds read_raw_at must throw cleanly.
            bool oob_threw = false;
            try {
                uint8_t byte = 0;
                mt_file.read_raw_at(&byte, mt_expected.size(), 1);
            } catch (const std::runtime_error &) {
                oob_threw = true;
            }
            require(oob_threw, "out-of-bounds read_raw_at did not throw");

            llama_file mt_probe(mt_fixture.path, "rb", false);
            llama_mmap mt_map(&mt_probe, 0, false);
            const auto after_mt = page_residency(mt_map.addr(), mt_expected.size(), page);
            for (size_t i = 0; i < n_pages; ++i) {
                require(!page_is_resident(after_mt[i]), "concurrent direct I/O read populated UBC page");
            }
        }
#endif
        std::puts("PASS mmap dontneed: page-cache eviction, boundary pages, buffered pread warm/drop, and unmapped errors");
    } catch (const std::exception & error) {
        std::fprintf(stderr, "test-llama-mmap-dontneed: %s\n", error.what());
        return 1;
    }
    return 0;
}
