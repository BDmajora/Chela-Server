// SPDX-License-Identifier: Apache-2.0
#include "ssd/ple-reader.h"
#include "ggml.h"
#include "ggml-ssd/platform/file.h"
#include "ggml-ssd/platform/memory.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

void require(bool cond, const std::string & msg) {
    if (!cond) {
        throw std::runtime_error(msg);
    }
}

struct temp_file {
    std::string path;

    explicit temp_file(const std::string & name, const std::vector<uint8_t> & bytes) {
        std::error_code ec;
        auto base = std::filesystem::current_path(ec);
        if (ec) {
            base = std::filesystem::temp_directory_path(ec);
        }
        static std::atomic<uint64_t> counter{ 0 };
        const uint64_t seq = counter.fetch_add(1, std::memory_order_relaxed);
        auto candidate = base / (".tmp-" + name + "-" + std::to_string(seq) + ".bin");
        {
            std::ofstream out(candidate, std::ios::binary | std::ios::trunc);
            if (!out) {
                candidate = std::filesystem::temp_directory_path() /
                            ("tmp-" + name + "-" + std::to_string(seq) + ".bin");
                out.open(candidate, std::ios::binary | std::ios::trunc);
            }
            require(bool(out), "failed to open temp file: " + candidate.string());
            if (!bytes.empty()) {
                out.write(reinterpret_cast<const char *>(bytes.data()), std::streamsize(bytes.size()));
            }
            out.flush();
            require(bool(out), "failed to write temp file: " + candidate.string());
        }
        path = candidate.string();
    }

    ~temp_file() {
        if (!path.empty()) {
            std::error_code ec;
            std::filesystem::remove(path, ec);
        }
    }

    temp_file(const temp_file &) = delete;
    temp_file & operator=(const temp_file &) = delete;
};

bool probe_direct_supported(const std::string & path) {
    const int fd = ssd::platform::open_direct(path.c_str(), nullptr);
    if (fd < 0) {
        return false;
    }
    ssd::platform::close_fd(fd);
    return true;
}

ggml_tensor make_table_tensor(ggml_type type, int64_t ne0, int64_t ne1, void * data) {
    ggml_tensor t{};
    t.type  = type;
    t.ne[0] = ne0;
    t.ne[1] = ne1;
    t.ne[2] = 1;
    t.ne[3] = 1;
    t.nb[0] = ggml_type_size(type);
    t.nb[1] = ggml_row_size(type, ne0);
    t.nb[2] = t.nb[1] * size_t(ne1);
    t.nb[3] = t.nb[2];
    t.data  = data;
    return t;
}

std::vector<uint8_t> build_quantized_table(ggml_type type, int64_t ne0, int64_t n_rows) {
    const size_t row_bytes = ggml_row_size(type, ne0);
    std::vector<uint8_t> raw(size_t(n_rows) * row_bytes, 0);
    std::vector<float> frow(static_cast<size_t>(ne0));
    const auto * traits = ggml_get_type_traits(type);
    for (int64_t r = 0; r < n_rows; ++r) {
        for (int64_t c = 0; c < ne0; ++c) {
            // Deterministic varied finite values covering positive, negative, and varying magnitudes.
            const uint32_t h = uint32_t(r * 2654435761u) ^ uint32_t(c * 2246822519u);
            const float signed_unit = float(int32_t(h & 0xFFFFu) - 32768) / 32768.0f;
            const float scale = 0.25f + float((r + c) % 7) * 0.5f;
            frow[size_t(c)] = signed_unit * scale;
        }
        uint8_t * dst = raw.data() + size_t(r) * row_bytes;
        if (type == GGML_TYPE_F32) {
            std::memcpy(dst, frow.data(), size_t(ne0) * sizeof(float));
        } else {
            require(traits != nullptr && traits->from_float_ref != nullptr,
                    std::string("missing from_float_ref for type ") + ggml_type_name(type));
            traits->from_float_ref(frow.data(), dst, ne0);
        }
    }
    return raw;
}

void ref_convert_row(ggml_type type, int64_t ne0, const uint8_t * table_raw, int32_t r, float * out) {
    const size_t row_bytes = ggml_row_size(type, ne0);
    const uint8_t * src = table_raw + size_t(r) * row_bytes;
    if (type == GGML_TYPE_F32) {
        std::memcpy(out, src, size_t(ne0) * sizeof(float));
    } else {
        ggml_get_type_traits(type)->to_float(src, out, ne0);
    }
}

void verify_rows_exact(
        ggml_type                    type,
        int64_t                      ne0,
        const std::vector<uint8_t> & table_raw,
        const std::vector<int32_t> & rows,
        const std::vector<float>   & got,
        size_t                       dst_stride,
        const std::string          & label) {
    std::vector<float> expected(static_cast<size_t>(ne0));
    for (size_t i = 0; i < rows.size(); ++i) {
        ref_convert_row(type, ne0, table_raw.data(), rows[i], expected.data());
        const float * actual = got.data() + i * dst_stride;
        if (std::memcmp(expected.data(), actual, size_t(ne0) * sizeof(float)) != 0) {
            for (int64_t c = 0; c < ne0; ++c) {
                uint32_t eb = 0, ab = 0;
                std::memcpy(&eb, &expected[size_t(c)], 4);
                std::memcpy(&ab, &actual[size_t(c)], 4);
                if (eb != ab) {
                    throw std::runtime_error(
                        label + ": bit mismatch at i=" + std::to_string(i) +
                        " row=" + std::to_string(rows[i]) + " col=" + std::to_string(c) +
                        " expected=" + std::to_string(expected[size_t(c)]) +
                        " got=" + std::to_string(actual[size_t(c)]));
                }
            }
        }
    }
}

std::vector<uint8_t> wrap_with_header(size_t file_offset, const std::vector<uint8_t> & payload, size_t tail_pad = 0) {
    std::vector<uint8_t> file_bytes(file_offset + payload.size() + tail_pad, 0xA5u);
    std::memcpy(file_bytes.data() + file_offset, payload.data(), payload.size());
    return file_bytes;
}

uint64_t atomic_warmed_query(void * ctx, size_t region_idx) noexcept {
    if (region_idx != 0 || !ctx) {
        return 0;
    }
    return static_cast<const std::atomic<uint64_t> *>(ctx)->load(std::memory_order_acquire);
}

void test_parity_all_types(bool & saw_direct) {
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_BF16, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL };
    constexpr int64_t ne0 = 128;
    constexpr size_t file_offset = 192; // realistic unaligned GGUF tensor offset

    for (ggml_type type : types) {
        const size_t row_bytes = ggml_row_size(type, ne0);
        // Ensure table spans multiple 4 KiB sectors (~48 KiB).
        const int64_t n_rows = int64_t((49152 + row_bytes - 1) / row_bytes);
        auto raw = build_quantized_table(type, ne0, n_rows);
        // Keep exact table size (unaligned EOF) to also stress tail sector reads.
        auto file_bytes = wrap_with_header(file_offset, raw);
        temp_file tf(std::string("ple-parity-") + ggml_type_name(type), file_bytes);
        const bool has_direct = probe_direct_supported(tf.path);
        saw_direct = saw_direct || has_direct;

        // Poisoned shadow buffer proves cold rows genuinely come from direct I/O when supported!
        std::vector<uint8_t> shadow = has_direct ? std::vector<uint8_t>(raw.size(), 0x00u) : raw;
        ggml_tensor table = make_table_tensor(type, ne0, n_rows, shadow.data());
        require(ssd::ple_reader::supports_tensor(&table), "supports_tensor should accept " + std::string(ggml_type_name(type)));

        ssd::ple_reader_region reg;
        reg.path        = tf.path;
        reg.file_offset = file_offset;
        reg.bytes       = raw.size();
        reg.data        = shadow.data();

        ssd::ple_reader reader({ reg });
        require(reader.find_region(&table) == 0, "find_region mismatch");

        // Explicitly collect rows crossing 4 KiB boundaries + start, middle, and very last row (EOF tail).
        std::vector<int32_t> query;
        query.push_back(0);
        int crossing_count = 0;
        for (int32_t r = 0; r < int32_t(n_rows); ++r) {
            const uint64_t f0 = file_offset + uint64_t(r) * row_bytes;
            const uint64_t f1 = f0 + row_bytes - 1;
            if ((f0 / 4096) != (f1 / 4096)) {
                query.push_back(r);
                ++crossing_count;
            }
        }
        require(crossing_count >= 4, "expected multiple 4 KiB crossing rows for " + std::string(ggml_type_name(type)));
        query.push_back(int32_t(n_rows / 2));
        query.push_back(int32_t(n_rows - 1)); // EOF tail row

        std::vector<float> out(query.size() * size_t(ne0), -1234.0f);
        reader.gather_f32(&table, 0, query.data(), query.size(), out.data(), size_t(ne0));
        verify_rows_exact(type, ne0, raw, query, out, size_t(ne0),
                          std::string("parity-") + ggml_type_name(type));

        const auto st = reader.stats();
        require(st.warm_rows == 0, "expected 0 warm rows when no warmer attached");
        require(st.cold_rows == query.size(), "cold_rows mismatch");
        if (has_direct) {
            require(st.direct_reads > 0, "expected direct_reads > 0");
            require(st.fallback_rows == 0, "unexpected mmap fallback on valid direct I/O");
            require(reader.is_direct_active(0), "expected direct reader active");
        }

        // Verify ggml_op callback path directly (ith == 0 writes, ith != 0 is no-op).
        ggml_tensor rows_t{};
        rows_t.type  = GGML_TYPE_I32;
        rows_t.ne[0] = int64_t(query.size());
        rows_t.ne[1] = rows_t.ne[2] = rows_t.ne[3] = 1;
        rows_t.nb[0] = sizeof(int32_t);
        rows_t.nb[1] = query.size() * sizeof(int32_t);
        rows_t.data  = query.data();

        std::vector<float> op_out(query.size() * size_t(ne0), 777.0f);
        ggml_tensor dst_t = make_table_tensor(GGML_TYPE_F32, ne0, int64_t(query.size()), op_out.data());
        dst_t.src[0] = &table;
        dst_t.src[1] = &rows_t;

        ssd::ple_reader::ggml_op(&dst_t, 1, 2, reader.region_op_context(0));
        require(op_out[0] == 777.0f, "ggml_op must ignore ith != 0");
        ssd::ple_reader::ggml_op(&dst_t, 0, 2, reader.region_op_context(0));
        verify_rows_exact(type, ne0, raw, query, op_out, size_t(ne0),
                          std::string("ggml_op-") + ggml_type_name(type));
    }
}

void test_warm_cold_split_and_zero_syscall_full_warm() {
    constexpr int64_t ne0 = 128;
    constexpr ggml_type type = GGML_TYPE_IQ4_NL;
    const size_t row_bytes = ggml_row_size(type, ne0); // 72 B
    require(row_bytes == 72, "expected 72-byte IQ4_NL row for ne0=128");
    const size_t page = std::max<size_t>(4096, ssd::platform::page_size());
    constexpr size_t file_offset = 192;
    const size_t lead_pad = page - (file_offset % page);
    const int64_t n_rows = int64_t((page * 6) / row_bytes);

    auto raw = build_quantized_table(type, ne0, n_rows);
    auto file_bytes = wrap_with_header(file_offset, raw);
    temp_file tf("ple-warm-cold", file_bytes);
    const bool has_direct = probe_direct_supported(tf.path);

    // 1. 100% warm (aligned start): zero direct reads, ring never initialized!
    {
        std::atomic<uint64_t> warmed{ raw.size() };
        ggml_tensor table = make_table_tensor(type, ne0, n_rows, raw.data());
        ssd::ple_reader_region reg;
        reg.path           = tf.path;
        reg.file_offset    = file_offset;
        reg.bytes          = raw.size();
        reg.data           = raw.data();
        reg.row_bytes      = row_bytes;
        reg.n_rows         = n_rows;
        reg.warm_rel_start = 0;

        ssd::ple_reader reader({ reg }, &atomic_warmed_query, &warmed);
        std::vector<int32_t> q = { 0, 1, 17, int32_t(n_rows / 2), int32_t(n_rows - 1) };
        require(reader.submit_async(0, q.data(), q.size()), "submit_async should return true when 100% warm");
        require(!reader.is_direct_active(0), "100% warm submit_async must not initialize ring");

        std::vector<float> out(q.size() * size_t(ne0));
        reader.gather_f32(&table, 0, q.data(), q.size(), out.data(), size_t(ne0));
        verify_rows_exact(type, ne0, raw, q, out, size_t(ne0), "full-warm");
        const auto st = reader.stats();
        require(st.warm_rows == q.size() && st.cold_rows == 0 && st.direct_reads == 0,
                "100% warm gather must issue 0 direct reads");
        require(!reader.is_direct_active(0), "100% warm gather must not initialize ring");
    }

    // 2. Mixed warm [lead_pad, lead_pad + 2*page) and cold (before lead_pad & after warm_end).
    {
        const uint64_t warm_len = uint64_t(page * 2);
        std::atomic<uint64_t> warmed{ warm_len };
        std::vector<uint8_t> buf = raw;
        if (has_direct) {
            // Zero out cold zones in buf so only genuine direct reads can produce bit-exact output!
            std::memset(buf.data(), 0, lead_pad);
            const size_t warm_end = size_t(lead_pad + warm_len);
            if (warm_end < buf.size()) {
                std::memset(buf.data() + warm_end, 0, buf.size() - warm_end);
            }
        }
        ggml_tensor table = make_table_tensor(type, ne0, n_rows, buf.data());
        ssd::ple_reader_region reg;
        reg.path           = tf.path;
        reg.file_offset    = file_offset;
        reg.bytes          = raw.size();
        reg.data           = buf.data();
        reg.warm_rel_start = lead_pad;

        ssd::ple_reader reader({ reg }, &atomic_warmed_query, &warmed);
        const int32_t r_lead_cold = 0;
        const int32_t r_warm_a    = int32_t((lead_pad + row_bytes - 1) / row_bytes);
        const int32_t r_warm_b    = int32_t((lead_pad + warm_len) / row_bytes) - 1;
        const int32_t r_tail_cold = int32_t((lead_pad + warm_len) / row_bytes) + 1;
        const int32_t r_last_cold = int32_t(n_rows - 1);
        std::vector<int32_t> q = { r_lead_cold, r_warm_a, r_warm_b, r_tail_cold, r_last_cold };

        std::vector<float> out(q.size() * size_t(ne0));
        reader.gather_f32(&table, 0, q.data(), q.size(), out.data(), size_t(ne0));
        verify_rows_exact(type, ne0, raw, q, out, size_t(ne0), "mixed-warm-cold");
        const auto st = reader.stats();
        require(st.warm_rows == 2 && st.cold_rows == 3,
                "expected 2 warm rows and 3 cold rows in mixed test");
        if (has_direct) {
            require(st.fallback_rows == 0 && st.direct_reads >= 2,
                    "expected direct reads without fallback for cold rows");
        }
    }
}

void test_sector_dedup_and_async_paths() {
    constexpr int64_t ne0 = 128;
    constexpr ggml_type type = GGML_TYPE_Q8_0;
    const size_t row_bytes = ggml_row_size(type, ne0); // 136 B
    require(row_bytes == 136, "expected 136-byte Q8_0 row for ne0=128");
    constexpr size_t file_offset = 4096; // aligned start for clean sector math
    constexpr int64_t n_rows = 4096;     // ~544 KiB (> 130 4 KiB sectors)

    auto raw = build_quantized_table(type, ne0, n_rows);
    auto file_bytes = wrap_with_header(file_offset, raw);
    temp_file tf("ple-dedup-async", file_bytes);
    const bool has_direct = probe_direct_supported(tf.path);

    std::vector<uint8_t> shadow = has_direct ? std::vector<uint8_t>(raw.size(), 0x00u) : raw;
    ggml_tensor table = make_table_tensor(type, ne0, n_rows, shadow.data());
    ssd::ple_reader_region reg;
    reg.path        = tf.path;
    reg.file_offset = file_offset;
    reg.bytes       = raw.size();
    reg.data        = shadow.data();

    ssd::ple_reader reader({ reg });
    reader.set_region_table_hint(0, &table);

    // 1. Intra-wave sector deduplication: rows 0..15 fit inside [4096, 4096 + 16*136 = 6272) < 8192 -> 1 sector!
    {
        std::vector<int32_t> same_sector(16);
        for (int i = 0; i < 16; ++i) {
            same_sector[size_t(i)] = i;
        }
        std::vector<float> out(same_sector.size() * size_t(ne0));
        reader.gather_f32(&table, 0, same_sector.data(), same_sector.size(), out.data(), size_t(ne0));
        verify_rows_exact(type, ne0, raw, same_sector, out, size_t(ne0), "same-sector-dedup");
        if (has_direct) {
            const auto st = reader.stats();
            require(st.direct_reads == 1 && st.dedup_hits == 15,
                    "expected 1 direct read and 15 dedup hits for 16 rows in one 4 KiB sector");
        }
    }

    // 2. Superset dedup: row 30 spans [4096+4080, 4096+4216) crossing 8192 (reads 8 KiB [4096, 12288)),
    //    row 31 spans [4096+4216, 4096+4352) inside [8192, 12288) -> covered by row 30's 8 KiB slot!
    {
        reader.reset_stats();
        std::vector<int32_t> sup = { 30, 31, 0 };
        std::vector<float> out(sup.size() * size_t(ne0));
        reader.gather_f32(&table, 0, sup.data(), sup.size(), out.data(), size_t(ne0));
        verify_rows_exact(type, ne0, raw, sup, out, size_t(ne0), "superset-dedup");
        if (has_direct) {
            const auto st = reader.stats();
            require(st.direct_reads == 1 && st.dedup_hits == 2,
                    "expected 8 KiB crossing slot to satisfy rows in both constituent 4 KiB pages");
        }
    }

    // 3. Async full hit path (16 rows in 16 distinct sectors, stride 32 rows = 4352 B > 4096 B).
    {
        reader.reset_stats();
        std::vector<int32_t> batch(16);
        for (int i = 0; i < 16; ++i) {
            batch[size_t(i)] = i * 32;
        }
        const bool ok = reader.submit_async(0, batch.data(), batch.size());
        require(ok == has_direct, "submit_async return value should match direct availability");
        const uint64_t reads_after_submit = reader.stats().direct_reads;
        // Re-submitting identical batch must deduplicate without issuing extra reads.
        require(reader.submit_async(0, batch.data(), batch.size()) == has_direct, "re-submit mismatch");
        require(reader.stats().direct_reads == reads_after_submit, "re-submit issued duplicate reads");

        std::vector<float> out(batch.size() * size_t(ne0));
        reader.gather_f32(&table, 0, batch.data(), batch.size(), out.data(), size_t(ne0));
        verify_rows_exact(type, ne0, raw, batch, out, size_t(ne0), "async-full-hit");
        if (has_direct) {
            const auto st = reader.stats();
            require(st.async_hits == 16, "expected 16 async hits on full-hit path");
            require(st.direct_reads == reads_after_submit, "full-hit gather must issue 0 extra direct reads");
        }
    }

    // 4. Async partial hit path (submit 8, gather those 8 + 8 fresh disjoint rows).
    {
        reader.reset_stats();
        std::vector<int32_t> pre(8), full(16);
        for (int i = 0; i < 8; ++i) {
            pre[size_t(i)] = i * 32;
            full[size_t(i)] = i * 32;
            full[size_t(i + 8)] = (i + 20) * 32;
        }
        (void) reader.submit_async(0, pre.data(), pre.size());
        std::vector<float> out(full.size() * size_t(ne0));
        reader.gather_f32(&table, 0, full.data(), full.size(), out.data(), size_t(ne0));
        verify_rows_exact(type, ne0, raw, full, out, size_t(ne0), "async-partial-hit");
        if (has_direct) {
            const auto st = reader.stats();
            require(st.async_hits == 8 && st.direct_reads == 16,
                    "expected 8 async hits and 16 total direct reads on partial-hit path");
        }
    }

    // 5. Async stale discard path (small disjoint & large multi-wave disjoint).
    {
        reader.reset_stats();
        std::vector<int32_t> stale(16), disjoint(16);
        for (int i = 0; i < 16; ++i) {
            stale[size_t(i)]    = i * 32;
            disjoint[size_t(i)] = (i + 40) * 32;
        }
        (void) reader.submit_async(0, stale.data(), stale.size());
        std::vector<float> out(disjoint.size() * size_t(ne0));
        reader.gather_f32(&table, 0, disjoint.data(), disjoint.size(), out.data(), size_t(ne0));
        verify_rows_exact(type, ne0, raw, disjoint, out, size_t(ne0), "async-stale-small");
        if (has_direct) {
            require(reader.stats().async_hits == 0, "expected 0 async hits on stale discard");
        }

        // Now submit 48 stale rows and gather 200 rows (> depth = 64) with padded dst stride!
        reader.reset_stats();
        std::vector<int32_t> stale_big(48);
        for (int i = 0; i < 48; ++i) {
            stale_big[size_t(i)] = i * 32;
        }
        (void) reader.submit_async(0, stale_big.data(), stale_big.size());

        std::vector<int32_t> wave200(200);
        for (int i = 0; i < 200; ++i) {
            wave200[size_t(i)] = int32_t((1600 + i * 11) % n_rows);
        }
        constexpr size_t padded_stride = ne0 + 16;
        std::vector<float> out200(wave200.size() * padded_stride, -9.0f);
        reader.gather_f32(&table, 0, wave200.data(), wave200.size(), out200.data(), padded_stride);
        verify_rows_exact(type, ne0, raw, wave200, out200, padded_stride, "multi-wave-200");
        if (has_direct) {
            require(reader.stats().fallback_rows == 0, "unexpected fallback in 200-row multi-wave");
        }
    }

    // 6. Leave reads in flight at reader destruction to verify clean drain (no abort).
    {
        std::vector<int32_t> tail = { 100, 200, 300, 400 };
        (void) reader.submit_async(0, tail.data(), tail.size());
    }
}

void test_eof_short_read() {
    constexpr int64_t ne0 = 128;
    constexpr ggml_type type = GGML_TYPE_IQ4_NL;
    const size_t row_bytes = ggml_row_size(type, ne0); // 72 B
    // Place the final row so it crosses 4096 and ends at exact file_size = 4120 (short read < 8192).
    constexpr int64_t n_rows = 4;
    const size_t total_table = size_t(n_rows) * row_bytes; // 288 B
    const size_t file_offset = 4120 - total_table;         // 3832; last row = [4048, 4120) crossing 4096!

    auto raw = build_quantized_table(type, ne0, n_rows);
    auto file_bytes = wrap_with_header(file_offset, raw);
    require(file_bytes.size() == 4120, "unexpected EOF test file size");
    temp_file tf("ple-eof-short", file_bytes);
    const bool has_direct = probe_direct_supported(tf.path);

    std::vector<uint8_t> shadow = has_direct ? std::vector<uint8_t>(raw.size(), 0x00u) : raw;
    ggml_tensor table = make_table_tensor(type, ne0, n_rows, shadow.data());
    ssd::ple_reader_region reg;
    reg.path        = tf.path;
    reg.file_offset = file_offset;
    reg.bytes       = raw.size();
    reg.data        = shadow.data();

    ssd::ple_reader reader({ reg });
    std::vector<int32_t> q = { 0, 1, 2, 3 };
    std::vector<float> out(q.size() * size_t(ne0));
    reader.gather_f32(&table, 0, q.data(), q.size(), out.data(), size_t(ne0));
    verify_rows_exact(type, ne0, raw, q, out, size_t(ne0), "eof-short-read");
    if (has_direct) {
        const auto st = reader.stats();
        require(st.direct_reads > 0 && st.fallback_rows == 0,
                "EOF short read covering row must succeed via direct I/O without fallback");
    }
}

void test_missing_file_fallback() {
    constexpr int64_t ne0 = 128;
    constexpr int64_t n_rows = 16;
    auto raw = build_quantized_table(GGML_TYPE_BF16, ne0, n_rows);
    ggml_tensor table = make_table_tensor(GGML_TYPE_BF16, ne0, n_rows, raw.data());

    ssd::ple_reader_region reg;
    reg.path        = "/nonexistent-dir-chelaserver-ple-test/missing-ple-shard.gguf";
    reg.file_offset = 0;
    reg.bytes       = raw.size();
    reg.data        = raw.data();
    reg.row_bytes   = ggml_row_size(GGML_TYPE_BF16, ne0);
    reg.n_rows      = n_rows;

    ssd::ple_reader reader({ reg });
    std::vector<int32_t> q = { 0, 5, 11, 15 };
    require(!reader.submit_async(0, q.data(), q.size()),
            "submit_async must return false when open_direct fails");
    require(!reader.is_direct_available(0),
            "is_direct_available must become false after open_direct failure");

    std::vector<float> out(q.size() * size_t(ne0));
    reader.gather_f32(&table, 0, q.data(), q.size(), out.data(), size_t(ne0));
    verify_rows_exact(GGML_TYPE_BF16, ne0, raw, q, out, size_t(ne0), "missing-file-fallback");
    const auto st = reader.stats();
    require(st.fallback_rows == q.size() && st.direct_reads == 0,
            "expected all rows served via mmap fallback with 0 direct reads");
}

void test_posix_partial_warm_eviction() {
#if defined(__linux__) || defined(__APPLE__)
    const size_t page = std::max<size_t>(4096, ssd::platform::page_size());
    constexpr int64_t ne0 = 128;
    constexpr ggml_type type = GGML_TYPE_F32;
    const size_t row_bytes = ggml_row_size(type, ne0); // 512 B
    const size_t rows_per_page = page / row_bytes;
    const size_t n_pages = 16;
    const int64_t n_rows = int64_t(n_pages * rows_per_page);

    auto raw = build_quantized_table(type, ne0, n_rows);
    temp_file tf("ple-evict", raw);
    const bool has_direct = probe_direct_supported(tf.path);

    const int fd = ::open(tf.path.c_str(), O_RDONLY);
    require(fd >= 0, "evict test: open failed");
    void * mapped = ::mmap(nullptr, raw.size(), PROT_READ, MAP_SHARED, fd, 0);
    require(mapped != MAP_FAILED, "evict test: mmap failed");
    struct map_guard {
        void * p;
        size_t len;
        int f;
        ~map_guard() {
            if (p != MAP_FAILED) { ::munmap(p, len); }
            if (f >= 0) { ::close(f); }
        }
    } mg{ mapped, raw.size(), fd };

    // Fault pages 0..7 in so the prefix [0, 8*page) starts resident.
    volatile uint8_t sink = 0;
    const auto * mbytes = static_cast<const uint8_t *>(mapped);
    for (size_t p = 0; p < 8; ++p) {
        sink ^= mbytes[p * page];
    }
    (void) sink;

    // Simulate OS passive eviction of page 3 inside the claimed [0, 8*page) warm prefix.
    (void) ::madvise(static_cast<uint8_t *>(mapped) + 3 * page, page, MADV_DONTNEED);
#if defined(__linux__)
    (void) ::posix_fadvise(fd, off_t(3 * page), off_t(page), POSIX_FADV_DONTNEED);
#endif
#if defined(__APPLE__)
    char vec = 0;
#else
    unsigned char vec = 0;
#endif
    if (::mincore(static_cast<uint8_t *>(mapped) + 3 * page, page, &vec) != 0 || (vec & 1) != 0) {
        // Filesystem (e.g. tmpfs) retained the page despite DONTNEED; nothing to assert safely.
        return;
    }

    // Partially warmed: 8 of 16 pages.
    std::atomic<uint64_t> warmed{ 8 * page };
    ggml_tensor table = make_table_tensor(type, ne0, n_rows, mapped);
    ssd::ple_reader_region reg;
    reg.path           = tf.path;
    reg.file_offset    = 0;
    reg.bytes          = raw.size();
    reg.data           = mapped;
    reg.warm_rel_start = 0;

    ssd::ple_reader reader({ reg }, &atomic_warmed_query, &warmed);
    const int32_t r_resident = int32_t(1 * rows_per_page); // page 1: resident & warm
    const int32_t r_evicted  = int32_t(3 * rows_per_page); // page 3: passively evicted!
    const int32_t r_cold     = int32_t(12 * rows_per_page); // page 12: beyond warm prefix
    std::vector<int32_t> q = { r_resident, r_evicted, r_cold };

    std::vector<float> out(q.size() * size_t(ne0));
    reader.gather_f32(&table, 0, q.data(), q.size(), out.data(), size_t(ne0));
    verify_rows_exact(type, ne0, raw, q, out, size_t(ne0), "partial-warm-eviction");

    const auto st = reader.stats();
    require(st.warm_rows == 1, "expected 1 resident warm row");
    require(st.evicted_rows == 1, "expected mincore() to detect 1 passively evicted row");
    require(st.cold_rows == 2, "expected evicted + cold rows to route through cold path");
    if (has_direct) {
        require(st.direct_reads == 2 && st.fallback_rows == 0,
                "expected evicted row to be served via direct I/O without hard-faulting mmap");
    }
#endif
}

} // namespace

int main() {
    try {
        ggml_free(ggml_init({ 0, nullptr, true }));
        // Verify decode/verify vs batch-prefill threshold (< 128 KiB F32 output, <= 8 tokens).
        require(ssd::ple_reader::should_use_direct(1, 16, 128), "1-tok 16-head PLE must use direct");
        require(ssd::ple_reader::should_use_direct(4, 64, 128), "4-tok verify PLE must use direct");
        require(ssd::ple_reader::should_use_direct(8, 128, 128), "8-tok verify PLE must use direct");
        require(!ssd::ple_reader::should_use_direct(9, 144, 128), "9-tok batch must use multi-threaded GET_ROWS");
        require(!ssd::ple_reader::should_use_direct(461, 461 * 16, 128), "prefill must use GET_ROWS");
        require(ssd::ple_reader::should_use_direct(4, 4, 7680), "4-tok 30 KiB/tok direct PLE fits < 128 KiB");
        require(!ssd::ple_reader::should_use_direct(5, 5, 7680), "5-tok 30 KiB/tok exceeds 128 KiB");
        require(!ssd::ple_reader::should_use_direct(0, 0, 128), "zero tokens must not use direct");
        bool saw_direct = false;
        test_parity_all_types(saw_direct);
        test_warm_cold_split_and_zero_syscall_full_warm();
        test_sector_dedup_and_async_paths();
        test_eof_short_read();
        test_missing_file_fallback();
        test_posix_partial_warm_eviction();
        std::cout << "ple reader: parity (F32/BF16/Q8_0/IQ4_NL), warm/cold split, sector dedup, "
                     "async hit/partial/stale, multi-wave, EOF short read, fallback, and partial-warm "
                     "eviction passed (direct_io=" << (saw_direct ? "active" : "tmpfs-fallback") << ")\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "FAILED: " << e.what() << '\n';
        return 1;
    }
}
