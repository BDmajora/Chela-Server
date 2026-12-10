#include "llama-io.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <stdexcept>

void llama_state_format_reader::note_rows(const llama_memory_i * memory, uint32_t count) {
    if (rows) {
        auto & needed = (*rows)[memory];
        needed = std::max(needed, count);
    }
}

void llama_state_format_reader::read_to(void * dst, size_t size) {
    if (size > limit - pos) {
        throw std::runtime_error("truncated sequence state format");
    }
    if (bytes) {
        std::memcpy(dst, bytes + pos, size);
        pos += size;
        return;
    }
    if (skipped) {
#if defined(_WIN32)
        const int result = _fseeki64(file, skipped, SEEK_CUR);
#else
        const int result = fseeko(file, skipped, SEEK_CUR);
#endif
        if (result != 0) {
            throw std::runtime_error("cannot seek in sequence state");
        }
        skipped = 0;
    }
    if (std::fread(dst, 1, size, file) != size) {
        throw std::runtime_error("cannot read sequence state format");
    }
    pos += size;
}

void llama_state_format_reader::write(const void * expected, size_t size) {
    uint8_t value[16];
    if (size > sizeof(value)) {
        throw std::runtime_error("unexpected state format field");
    }
    read_to(value, size);
    if (std::memcmp(value, expected, size) != 0) {
        throw std::runtime_error("incompatible sequence state format");
    }
}

void llama_state_format_reader::write_tensor(const ggml_tensor *, size_t, size_t size) {
    if (size > limit - pos) {
        throw std::runtime_error("truncated sequence state tensor");
    }
    pos += size;
    skipped += size;
}

uint32_t llama_state_format_reader::next_u32() {
    uint32_t result;
    read_to(&result, sizeof(result));
    return result;
}

void llama_state_format_reader::cells(uint32_t count, uint32_t expected_ids, size_t extra_bytes) {
    // The sequence id list follows the optional cell extension. Read metadata in
    // blocks so a long prefix does not require one seek or system call per token.
    const size_t stride = 2 * sizeof(uint32_t) + extra_bytes + expected_ids * sizeof(uint32_t);
    std::array<uint8_t, 4096> block;
    if (stride > block.size()) {
        throw std::runtime_error("unexpected state cell format");
    }
    while (count > 0) {
        const size_t n = std::min<size_t>(count, block.size() / stride);
        read_to(block.data(), n * stride);
        for (size_t i = 0; i < n; ++i) {
            uint32_t ids;
            std::memcpy(&ids, block.data() + i * stride + sizeof(uint32_t), sizeof(ids));
            if (ids != expected_ids) {
                throw std::runtime_error("invalid single-sequence state cell");
            }
        }
        count -= n;
    }
}

void llama_io_write_i::write_string(const std::string & str) {
    uint32_t str_size = str.size();

    write(&str_size,  sizeof(str_size));
    write(str.data(), str_size);
}

void llama_io_read_i::read_string(std::string & str) {
    uint32_t str_size;
    read_to(&str_size, sizeof(str_size));

    str.assign((const char *) read(str_size), str_size);
}
