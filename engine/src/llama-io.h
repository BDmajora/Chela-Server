#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>

struct ggml_tensor;
struct llama_memory_i;
using llama_state_rows = std::map<const llama_memory_i *, uint32_t>;

class llama_io_write_i {
public:
    llama_io_write_i() = default;
    virtual ~llama_io_write_i() = default;

    virtual void write(const void * src, size_t size) = 0;
    virtual void write_tensor(const ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // bytes written so far
    virtual size_t n_bytes() = 0;

    void write_string(const std::string & str);
};

// Validates a saved native single-sequence section against the layout a writer would emit.
// Tensor payloads are skipped without reading data, allocating buffers, or mutating the context.
class llama_state_format_reader final : public llama_io_write_i {
public:
    llama_state_format_reader(FILE * file, size_t size, const uint8_t * bytes = nullptr,
                              llama_state_rows * rows = nullptr) :
            file(file), bytes(bytes), limit(size), rows(rows) {}

    // Only admission records required row counts; read-only format checks pass rows == nullptr.
    void note_rows(const llama_memory_i * memory, uint32_t count);

    void write(const void * expected, size_t size) override;
    void write_tensor(const ggml_tensor *, size_t, size_t size) override;
    size_t n_bytes() override { return pos; }

    uint32_t next_u32();
    void cells(uint32_t count, uint32_t expected_ids, size_t extra_bytes);

private:
    void read_to(void * dst, size_t size);
    FILE * file;
    const uint8_t * bytes;
    size_t limit;
    llama_state_rows * rows;
    size_t pos = 0;
    size_t skipped = 0;
};

class llama_io_read_i {
public:
    llama_io_read_i() = default;
    virtual ~llama_io_read_i() = default;

    virtual const uint8_t * read(size_t size) = 0;
    virtual void read_to(void * dst, size_t size) = 0;
    virtual void skip(size_t size) {
        if (size > 0) {
            (void) read(size);
        }
    }

    // bytes read so far
    virtual size_t n_bytes() = 0;

    void read_string(std::string & str);
};
