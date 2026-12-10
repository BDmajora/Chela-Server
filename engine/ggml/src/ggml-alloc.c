#include "ggml-alloc.h"
#include "ggml-backend-impl.h"
#include "ggml.h"
#include "ggml-impl.h"

#include <assert.h>
#include <limits.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define MAX_FREE_BLOCKS 256

//#define GGML_ALLOCATOR_DEBUG

//#define AT_PRINTF(...) GGML_LOG_DEBUG(__VA_ARGS__)
#define AT_PRINTF(...)

// ops that return true for this function must not use restrict pointers for their backend implementations
bool ggml_op_can_inplace(enum ggml_op op) {
    switch (op) {
        case GGML_OP_FILL:
        case GGML_OP_SCALE:
        case GGML_OP_DIAG_MASK_ZERO:
        case GGML_OP_DIAG_MASK_INF:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_UNARY:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_SILU_BACK:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_SOFT_MAX_BACK:
            return true;

        default:
            return false;
    }
}

static size_t aligned_offset(const void * buffer, size_t offset, size_t alignment) {
    assert(alignment && !(alignment & (alignment - 1))); // power of 2
    size_t align = (alignment - (((uintptr_t)buffer + offset) % alignment)) % alignment;
    return offset + align;
}

// tallocr

struct ggml_tallocr ggml_tallocr_new(ggml_backend_buffer_t buffer) {
    void * base = ggml_backend_buffer_get_base(buffer);
    size_t align = ggml_backend_buffer_get_alignment(buffer);

    assert(align && !(align & (align - 1))); // power of 2

    struct ggml_tallocr talloc = (struct ggml_tallocr) {
        /*.buffer    = */ buffer,
        /*.base      = */ base,
        /*.alignment = */ align,
        /*.offset    = */ aligned_offset(base, 0, align),
    };
    return talloc;
}

enum ggml_status ggml_tallocr_alloc(struct ggml_tallocr * talloc, struct ggml_tensor * tensor) {
    size_t size = ggml_backend_buffer_get_alloc_size(talloc->buffer, tensor);
    size = GGML_PAD(size, talloc->alignment);

    if (talloc->offset + size > ggml_backend_buffer_get_size(talloc->buffer)) {
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %s (needed %zu, available %zu)\n",
                __func__, tensor->name, size, ggml_backend_buffer_get_size(talloc->buffer) - talloc->offset);
        GGML_ABORT("not enough space in the buffer");
    }

    void * addr = (char *)ggml_backend_buffer_get_base(talloc->buffer) + talloc->offset;
    talloc->offset += size;

    assert(((uintptr_t)addr % talloc->alignment) == 0);

    return ggml_backend_tensor_alloc(talloc->buffer, tensor, addr);
}

// dynamic tensor allocator

#define GGML_VBUFFER_MAX_CHUNKS 16

// relative memory address within an allocation that can be split into multiple buffers (chunks)
struct buffer_address {
    int chunk;     // index of a backend buffer
    size_t offset; // local memory offset within the buffer
};

static const struct buffer_address GGML_BUFFER_ADDRESS_INVALID = { -1, SIZE_MAX };

static bool ggml_buffer_address_less(struct buffer_address a, struct buffer_address b) {
    return a.chunk != b.chunk ? a.chunk < b.chunk : a.offset < b.offset;
}

struct free_block {
    size_t offset;
    size_t size;
};

struct tallocr_chunk {
    struct free_block free_blocks[MAX_FREE_BLOCKS];
    int n_free_blocks;
    size_t max_size;
};

struct ggml_dyn_tallocr {
    size_t alignment;
    size_t max_chunk_size;
    struct tallocr_chunk * chunks[GGML_VBUFFER_MAX_CHUNKS];
    int n_chunks;

#ifdef GGML_ALLOCATOR_DEBUG
    struct {
        const struct ggml_tensor * tensor;
        struct buffer_address addr;
    } allocated_tensors[1024];
#endif
};

static void ggml_dyn_tallocr_insert_block(struct tallocr_chunk * chunk, size_t offset, size_t size) {
    GGML_ASSERT(chunk->n_free_blocks < MAX_FREE_BLOCKS && "out of free blocks");
    // insert the new block in the correct position to keep the array sorted by address (to make merging blocks faster)
    int insert_pos = 0;
    while (insert_pos < chunk->n_free_blocks && chunk->free_blocks[insert_pos].offset < offset) {
        insert_pos++;
    }
    // shift all blocks from insert_pos onward to make room for the new block
    for (int i = chunk->n_free_blocks; i > insert_pos; i--) {
        chunk->free_blocks[i] = chunk->free_blocks[i-1];
    }
    // insert the new block
    chunk->free_blocks[insert_pos].offset = offset;
    chunk->free_blocks[insert_pos].size = size;
    chunk->n_free_blocks++;
}

static void ggml_dyn_tallocr_remove_block(struct tallocr_chunk * chunk, int idx) {
    // shift all elements after idx by 1 to the left, overwriting the element at idx
    for (int i = idx; i < chunk->n_free_blocks; i++) {
        chunk->free_blocks[i] = chunk->free_blocks[i+1];
    }
    chunk->n_free_blocks--;
}

static int ggml_dyn_tallocr_new_chunk(struct ggml_dyn_tallocr * alloc, size_t min_size) {
    if (alloc->n_chunks >= GGML_VBUFFER_MAX_CHUNKS) {
        return -1;
    }
    struct tallocr_chunk * chunk = calloc(1, sizeof(struct tallocr_chunk));
    chunk->n_free_blocks = 1;
    chunk->free_blocks[0].offset = 0;
    // available space in a chunk is limited to max_chunk_size, but can be higher if:
    // 1. a single tensor exceeds the maximum, and cannot fit any other way
    // 2. we are running out of chunks
    // backends will either manage to allocate the larger size, or report an error.
    chunk->free_blocks[0].size = MAX(min_size, alloc->max_chunk_size);
    if (alloc->n_chunks == GGML_VBUFFER_MAX_CHUNKS - 1) {
        chunk->free_blocks[0].size = SIZE_MAX/2;
    }
    alloc->chunks[alloc->n_chunks] = chunk;
    alloc->n_chunks++;
    return alloc->n_chunks - 1;
}

#ifdef GGML_ALLOCATOR_DEBUG
static void add_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].tensor == NULL) {
            alloc->allocated_tensors[i].tensor = tensor;
            alloc->allocated_tensors[i].addr = addr;
            return;
        }
    }
    GGML_ABORT("out of allocated_tensors");
}
static void remove_allocated_tensor(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, const struct ggml_tensor * tensor) {
    for (int i = 0; i < 1024; i++) {
        if (alloc->allocated_tensors[i].addr.chunk == addr.chunk && alloc->allocated_tensors[i].addr.offset == addr.offset) {
            alloc->allocated_tensors[i].tensor = NULL;
            return;
        }
    }
    GGML_ABORT("tried to free tensor %s not found\n", tensor->name);
}
#endif

static struct buffer_address ggml_dyn_tallocr_alloc(struct ggml_dyn_tallocr * alloc, size_t size, const struct ggml_tensor * tensor) {
    size = aligned_offset(NULL, size, alloc->alignment);

    AT_PRINTF("%s: allocating %s (%zu bytes) - ", __func__, tensor->name, size);

    int best_fit_chunk = -1;
    int best_fit_block = -1;
    size_t max_avail = 0;

    // find the best fitting free block besides the last block, within any chunk
    for (int c = 0; c < alloc->n_chunks; ++c) {
        struct tallocr_chunk * chunk = alloc->chunks[c];
        size_t best_fit_size = SIZE_MAX;
        for (int i = 0; i < chunk->n_free_blocks - 1; i++) {
            struct free_block * block = &chunk->free_blocks[i];
            max_avail = MAX(max_avail, block->size);
            if (block->size >= size && block->size <= best_fit_size) {
                best_fit_chunk = c;
                best_fit_block = i;
                best_fit_size = block->size;
            }
        }
    }

    if (best_fit_block == -1) {
        // no suitable block found, try the last block (this may grow a chunks size)
        int64_t best_reuse = INT64_MIN;
        for (int c = 0; c < alloc->n_chunks; ++c) {
            struct tallocr_chunk * chunk = alloc->chunks[c];
            if (chunk->n_free_blocks > 0) {
                struct free_block * block = &chunk->free_blocks[chunk->n_free_blocks - 1];
                max_avail = MAX(max_avail, block->size);
                int64_t reuse_factor = chunk->max_size - block->offset - size;
                // reuse_factor < 0 : amount of extra memory that needs to be allocated
                // reuse_factor = 0 : allocated free space exactly matches tensor size
                // reuse_factor > 0 : superfluous memory that will remain unused
                bool better_reuse = best_reuse < 0 && reuse_factor > best_reuse;
                bool better_fit = reuse_factor >= 0 && reuse_factor < best_reuse;
                if (block->size >= size && (better_reuse || better_fit)) {
                    best_fit_chunk = c;
                    best_fit_block = chunk->n_free_blocks - 1;
                    best_reuse = reuse_factor;
                }
            }
        }
    }

    if (best_fit_block == -1) {
        // none of the existing chunks have enough space left
        best_fit_chunk = ggml_dyn_tallocr_new_chunk(alloc, size);
        best_fit_block = 0;
    }
    if (best_fit_chunk == -1) {
        // since the last chunk always has virtually endless memory, this should never happen
        GGML_LOG_ERROR("%s: not enough space in the buffer to allocate %zu bytes, largest block available %zu bytes\n",
            __func__, size, max_avail);
        GGML_ABORT("graph allocation: failed to reserve memory");
    }

    struct tallocr_chunk * chunk = alloc->chunks[best_fit_chunk];
    struct free_block    * block = &chunk->free_blocks[best_fit_block];
    struct buffer_address  addr  = {.chunk = best_fit_chunk, .offset = block->offset };
    block->offset += size;
    block->size -= size;
    if (block->size == 0) {
        // remove block if empty
        ggml_dyn_tallocr_remove_block(chunk, best_fit_block);
    }

    AT_PRINTF("block %d, offset %zu, chunk %d\n", best_fit_block, addr.offset, addr.chunk);

#ifdef GGML_ALLOCATOR_DEBUG
    add_allocated_tensor(alloc, addr, tensor);
    size_t cur_max = addr.offset + size;
    if (cur_max > chunk->max_size) {
        // sort allocated_tensors by chunk/offset
        for (int i = 0; i < 1024; i++) {
            for (int j = i + 1; j < 1024; j++) {
                if (ggml_buffer_address_less(alloc->allocated_tensors[j].addr, alloc->allocated_tensors[i].addr)) {
                    const struct ggml_tensor * tmp_tensor = alloc->allocated_tensors[i].tensor;
                    struct buffer_address tmp_addr = alloc->allocated_tensors[i].addr;
                    alloc->allocated_tensors[i].tensor = alloc->allocated_tensors[j].tensor;
                    alloc->allocated_tensors[i].addr = alloc->allocated_tensors[j].addr;
                    alloc->allocated_tensors[j].tensor = tmp_tensor;
                    alloc->allocated_tensors[j].addr = tmp_addr;
                }
            }
        }
        GGML_LOG_DEBUG("max_size[%d] = %.2f MB: tensors: ", addr.chunk, cur_max / 1024.0 / 1024.0);
        for (int i = 0; i < 1024; i++) {
            if (alloc->allocated_tensors[i].tensor) {
                GGML_LOG_DEBUG("%s [%d: %zx-%zx] (%.2f MB) ", alloc->allocated_tensors[i].tensor->name,
                    alloc->allocated_tensors[i].addr.chunk,
                    alloc->allocated_tensors[i].addr.offset,
                    alloc->allocated_tensors[i].addr.offset + ggml_nbytes(alloc->allocated_tensors[i].tensor),
                    ggml_nbytes(alloc->allocated_tensors[i].tensor) / 1024.0 / 1024.0);
            }
        }
        GGML_LOG_DEBUG("\n");
    }
#endif

    chunk->max_size = MAX(chunk->max_size, addr.offset + size);

    return addr;

    GGML_UNUSED(tensor);
}

// this is a very naive implementation, but for our case the number of free blocks should be very small
static void ggml_dyn_tallocr_free_bytes(struct ggml_dyn_tallocr * alloc, struct buffer_address addr, size_t size) {
    size = aligned_offset(NULL, size, alloc->alignment);

    struct tallocr_chunk * chunk = alloc->chunks[addr.chunk];

    // see if we can merge with an existing block
    for (int i = 0; i < chunk->n_free_blocks; i++) {
        struct free_block * block = &chunk->free_blocks[i];
        // check if ptr is at the end of the block
        if (block->offset + block->size == addr.offset) {
            block->size += size;
            // check if we can merge with the next block
            if (i < chunk->n_free_blocks - 1) {
                struct free_block * next = &chunk->free_blocks[i+1];
                if (block->offset + block->size == next->offset) {
                    block->size += next->size;
                    ggml_dyn_tallocr_remove_block(chunk, i+1);
                }
            }
            return;
        }
        // check if ptr is at the beginning of the block
        if (addr.offset + size == block->offset) {
            block->offset = addr.offset;
            block->size += size;
            // check if we can merge with the previous block
            if (i > 0) {
                struct free_block * prev = &chunk->free_blocks[i-1];
                if (prev->offset + prev->size == block->offset) {
                    prev->size += block->size;
                    ggml_dyn_tallocr_remove_block(chunk, i);
                }
            }
            return;
        }
    }
    // otherwise, add a new block
    ggml_dyn_tallocr_insert_block(chunk, addr.offset, size);
}

static void ggml_dyn_tallocr_reset(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; i++) {
        free(alloc->chunks[i]);
        alloc->chunks[i] = NULL;
    }
    alloc->n_chunks = 0;

#ifdef GGML_ALLOCATOR_DEBUG
    for (int i = 0; i < 1024; i++) {
        alloc->allocated_tensors[i].tensor = NULL;
    }
#endif
}

static struct ggml_dyn_tallocr * ggml_dyn_tallocr_new(size_t alignment, size_t max_buffer_size) {
    struct ggml_dyn_tallocr * alloc = (struct ggml_dyn_tallocr *)malloc(sizeof(struct ggml_dyn_tallocr));

    *alloc = (struct ggml_dyn_tallocr) {
        /*.alignment      = */ alignment,
        /*.max_chunk_size = */ MIN(max_buffer_size, SIZE_MAX/2), // clamp to avoid overflows
        /*.chunks         = */ {NULL},
        /*.n_chunks       = */ 0,
#ifdef GGML_ALLOCATOR_DEBUG
        /*.allocated_tensors = */ {{0}},
#endif
    };

    ggml_dyn_tallocr_reset(alloc);

    return alloc;
}

static void ggml_dyn_tallocr_free(struct ggml_dyn_tallocr * alloc) {
    for (int i = 0; i < alloc->n_chunks; ++i) {
        free(alloc->chunks[i]);
    }
    free(alloc);
}

static size_t ggml_dyn_tallocr_max_size(struct ggml_dyn_tallocr * alloc, int chunk) {
    return chunk < alloc->n_chunks ? alloc->chunks[chunk]->max_size : 0;
}


// virtual buffer with contiguous memory range, split into multiple backend buffers (chunks)

struct vbuffer {
    ggml_backend_buffer_t chunks[GGML_VBUFFER_MAX_CHUNKS];
};

static void ggml_vbuffer_free(struct vbuffer * buf) {
    if (buf == NULL) {
        return;
    }
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS; ++i) {
        ggml_backend_buffer_free(buf->chunks[i]);
    }
    free(buf);
}

static size_t ggml_vbuffer_chunk_size(struct vbuffer * buf, int chunk) {
    return buf->chunks[chunk] ? ggml_backend_buffer_get_size(buf->chunks[chunk]) : 0;
}

static size_t ggml_vbuffer_size(struct vbuffer * buf) {
    size_t size = 0;
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        size += ggml_backend_buffer_get_size(buf->chunks[i]);
    }
    return size;
}

static struct vbuffer * ggml_vbuffer_alloc(ggml_backend_buffer_type_t buft, const struct ggml_dyn_tallocr * talloc,
        enum ggml_backend_buffer_usage usage, size_t host_prefault_page_size) {
    struct vbuffer * buf = (struct vbuffer *)calloc(1, sizeof(struct vbuffer));
    if (buf == NULL) {
        return NULL;
    }

    for (int n = 0; n < talloc->n_chunks; n++) {
        size_t chunk_size = talloc->chunks[n]->max_size;
        buf->chunks[n] = ggml_backend_buft_alloc_buffer(buft, chunk_size);
        if (buf->chunks[n] == NULL) {
            ggml_vbuffer_free(buf);
            return NULL;
        }
        ggml_backend_buffer_set_usage(buf->chunks[n], usage);
        // This chunk is freshly owned and has no initialized tensor contents.
        // Charge every host page while its caller still holds admission room;
        // touching a reused buffer later could corrupt inputs or weights.
        if (host_prefault_page_size && usage == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                ggml_backend_buffer_is_host(buf->chunks[n]) &&
                ggml_backend_buffer_get_usage(buf->chunks[n]) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size = ggml_backend_buffer_get_size(buf->chunks[n]);
            volatile unsigned char * base = (volatile unsigned char *)ggml_backend_buffer_get_base(buf->chunks[n]);
            if (size && base == NULL) {
                ggml_vbuffer_free(buf);
                return NULL;
            }
            for (size_t offset = 0; offset < size;) {
                base[offset] = 0;
                if (size - offset <= host_prefault_page_size) { break; }
                offset += host_prefault_page_size;
            }
            if (size) { base[size - 1] = 0; }
        }
    }
    return buf;
}

static void ggml_vbuffer_tensor_alloc(struct vbuffer * buf, struct ggml_tensor * tensor, struct buffer_address buf_addr) {
    void * base = ggml_backend_buffer_get_base(buf->chunks[buf_addr.chunk]);
    void * addr = (char *)base + buf_addr.offset;
    ggml_backend_tensor_alloc(buf->chunks[buf_addr.chunk], tensor, addr);
}

static void ggml_vbuffer_reset(struct vbuffer * buf) {
    for (int i = 0; i < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[i]; ++i) {
        ggml_backend_buffer_reset(buf->chunks[i]);
    }
}


/////////////////////////////////////

// graph allocator

#define GGML_GALLOCR_WAVE_DEFER_MAX_TENSOR_BYTES (4ULL << 20)
#define GGML_GALLOCR_WAVE_DEFER_MAX_TOTAL_BYTES  (8ULL << 20)

struct hash_node {
    int n_children;
    int n_views;
    int buffer_id;
    struct buffer_address addr;
    bool allocated;
    int min_free_node;  // defer freeing until after graph node index min_free_node
    bool deferred_free; // refcount reached 0 while min_free_node > current node
    bool wave_deferred; // refcount reached 0 in current wave; freed on next wave boundary
    int write_wave;     // wave id in which this tensor's buffer was last written (0 = none)
};

struct tensor_alloc {
    int buffer_id;
    struct buffer_address addr;
    size_t size_max; // 0 = pre-allocated, unused, or view
};

struct leaf_alloc {
    struct tensor_alloc leaf;
};

struct node_alloc {
    struct tensor_alloc dst;
    struct tensor_alloc src[GGML_MAX_SRC];
};

struct ggml_gallocr {
    size_t host_prefault_page_size;
    bool auto_reserve;
    uint64_t buffer_epoch;
    ggml_backend_buffer_type_t * bufts; // [n_buffers]
    struct vbuffer ** buffers; // [n_buffers]
    struct ggml_dyn_tallocr ** buf_tallocs; // [n_buffers]
    int n_buffers;

    struct ggml_hash_set hash_set;
    struct hash_node * hash_values; // [hash_set.size]

    struct node_alloc * node_allocs; // [n_nodes]
    int n_nodes;

    struct leaf_alloc * leaf_allocs; // [n_leafs]
    int n_leafs;
};

ggml_gallocr_t ggml_gallocr_new_n(ggml_backend_buffer_type_t * bufts, int n_bufs) {
    ggml_gallocr_t galloc = (ggml_gallocr_t)calloc(1, sizeof(struct ggml_gallocr));
    GGML_ASSERT(galloc != NULL);

    galloc->bufts = calloc(n_bufs, sizeof(ggml_backend_buffer_type_t));
    GGML_ASSERT(galloc->bufts != NULL);

    galloc->buffers = calloc(n_bufs, sizeof(struct vbuffer *));
    GGML_ASSERT(galloc->buffers != NULL);

    galloc->buf_tallocs = calloc(n_bufs, sizeof(struct ggml_dyn_tallocr *));
    GGML_ASSERT(galloc->buf_tallocs != NULL);

    for (int i = 0; i < n_bufs; i++) {
        galloc->bufts[i] = bufts[i];
        galloc->buffers[i] = NULL;

        // check if the same buffer type is used multiple times and reuse the same allocator
        for (int j = 0; j < i; j++) {
            if (bufts[i] == bufts[j]) {
                galloc->buf_tallocs[i] = galloc->buf_tallocs[j];
                break;
            }
        }

        if (galloc->buf_tallocs[i] == NULL) {
            size_t alignment = ggml_backend_buft_get_alignment(bufts[i]);
            if (!ggml_backend_buft_is_host(bufts[i]) && ggml_backend_buft_is_host_accessible(bufts[i]) && alignment < 128) {
                // Separate tensors in unified-memory device compute buffers by at least one cache line
                // so concurrent CPU/GPU split overlap cannot false-share adjacent tensors.
                alignment = 128;
            }
            size_t max_size = ggml_backend_buft_get_max_size(bufts[i]);
            galloc->buf_tallocs[i] = ggml_dyn_tallocr_new(alignment, max_size);
        }
    }
    galloc->auto_reserve = true;
    galloc->n_buffers = n_bufs;

    return galloc;
}

ggml_gallocr_t ggml_gallocr_new(ggml_backend_buffer_type_t buft) {
    return ggml_gallocr_new_n(&buft, 1);
}

void ggml_gallocr_set_host_prefault(ggml_gallocr_t galloc, size_t page_size) {
    GGML_ASSERT(galloc != NULL);
    GGML_ASSERT(page_size == 0 || (page_size >= 4096 && page_size <= 65536 && (page_size & (page_size - 1)) == 0));
    galloc->host_prefault_page_size = page_size;
}

void ggml_gallocr_free(ggml_gallocr_t galloc) {
    if (galloc == NULL) {
        return;
    }

    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers != NULL) {
            // skip if already freed
            bool freed = false;
            for (int j = 0; j < i; j++) {
                if (galloc->buffers[j] == galloc->buffers[i]) {
                    freed = true;
                    break;
                }
            }
            if (!freed) {
                ggml_vbuffer_free(galloc->buffers[i]);
            }
        }
        if (galloc->buf_tallocs != NULL) {
            // skip if already freed
            bool freed = false;
            for (int j = 0; j < i; j++) {
                if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                    freed = true;
                    break;
                }
            }
            if (!freed) {
                ggml_dyn_tallocr_free(galloc->buf_tallocs[i]);
            }
        }
    }

    ggml_hash_set_free(&galloc->hash_set);
    free(galloc->hash_values);
    free(galloc->bufts);
    free(galloc->buffers);
    free(galloc->buf_tallocs);
    free(galloc->node_allocs);
    free(galloc->leaf_allocs);
    free(galloc);
}

typedef struct ggml_gallocr * ggml_gallocr_t;

static struct hash_node * ggml_gallocr_hash_get(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    size_t i = ggml_hash_find_or_insert(&galloc->hash_set, t);
    return &galloc->hash_values[i];
}

static bool ggml_gallocr_is_own(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return ggml_gallocr_hash_get(galloc, t)->allocated;
}

static bool ggml_gallocr_is_allocated(ggml_gallocr_t galloc, struct ggml_tensor * t) {
    return t->data != NULL // tensor data already set externally
        || t->buffer // tensor on external buffer (but not yet allocated)
        || ggml_gallocr_is_own(galloc, t); // tensor will be allocated by galloc
}

// free the extra space at the end if the new tensor is smaller
static void ggml_gallocr_free_extra_space(ggml_gallocr_t galloc, struct ggml_tensor * node, struct ggml_tensor * parent) {
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);

    size_t parent_size = ggml_backend_buft_get_alloc_size(galloc->bufts[p_hn->buffer_id], parent);
    size_t node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);

    GGML_ASSERT(parent_size >= node_size);

    // note: we want after the freeing the chunks to continue to be aligned
    struct ggml_dyn_tallocr * p_alloc = galloc->buf_tallocs[p_hn->buffer_id];
    parent_size = aligned_offset(NULL, parent_size, p_alloc->alignment);
    node_size = aligned_offset(NULL, node_size, p_alloc->alignment);

    if (parent_size > node_size) {
        struct buffer_address p_addr = p_hn->addr;
        p_addr.offset += node_size;
        size_t extra_size = parent_size - node_size;
        AT_PRINTF("freeing extra %zu bytes from parent %s for %s\n", extra_size, parent->name, node->name);
        ggml_dyn_tallocr_free_bytes(p_alloc, p_addr, extra_size);
    }
}

static void ggml_gallocr_allocate_node(ggml_gallocr_t galloc, struct ggml_tensor * node, int buffer_id, int cur_node_idx) {
    GGML_ASSERT(buffer_id >= 0);
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);

    if (!ggml_gallocr_is_allocated(galloc, node) && !ggml_impl_is_view(node)) {
        hn->allocated = true;
        assert(hn->addr.offset == 0);

        // try to reuse a parent's buffer (inplace)
        if (ggml_op_can_inplace(node->op)) {
            for (int i = 0; i < GGML_MAX_SRC; i++) {
                struct ggml_tensor * parent = node->src[i];
                if (parent == NULL) {
                    continue;
                }

                // if the node's data is external, then we cannot re-use it
                if (!ggml_gallocr_is_own(galloc, parent)) {
                    AT_PRINTF("not reusing parent %s for %s as %p is external\n", parent->name, node->name, parent->data);
                    continue;
                }

                // outputs cannot be reused
                if (parent->flags & GGML_TENSOR_FLAG_OUTPUT || (parent->view_src != NULL && parent->view_src->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    AT_PRINTF("not reusing parent %s for %s as it is an output\n", parent->name, node->name);
                    continue;
                }

                if (!ggml_are_same_layout(node, parent)) {
                    AT_PRINTF("not reusing parent %s for %s as layouts are different\n", parent->name, node->name);
                    continue;
                }

                struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
                if ((!ggml_backend_buft_is_host(galloc->bufts[p_hn->buffer_id]) ||
                     !ggml_backend_buft_is_host(galloc->bufts[buffer_id])) &&
                    galloc->buf_tallocs[p_hn->buffer_id] != galloc->buf_tallocs[buffer_id]) {
                    AT_PRINTF("not reusing parent %s for %s as buffer types are different\n", parent->name, node->name);
                    continue;
                }
                if (p_hn->n_children == 1 && p_hn->n_views == 0) {
                    if (ggml_impl_is_view(parent)) {
                        struct ggml_tensor * view_src = parent->view_src;
                        struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                        if (view_src_hn->n_views == 1 && view_src_hn->n_children == 0 && view_src->data == parent->data) {
                            AT_PRINTF("reusing view parent %s (%s) for %s\n", parent->name, view_src->name, node->name);
                            assert(view_src_hn->addr.chunk == p_hn->addr.chunk && view_src_hn->addr.offset == p_hn->addr.offset);
                            hn->buffer_id = p_hn->buffer_id;
                            hn->addr = p_hn->addr;
                            p_hn->allocated = false; // avoid freeing the parent
                            view_src_hn->allocated = false;
                            ggml_gallocr_free_extra_space(galloc, node, view_src);
                            return;
                        }
                    } else {
                        if (p_hn->min_free_node > 0) {
                            if (cur_node_idx < 0 || cur_node_idx == p_hn->min_free_node) {
                                // Do not let the final node of a pinned subgraph overwrite a pinned input in place.
                                continue;
                            }
                            if (cur_node_idx < p_hn->min_free_node) {
                                // Keep the entire pinned allocation intact when an intermediate op reuses it in place.
                                size_t parent_size = ggml_backend_buft_get_alloc_size(galloc->bufts[p_hn->buffer_id], parent);
                                size_t node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], node);
                                if (parent_size != node_size) {
                                    continue;
                                }
                            }
                        }
                        AT_PRINTF("reusing parent %s for %s\n", parent->name, node->name);
                        hn->buffer_id = p_hn->buffer_id;
                        hn->addr = p_hn->addr;
                        p_hn->allocated = false; // avoid freeing the parent
                        if (p_hn->min_free_node > cur_node_idx) {
                            if (hn->min_free_node < p_hn->min_free_node) {
                                hn->min_free_node = p_hn->min_free_node;
                            }
                            p_hn->min_free_node = 0;
                        }
                        ggml_gallocr_free_extra_space(galloc, node, parent);
                        return;
                    }
                }
            }
        }
        // allocate tensor from the buffer
        struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
        ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
        size_t size = ggml_backend_buft_get_alloc_size(buft, node);
        hn->buffer_id = buffer_id;
        hn->addr = ggml_dyn_tallocr_alloc(alloc, size, node);
    }
}

static void ggml_gallocr_free_node(ggml_gallocr_t galloc, struct ggml_tensor * node) {
    // graph outputs are never freed
    if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
        AT_PRINTF("not freeing output %s\n", node->name);
        return;
    }

    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    int buffer_id = hn->buffer_id;
    struct ggml_dyn_tallocr * alloc = galloc->buf_tallocs[buffer_id];
    ggml_backend_buffer_type_t buft = galloc->bufts[buffer_id];
    size_t size = ggml_backend_buft_get_alloc_size(buft, node);

    AT_PRINTF("%s: freeing %s at {chunk=%d, offset=%zu} (%zu bytes) - n_free_blocks = %d\n",
        __func__, node->name, hn->addr.chunk, hn->addr.offset, size, alloc->chunks[hn->addr.chunk]->n_free_blocks);
#ifdef GGML_ALLOCATOR_DEBUG
    remove_allocated_tensor(alloc, hn->addr, node);
#endif

    ggml_dyn_tallocr_free_bytes(alloc, hn->addr, size);
    hn->allocated = false;
}

struct deferred_free_list {
    struct ggml_tensor ** items;
    int n_items;
    int capacity;
    struct ggml_tensor * inline_buf[16];
};

static void ggml_gallocr_deferred_init(struct deferred_free_list * list) {
    list->items = list->inline_buf;
    list->n_items = 0;
    list->capacity = (int) (sizeof(list->inline_buf) / sizeof(list->inline_buf[0]));
}

static void ggml_gallocr_deferred_free(struct deferred_free_list * list) {
    if (list->items != list->inline_buf) {
        free(list->items);
    }
    list->items = list->inline_buf;
    list->n_items = 0;
    list->capacity = (int) (sizeof(list->inline_buf) / sizeof(list->inline_buf[0]));
}

static void ggml_gallocr_deferred_push(struct deferred_free_list * list, struct ggml_tensor * tensor) {
    if (list->n_items >= list->capacity) {
        int new_cap = list->capacity * 2;
        struct ggml_tensor ** next = (struct ggml_tensor **) malloc(sizeof(struct ggml_tensor *) * (size_t) new_cap);
        GGML_ASSERT(next != NULL);
        memcpy(next, list->items, sizeof(struct ggml_tensor *) * (size_t) list->n_items);
        if (list->items != list->inline_buf) {
            free(list->items);
        }
        list->items = next;
        list->capacity = new_cap;
    }
    list->items[list->n_items++] = tensor;
}

static void ggml_gallocr_flush_wave_deferred(
        ggml_gallocr_t galloc,
        struct deferred_free_list * wave_deferred,
        size_t * wave_deferred_bytes) {
    for (int d = 0; d < wave_deferred->n_items; d++) {
        struct ggml_tensor * dt = wave_deferred->items[d];
        struct hash_node * d_hn = ggml_gallocr_hash_get(galloc, dt);
        d_hn->wave_deferred = false;
        if (d_hn->allocated && d_hn->n_children == 0 && d_hn->n_views == 0) {
            ggml_gallocr_free_node(galloc, dt);
        }
    }
    wave_deferred->n_items = 0;
    *wave_deferred_bytes = 0;
}

static void ggml_gallocr_maybe_wave_free_node(
        ggml_gallocr_t galloc,
        struct ggml_tensor * node,
        struct deferred_free_list * wave_deferred,
        size_t * wave_deferred_bytes) {
    if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
        AT_PRINTF("not freeing output %s\n", node->name);
        return;
    }

    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    if (!hn->allocated) {
        return;
    }

    // Only defer frees on device (non-host) buffers where GPU backends execute
    // independent sibling ops concurrently within a wave (e.g. Metal concurrent
    // encoders). Host/CPU buffers execute nodes strictly sequentially.
    if (wave_deferred != NULL && !ggml_backend_buft_is_host(galloc->bufts[hn->buffer_id])) {
        const size_t tensor_bytes = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);
        if (tensor_bytes <= GGML_GALLOCR_WAVE_DEFER_MAX_TENSOR_BYTES &&
            *wave_deferred_bytes + tensor_bytes <= GGML_GALLOCR_WAVE_DEFER_MAX_TOTAL_BYTES) {
            if (!hn->wave_deferred) {
                hn->wave_deferred = true;
                ggml_gallocr_deferred_push(wave_deferred, node);
                *wave_deferred_bytes += tensor_bytes;
            }
            return;
        }
    }

    ggml_gallocr_free_node(galloc, node);
}

static void ggml_gallocr_maybe_free_node(
        ggml_gallocr_t galloc,
        struct ggml_tensor * node,
        int cur_node_idx,
        struct deferred_free_list * deferred,
        struct deferred_free_list * wave_deferred,
        size_t * wave_deferred_bytes) {
    if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
        AT_PRINTF("not freeing output %s\n", node->name);
        return;
    }

    struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
    if (!hn->allocated) {
        return;
    }

    if (hn->min_free_node > cur_node_idx) {
        if (!hn->deferred_free) {
            hn->deferred_free = true;
            ggml_gallocr_deferred_push(deferred, node);
        }
        return;
    }

    ggml_gallocr_maybe_wave_free_node(galloc, node, wave_deferred, wave_deferred_bytes);
}

static void ggml_gallocr_pin_tensor_until(ggml_gallocr_t galloc, struct ggml_tensor * tensor, int end_idx) {
    if (tensor == NULL || end_idx <= 0) {
        return;
    }
    while (tensor->view_src != NULL) {
        tensor = tensor->view_src;
    }
    if (tensor->data != NULL || tensor->buffer != NULL) {
        return;
    }
    struct hash_node * hn = ggml_gallocr_hash_get(galloc, tensor);
    if (hn->min_free_node < end_idx) {
        hn->min_free_node = end_idx;
    }
}

// Match a fusable multi-row TOPK_MOE router subgraph starting at graph->nodes[start].
// GPU backends (CUDA, Metal, Vulkan) fuse this subgraph into one multi-row kernel that
// reads logits (and optional bias) across concurrent rows while writing ids and weights.
// Pinning the subgraph inputs (and ids) until end_idx stops gallocr from freeing logits/bias
// mid-subgraph and reusing that range for ids or weights, eliminating offset-sensitive
// fusion-guard fallbacks across backends.
static bool ggml_gallocr_match_topk_moe(
        const struct ggml_cgraph * graph,
        int start,
        struct ggml_tensor ** out_logits,
        struct ggml_tensor ** out_bias,
        struct ggml_tensor ** out_ids,
        int * out_end_idx) {
    const int n_nodes = graph->n_nodes;
    struct ggml_tensor * const * nodes = graph->nodes;
    struct ggml_tensor * first = nodes[start];

    bool delayed = false;
    int cur = start;
    struct ggml_tensor * logits = NULL;
    struct ggml_tensor * probs = NULL;
    struct ggml_tensor * probs_3d = NULL;
    struct ggml_tensor * bias = NULL;
    struct ggml_tensor * sel_probs = NULL;

    if (first->op == GGML_OP_SOFT_MAX) {
        if (first->src[1] != NULL || first->src[2] != NULL) {
            return false;
        }
        logits = first->src[0];
        probs = first;
        cur = start + 1;
    } else if (first->op == GGML_OP_UNARY) {
        const enum ggml_unary_op uop = ggml_get_unary_op(first);
        if (uop == GGML_UNARY_OP_SIGMOID) {
            logits = first->src[0];
            probs = first;
            cur = start + 1;
        } else if (uop == GGML_UNARY_OP_SOFTPLUS) {
            if (start + 1 >= n_nodes ||
                nodes[start + 1]->op != GGML_OP_SQRT ||
                nodes[start + 1]->src[0] != first) {
                return false;
            }
            logits = first->src[0];
            probs = nodes[start + 1];
            cur = start + 2;
        } else {
            return false;
        }
    } else if (first->op == GGML_OP_ARGSORT) {
        delayed = true;
        logits = first->src[0];
        probs = logits;
        sel_probs = logits;
        cur = start;
    } else if (first->op == GGML_OP_ADD) {
        if (start + 1 >= n_nodes || nodes[start + 1]->op != GGML_OP_ARGSORT) {
            return false;
        }
        delayed = true;
        if (first->src[0] != NULL && ggml_nrows(first->src[0]) > 1) {
            logits = first->src[0];
            bias = first->src[1];
        } else {
            logits = first->src[1];
            bias = first->src[0];
        }
        probs = logits;
        sel_probs = first;
        cur = start + 1;
    } else {
        return false;
    }

    // Single-row TOPK_MOE loads the entire row before writing outputs, so only multi-row
    // subgraphs have cross-row aliasing hazards.
    if (logits == NULL || ggml_nrows(logits) <= 1) {
        return false;
    }

    if (!delayed) {
        if (cur >= n_nodes || nodes[cur]->op != GGML_OP_RESHAPE || nodes[cur]->src[0] != probs) {
            return false;
        }
        probs_3d = nodes[cur++];

        sel_probs = probs;
        if (cur < n_nodes && nodes[cur]->op == GGML_OP_ADD &&
            (nodes[cur]->src[0] == probs || nodes[cur]->src[1] == probs)) {
            bias = (nodes[cur]->src[0] == probs) ? nodes[cur]->src[1] : nodes[cur]->src[0];
            sel_probs = nodes[cur++];
        }
    }

    // ARGSORT(DESC) -> VIEW(ids) -> GET_ROWS
    if (cur + 2 >= n_nodes) {
        return false;
    }

    struct ggml_tensor * argsort = nodes[cur];
    if (argsort->op != GGML_OP_ARGSORT || argsort->src[0] != sel_probs ||
        ggml_get_op_params_i32(argsort, 0) != GGML_SORT_ORDER_DESC) {
        return false;
    }
    cur++;

    struct ggml_tensor * ids = nodes[cur];
    if (ids->op != GGML_OP_VIEW || ids->src[0] != argsort) {
        return false;
    }
    cur++;

    struct ggml_tensor * get_rows = nodes[cur];
    if (get_rows->op != GGML_OP_GET_ROWS || get_rows->src[1] != ids) {
        return false;
    }
    if (probs_3d != NULL) {
        if (get_rows->src[0] != probs_3d) {
            return false;
        }
    } else {
        const struct ggml_tensor * gr_src0 = get_rows->src[0];
        if (gr_src0 == NULL || gr_src0->op != GGML_OP_RESHAPE) {
            return false;
        }
        if (gr_src0->src[0] != logits) {
            // Backend graph_optimize may move a delayed-softmax bias ADD earlier than ARGSORT.
            if (bias == NULL && logits->op == GGML_OP_ADD &&
                (logits->src[0] == gr_src0->src[0] || logits->src[1] == gr_src0->src[0])) {
                bias = (logits->src[0] == gr_src0->src[0]) ? logits->src[1] : logits->src[0];
                logits = gr_src0->src[0];
            } else {
                return false;
            }
        }
    }

    struct ggml_tensor * weights = get_rows;
    cur++;

    // Delayed softmax: RESHAPE(2D) -> SOFT_MAX -> RESHAPE(3D)
    if (delayed) {
        if (cur + 2 >= n_nodes) {
            return false;
        }
        struct ggml_tensor * r1 = nodes[cur + 0];
        struct ggml_tensor * sm = nodes[cur + 1];
        struct ggml_tensor * r2 = nodes[cur + 2];
        if (r1->op != GGML_OP_RESHAPE || r1->src[0] != weights ||
            sm->op != GGML_OP_SOFT_MAX || sm->src[0] != r1 ||
            sm->src[1] != NULL || sm->src[2] != NULL ||
            r2->op != GGML_OP_RESHAPE || r2->src[0] != sm) {
            return false;
        }
        weights = r2;
        cur += 3;
    }

    // Optional normalization: RESHAPE(2D) -> SUM_ROWS -> (CLAMP | SCALE) -> DIV -> RESHAPE(3D)
    if (cur + 4 < n_nodes && nodes[cur]->op == GGML_OP_RESHAPE && nodes[cur]->src[0] == weights) {
        struct ggml_tensor * n0 = nodes[cur + 0];
        struct ggml_tensor * n1 = nodes[cur + 1];
        struct ggml_tensor * n2 = nodes[cur + 2];
        struct ggml_tensor * n3 = nodes[cur + 3];
        struct ggml_tensor * n4 = nodes[cur + 4];
        if (n1->op == GGML_OP_SUM_ROWS && n1->src[0] == n0 &&
            (n2->op == GGML_OP_CLAMP || n2->op == GGML_OP_SCALE) && n2->src[0] == n1 &&
            n3->op == GGML_OP_DIV && n3->src[0] == n0 && n3->src[1] == n2 &&
            n4->op == GGML_OP_RESHAPE && n4->src[0] == n3) {
            weights = n4;
            cur += 5;
        }
    }

    // Optional final SCALE
    if (cur < n_nodes && nodes[cur]->op == GGML_OP_SCALE && nodes[cur]->src[0] == weights) {
        weights = nodes[cur];
        cur++;
    }

    *out_logits = logits;
    *out_bias = bias;
    *out_ids = ids;
    *out_end_idx = cur - 1;
    return true;
}

static bool ggml_gallocr_match_mul_mat_id_glu(
        const struct ggml_cgraph * graph,
        int start,
        struct ggml_tensor ** out_w0,
        struct ggml_tensor ** out_w1,
        struct ggml_tensor ** out_x,
        struct ggml_tensor ** out_ids,
        int * out_end_idx) {
    const int n_nodes = graph->n_nodes;
    struct ggml_tensor * const * nodes = graph->nodes;
    struct ggml_tensor * first = nodes[start];
    if (first->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }

    struct ggml_tensor * ids = first->src[2];
    if (ids == NULL || ids->ne[1] < 1 || ids->ne[1] >= 32) {
        return false;
    }

    // Pattern A1: { MUL_MAT_ID, MUL_MAT_ID, GLU } in either (gate, up) or (up, gate) order.
    if (start + 2 < n_nodes &&
        nodes[start + 1]->op == GGML_OP_MUL_MAT_ID &&
        nodes[start + 2]->op == GGML_OP_GLU) {
        struct ggml_tensor * m1 = nodes[start + 1];
        struct ggml_tensor * glu = nodes[start + 2];
        if (first->src[1] == m1->src[1] &&
            first->src[2] == m1->src[2] &&
            ((glu->src[0] == first && glu->src[1] == m1) ||
             (glu->src[0] == m1    && glu->src[1] == first))) {
            *out_w0 = first->src[0];
            *out_w1 = m1->src[0];
            *out_x = first->src[1];
            *out_ids = ids;
            *out_end_idx = start + 2;
            return true;
        }
    }

    // Pattern A2: merged gate_up { MUL_MAT_ID, VIEW, VIEW, GLU }.
    if (start + 3 < n_nodes &&
        nodes[start + 1]->op == GGML_OP_VIEW &&
        nodes[start + 2]->op == GGML_OP_VIEW &&
        nodes[start + 3]->op == GGML_OP_GLU) {
        struct ggml_tensor * v0 = nodes[start + 1];
        struct ggml_tensor * v1 = nodes[start + 2];
        struct ggml_tensor * glu = nodes[start + 3];
        if (v0->src[0] == first && v1->src[0] == first &&
            ((glu->src[0] == v0 && glu->src[1] == v1) ||
             (glu->src[0] == v1 && glu->src[1] == v0))) {
            *out_w0 = first->src[0];
            *out_w1 = NULL;
            *out_x = first->src[1];
            *out_ids = ids;
            *out_end_idx = start + 3;
            return true;
        }
    }

    // Pattern A2': merged gate_up directly into single-input GLU { MUL_MAT_ID, GLU }.
    if (start + 1 < n_nodes && nodes[start + 1]->op == GGML_OP_GLU) {
        struct ggml_tensor * glu = nodes[start + 1];
        if (glu->src[0] == first && glu->src[1] == NULL) {
            *out_w0 = first->src[0];
            *out_w1 = NULL;
            *out_x = first->src[1];
            *out_ids = ids;
            *out_end_idx = start + 1;
            return true;
        }
    }

    return false;
}

static bool ggml_gallocr_is_reduce_view(
        const struct ggml_tensor * v,
        const struct ggml_tensor * weighted,
        const struct ggml_tensor * down,
        int j) {
    return v != NULL &&
        v->op == GGML_OP_VIEW &&
        v->src[0] == weighted &&
        v->view_src == weighted &&
        v->ne[0] == down->ne[0] &&
        v->ne[1] == down->ne[2] &&
        v->view_offs == (size_t) j * weighted->nb[1];
}

static bool ggml_gallocr_is_reduce_add(
        const struct ggml_tensor * add,
        const struct ggml_tensor * a,
        const struct ggml_tensor * b) {
    return add != NULL &&
        add->op == GGML_OP_ADD &&
        ((add->src[0] == a && add->src[1] == b) ||
         (add->src[1] == a && add->src[0] == b));
}

static bool ggml_gallocr_match_mul_mat_id_reduce(
        const struct ggml_cgraph * graph,
        int start,
        struct ggml_tensor ** out_w,
        struct ggml_tensor ** out_act,
        struct ggml_tensor ** out_ids,
        struct ggml_tensor ** out_probs,
        int * out_end_idx) {
    const int n_nodes = graph->n_nodes;
    struct ggml_tensor * const * nodes = graph->nodes;
    struct ggml_tensor * down = nodes[start];
    if (down->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }

    struct ggml_tensor * ids = down->src[2];
    if (ids == NULL || ids->ne[1] < 1 || ids->ne[1] >= 32) {
        return false;
    }

    int cur = start + 1;
    struct ggml_tensor * probs = NULL;
    struct ggml_tensor * weighted = down;
    if (cur < n_nodes && nodes[cur]->op == GGML_OP_MUL &&
        (nodes[cur]->src[0] == down || nodes[cur]->src[1] == down)) {
        struct ggml_tensor * cand = (nodes[cur]->src[0] == down) ? nodes[cur]->src[1] : nodes[cur]->src[0];
        if (cand != NULL &&
            cand->ne[0] == 1 &&
            cand->ne[1] == down->ne[1] &&
            cand->ne[2] == down->ne[2] &&
            cand->ne[3] == 1) {
            probs = cand;
            weighted = nodes[cur];
            cur++;
        }
    }

    const int64_t k = down->ne[1];
    bool matched_reduce = false;
    int reduce_end = -1;

    if (k >= 2 && k <= 64 && cur + (int) (2 * k - 1) <= n_nodes &&
        ggml_gallocr_is_reduce_view(nodes[cur], weighted, down, 0) &&
        ggml_gallocr_is_reduce_view(nodes[cur + 1], weighted, down, 1)) {
        if (k == 2) {
            if (ggml_gallocr_is_reduce_add(nodes[cur + 2], nodes[cur], nodes[cur + 1])) {
                matched_reduce = true;
                reduce_end = cur + 2;
            }
        } else if (nodes[cur + 2]->op == GGML_OP_VIEW) {
            int n_views = 0;
            while (cur + n_views < n_nodes &&
                   nodes[cur + n_views]->op == GGML_OP_VIEW &&
                   nodes[cur + n_views]->src[0] == weighted) {
                n_views++;
            }
            if (n_views == (int) k) {
                bool ok = true;
                for (int j = 2; j < (int) k; j++) {
                    if (!ggml_gallocr_is_reduce_view(nodes[cur + j], weighted, down, j)) {
                        ok = false;
                        break;
                    }
                }
                struct ggml_tensor * acc = nodes[cur];
                for (int j = 1; ok && j < (int) k; j++) {
                    struct ggml_tensor * add = nodes[cur + (int) k + j - 1];
                    if (!ggml_gallocr_is_reduce_add(add, acc, nodes[cur + j])) {
                        ok = false;
                        break;
                    }
                    acc = add;
                }
                if (ok) {
                    matched_reduce = true;
                    reduce_end = cur + (int) (2 * k - 1) - 1;
                }
            }
        } else if (nodes[cur + 2]->op == GGML_OP_ADD) {
            if (ggml_gallocr_is_reduce_add(nodes[cur + 2], nodes[cur], nodes[cur + 1])) {
                bool ok = true;
                struct ggml_tensor * acc = nodes[cur + 2];
                for (int j = 2; j < (int) k; j++) {
                    struct ggml_tensor * vj = nodes[cur + 2 * j - 1];
                    struct ggml_tensor * addj = nodes[cur + 2 * j];
                    if (!ggml_gallocr_is_reduce_view(vj, weighted, down, j) ||
                        !ggml_gallocr_is_reduce_add(addj, acc, vj)) {
                        ok = false;
                        break;
                    }
                    acc = addj;
                }
                if (ok) {
                    matched_reduce = true;
                    reduce_end = cur + (int) (2 * k - 1) - 1;
                }
            }
        }
    }

    if (matched_reduce) {
        *out_w = down->src[0];
        *out_act = down->src[1];
        *out_ids = ids;
        *out_probs = probs;
        *out_end_idx = reduce_end;
        return true;
    }

    if (probs != NULL && ids->ne[1] >= 2) {
        *out_w = down->src[0];
        *out_act = down->src[1];
        *out_ids = ids;
        *out_probs = probs;
        *out_end_idx = start + 1;
        return true;
    }

    return false;
}

static bool ggml_gallocr_match_mul_mat_glu(
        const struct ggml_cgraph * graph,
        int start,
        struct ggml_tensor ** out_w0,
        struct ggml_tensor ** out_w1,
        struct ggml_tensor ** out_x,
        int * out_end_idx) {
    if (start + 2 >= graph->n_nodes) {
        return false;
    }
    struct ggml_tensor * m0  = graph->nodes[start + 0];
    struct ggml_tensor * m1  = graph->nodes[start + 1];
    struct ggml_tensor * glu = graph->nodes[start + 2];
    if (m0->op != GGML_OP_MUL_MAT || m1->op != GGML_OP_MUL_MAT || glu->op != GGML_OP_GLU) {
        return false;
    }
    if (m0->src[1] == NULL || m0->src[1] != m1->src[1] ||
        m0->src[1]->ne[1] < 1 || m0->src[1]->ne[1] > 4 ||
        m0->src[1]->ne[2] != 1 || m0->src[1]->ne[3] != 1) {
        return false;
    }
    if ((glu->src[0] == m0 && glu->src[1] == m1) ||
        (glu->src[0] == m1 && glu->src[1] == m0)) {
        *out_w0 = m0->src[0];
        *out_w1 = m1->src[0];
        *out_x  = m0->src[1];
        *out_end_idx = start + 2;
        return true;
    }
    return false;
}

static int get_node_buffer_id(const int * node_buffer_ids, int i) {
    return node_buffer_ids ? node_buffer_ids[i] : 0;
}

static void ggml_gallocr_alloc_graph_impl(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    // clear hash tables
    ggml_hash_set_reset(&galloc->hash_set);
    memset(galloc->hash_values, 0, sizeof(struct hash_node) * galloc->hash_set.size);

    // allocate leafs
    // these may be tensors that the application is not using in the graph, but may still want to allocate for other purposes
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        ggml_gallocr_allocate_node(galloc, leaf, get_node_buffer_id(leaf_buffer_ids, i), -1);
    }

    // count number of children and views
    // allocate other graph inputs and leafs first to avoid overwriting them
    bool enable_wave_defer = true;
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int node_buf_id = get_node_buffer_id(node_buffer_ids, i);
        if (enable_wave_defer &&
            !ggml_op_is_empty(node->op) && !ggml_is_empty(node) &&
            (node->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT)) == 0 &&
            !ggml_backend_buft_is_host(galloc->bufts[node_buf_id]) &&
            ggml_backend_buft_get_alloc_size(galloc->bufts[node_buf_id], node) > GGML_GALLOCR_WAVE_DEFER_MAX_TENSOR_BYTES) {
            // Large-batch/prefill graphs saturate the GPU per op and must keep peak compute buffers minimal;
            // disable wave-deferred free to prevent small deferred blocks from fragmenting large tensor reuse.
            enable_wave_defer = false;
        }

        // TODO: better way to add external dependencies
        // GGML_OP_NONE does not appear normally in the graph nodes, but is used by ggml-backend to add dependencies to
        // control when some tensors are allocated and freed. in this case, the dependencies are in `src`, but the node
        // itself is never used and should not be considered a dependency
        if (ggml_impl_is_view(node) && node->op != GGML_OP_NONE) {
            struct ggml_tensor * view_src = node->view_src;
            ggml_gallocr_hash_get(galloc, view_src)->n_views += 1;
        }

        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            ggml_gallocr_allocate_node(galloc, graph->nodes[i], get_node_buffer_id(node_buffer_ids, i), -1);
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }

            ggml_gallocr_hash_get(galloc, src)->n_children += 1;

            // allocate explicit inputs
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                ggml_gallocr_allocate_node(galloc, src, get_node_buffer_id(node_buffer_ids, i), -1);
            }
        }
    }

    // Extend lifetimes of fusable MoE router (TOPK_MOE) and routed expert (MUL_MAT_ID+GLU,
    // MUL_MAT_ID+reduce/MUL) subgraph inputs through the end of each fused subgraph so
    // downstream output allocations cannot alias the subgraph's input buffers.
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * t0 = NULL;
        struct ggml_tensor * t1 = NULL;
        struct ggml_tensor * t2 = NULL;
        struct ggml_tensor * t3 = NULL;
        int end_idx = -1;
        if (ggml_gallocr_match_topk_moe(graph, i, &t0, &t1, &t2, &end_idx)) {
            ggml_gallocr_pin_tensor_until(galloc, t0, end_idx);
            ggml_gallocr_pin_tensor_until(galloc, t1, end_idx);
            ggml_gallocr_pin_tensor_until(galloc, t2, end_idx);
            i = end_idx;
        } else if (ggml_gallocr_match_mul_mat_id_glu(graph, i, &t0, &t1, &t2, &t3, &end_idx)) {
            ggml_gallocr_pin_tensor_until(galloc, t0, end_idx);
            ggml_gallocr_pin_tensor_until(galloc, t1, end_idx);
            ggml_gallocr_pin_tensor_until(galloc, t2, end_idx);
            ggml_gallocr_pin_tensor_until(galloc, t3, end_idx);
            i = end_idx;
        } else if (ggml_gallocr_match_mul_mat_id_reduce(graph, i, &t0, &t1, &t2, &t3, &end_idx)) {
            ggml_gallocr_pin_tensor_until(galloc, t0, end_idx);
            ggml_gallocr_pin_tensor_until(galloc, t1, end_idx);
            ggml_gallocr_pin_tensor_until(galloc, t2, end_idx);
            ggml_gallocr_pin_tensor_until(galloc, t3, end_idx);
            i = end_idx;
        } else if (ggml_gallocr_match_mul_mat_glu(graph, i, &t0, &t1, &t2, &end_idx)) {
            ggml_gallocr_pin_tensor_until(galloc, t0, end_idx);
            ggml_gallocr_pin_tensor_until(galloc, t1, end_idx);
            ggml_gallocr_pin_tensor_until(galloc, t2, end_idx);
            i = end_idx;
        }
    }

    struct deferred_free_list deferred;
    ggml_gallocr_deferred_init(&deferred);

    struct deferred_free_list wave_deferred;
    ggml_gallocr_deferred_init(&wave_deferred);
    size_t wave_deferred_bytes = 0;
    int cur_wave = 1;

    // allocate tensors
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        int buffer_id = get_node_buffer_id(node_buffer_ids, i);
        const bool is_compute_node = !ggml_op_is_empty(node->op) && !ggml_is_empty(node);

        // A real RAW dependency on any tensor written in the current wave marks a wave boundary:
        // flush wave-deferred frees before allocating this node's output so memory is reused
        // across waves while preventing WAR aliasing between concurrent sibling ops within a wave.
        if (enable_wave_defer && is_compute_node) {
            bool has_raw_dep = false;
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                struct ggml_tensor * parent = node->src[j];
                if (parent == NULL) {
                    continue;
                }
                struct ggml_tensor * base = parent;
                while (base->view_src != NULL) {
                    base = base->view_src;
                }
                if (ggml_gallocr_hash_get(galloc, base)->write_wave == cur_wave) {
                    has_raw_dep = true;
                    break;
                }
            }
            if (has_raw_dep) {
                if (wave_deferred.n_items > 0) {
                    ggml_gallocr_flush_wave_deferred(galloc, &wave_deferred, &wave_deferred_bytes);
                }
                cur_wave++;
            }
        }

        // allocate parents (only leafs need to be allocated at this point)
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            ggml_gallocr_allocate_node(galloc, parent, buffer_id, i);
        }

        // allocate node
        ggml_gallocr_allocate_node(galloc, node, buffer_id, i);

        if (enable_wave_defer && is_compute_node) {
            struct ggml_tensor * dst_base = node;
            while (dst_base->view_src != NULL) {
                dst_base = dst_base->view_src;
            }
            ggml_gallocr_hash_get(galloc, dst_base)->write_wave = cur_wave;
            if (node->op == GGML_OP_GATED_DELTA_NET && node->src[6] != NULL) {
                struct ggml_tensor * state_base = node->src[6];
                while (state_base->view_src != NULL) {
                    state_base = state_base->view_src;
                }
                ggml_gallocr_hash_get(galloc, state_base)->write_wave = cur_wave;
            }
        }

        AT_PRINTF("exec: %s (%s) <= ", ggml_op_desc(node), node->name);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            AT_PRINTF("%s", parent->name);
            if (j < GGML_MAX_SRC - 1 && node->src[j + 1] != NULL) {
                AT_PRINTF(", ");
            }
        }
        AT_PRINTF("\n");

        // update parents
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * parent = node->src[j];
            if (parent == NULL) {
                continue;
            }
            struct hash_node * p_hn = ggml_gallocr_hash_get(galloc, parent);
            p_hn->n_children -= 1;

            AT_PRINTF("parent %s: %d children, %d views, allocated: %d\n",
                parent->name, p_hn->n_children, p_hn->n_views, p_hn->allocated);

            if (p_hn->n_children == 0 && p_hn->n_views == 0) {
                if (ggml_impl_is_view(parent)) {
                    struct ggml_tensor * view_src = parent->view_src;
                    struct hash_node * view_src_hn = ggml_gallocr_hash_get(galloc, view_src);
                    view_src_hn->n_views -= 1;
                    AT_PRINTF("view_src %s: %d children, %d views\n",
                        view_src->name, view_src_hn->n_children, view_src_hn->n_views);
                    if (view_src_hn->n_views == 0 && view_src_hn->n_children == 0 && view_src_hn->allocated) {
                        ggml_gallocr_maybe_free_node(galloc, view_src, i, &deferred,
                            enable_wave_defer ? &wave_deferred : NULL, &wave_deferred_bytes);
                    }
                }
                else if (p_hn->allocated) {
                    ggml_gallocr_maybe_free_node(galloc, parent, i, &deferred,
                        enable_wave_defer ? &wave_deferred : NULL, &wave_deferred_bytes);
                }
            }
            AT_PRINTF("\n");
        }

        // Release any deferred frees whose pinned subgraph has now finished.
        if (deferred.n_items > 0) {
            int write_idx = 0;
            for (int d = 0; d < deferred.n_items; d++) {
                struct ggml_tensor * dt = deferred.items[d];
                struct hash_node * d_hn = ggml_gallocr_hash_get(galloc, dt);
                if (d_hn->min_free_node <= i) {
                    d_hn->deferred_free = false;
                    if (d_hn->allocated && d_hn->n_children == 0 && d_hn->n_views == 0) {
                        ggml_gallocr_maybe_wave_free_node(galloc, dt,
                            enable_wave_defer ? &wave_deferred : NULL, &wave_deferred_bytes);
                    }
                } else {
                    deferred.items[write_idx++] = dt;
                }
            }
            deferred.n_items = write_idx;
        }
    }

    if (wave_deferred.n_items > 0) {
        ggml_gallocr_flush_wave_deferred(galloc, &wave_deferred, &wave_deferred_bytes);
    }

    GGML_ASSERT(deferred.n_items == 0);
    GGML_ASSERT(wave_deferred.n_items == 0);
    ggml_gallocr_deferred_free(&deferred);
    ggml_gallocr_deferred_free(&wave_deferred);
}

static void ggml_gallocr_plan_graph(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    size_t min_hash_size = graph->n_nodes + graph->n_leafs;
    // add 25% margin to avoid hash collisions
    min_hash_size += min_hash_size / 4;

    // initialize hash table
    if (galloc->hash_set.size < min_hash_size) {
        ggml_hash_set_free(&galloc->hash_set);
        galloc->hash_set = ggml_hash_set_new(min_hash_size);
        GGML_ASSERT(galloc->hash_set.keys != NULL);

        free(galloc->hash_values);
        galloc->hash_values = malloc(sizeof(struct hash_node) * galloc->hash_set.size);
        GGML_ASSERT(galloc->hash_values != NULL);
    }

    // reset allocators
    for (int i = 0; i < galloc->n_buffers; i++) {
        ggml_dyn_tallocr_reset(galloc->buf_tallocs[i]);
    }

    // allocate in hash table
    ggml_gallocr_alloc_graph_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids);

    // set the node_allocs from the hash table
    if (galloc->n_nodes < graph->n_nodes) {
        free(galloc->node_allocs);
        galloc->node_allocs = calloc(graph->n_nodes, sizeof(struct node_alloc));
        GGML_ASSERT(galloc->node_allocs != NULL);
    }
    galloc->n_nodes = graph->n_nodes;
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];
        if (node->view_src || node->data) {
            node_alloc->dst.buffer_id = -1;
            node_alloc->dst.addr = GGML_BUFFER_ADDRESS_INVALID;
            node_alloc->dst.size_max = 0;
        } else {
            struct hash_node * hn = ggml_gallocr_hash_get(galloc, node);
            node_alloc->dst.buffer_id = hn->buffer_id;
            node_alloc->dst.addr = hn->addr;
            node_alloc->dst.size_max  = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], node);
        }
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (!src || src->view_src || src->data) {
                node_alloc->src[j].buffer_id = -1;
                node_alloc->src[j].addr = GGML_BUFFER_ADDRESS_INVALID;
                node_alloc->src[j].size_max = 0;
            } else {
                struct hash_node * hn = ggml_gallocr_hash_get(galloc, src);
                node_alloc->src[j].buffer_id = hn->buffer_id;
                node_alloc->src[j].addr = hn->addr;
                node_alloc->src[j].size_max = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], src);
            }
        }
    }
    if (galloc->n_leafs < graph->n_leafs) {
        free(galloc->leaf_allocs);
        galloc->leaf_allocs = calloc(graph->n_leafs, sizeof(galloc->leaf_allocs[0]));
        GGML_ASSERT(galloc->leaf_allocs != NULL);
    }
    galloc->n_leafs = graph->n_leafs;
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct hash_node * hn = ggml_gallocr_hash_get(galloc, leaf);
        if (leaf->view_src || leaf->data) {
            galloc->leaf_allocs[i].leaf.buffer_id = -1;
            galloc->leaf_allocs[i].leaf.addr = GGML_BUFFER_ADDRESS_INVALID;
            galloc->leaf_allocs[i].leaf.size_max = 0;
        } else {
            galloc->leaf_allocs[i].leaf.buffer_id = hn->buffer_id;
            galloc->leaf_allocs[i].leaf.addr = hn->addr;
            galloc->leaf_allocs[i].leaf.size_max = ggml_backend_buft_get_alloc_size(galloc->bufts[hn->buffer_id], leaf);
        }
    }
}

static bool ggml_gallocr_is_shared_buffer(ggml_gallocr_t galloc, int i) {
    for (int j = 0; j < i; j++) {
        if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
            return true;
        }
    }
    return false;
}

static bool ggml_gallocr_buffer_needs_realloc(ggml_gallocr_t galloc, int i, size_t * out_new_size) {
    // even if there are no tensors allocated in this buffer, we still need to allocate it to initialize views
    bool realloc = galloc->buffers[i] == NULL;
    size_t new_size = 0;
    for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
        size_t cur_chunk_size = galloc->buffers[i] ? ggml_vbuffer_chunk_size(galloc->buffers[i], c) : 0;
        size_t new_chunk_size = ggml_dyn_tallocr_max_size(galloc->buf_tallocs[i], c);
        new_size += new_chunk_size;
        if (new_chunk_size > cur_chunk_size) {
            realloc = true;
        }
    }
    if (out_new_size) {
        *out_new_size = new_size;
    }
    return realloc;
}

static bool ggml_gallocr_commit_buffers(ggml_gallocr_t galloc, bool no_alloc) {
    // reallocate buffers if needed
    for (int i = 0; i < galloc->n_buffers; i++) {
        // if the buffer type is used multiple times, we reuse the same buffer
        bool shared = false;
        for (int j = 0; j < i; j++) {
            if (galloc->buf_tallocs[j] == galloc->buf_tallocs[i]) {
                galloc->buffers[i] = galloc->buffers[j];
                shared = true;
                break;
            }
        }
        if (shared) {
            continue;
        }

        size_t new_size = 0;
        bool realloc = ggml_gallocr_buffer_needs_realloc(galloc, i, &new_size);
        if (realloc) {
            galloc->buffer_epoch++;
#ifndef NDEBUG
            {
                size_t cur_size = galloc->buffers[i] ? ggml_vbuffer_size(galloc->buffers[i]) : 0;
                if (cur_size > 0) {
                    GGML_LOG_DEBUG("%s: reallocating %s buffer from size %.02f MiB to %.02f MiB\n",
                        __func__, ggml_backend_buft_name(galloc->bufts[i]), cur_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
                }
            }
#endif
            ggml_vbuffer_free(galloc->buffers[i]);
            if (no_alloc) {
                galloc->buffers[i] = NULL;
            } else {
                galloc->buffers[i] = ggml_vbuffer_alloc(galloc->bufts[i], galloc->buf_tallocs[i],
                        GGML_BACKEND_BUFFER_USAGE_COMPUTE, galloc->host_prefault_page_size);
            }
            for (int k = i + 1; k < galloc->n_buffers; k++) {
                if (galloc->buf_tallocs[k] == galloc->buf_tallocs[i]) {
                    galloc->buffers[k] = galloc->buffers[i];
                }
            }
            if (!no_alloc && galloc->buffers[i] == NULL) {
                GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(galloc->bufts[i]), new_size);
                return false;
            }
        }
    }

    return true;
}

static bool ggml_gallocr_reserve_n_impl(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, bool no_alloc) {
    ggml_gallocr_plan_graph(galloc, graph, node_buffer_ids, leaf_buffer_ids);
    return ggml_gallocr_commit_buffers(galloc, no_alloc);
}

void ggml_gallocr_probe_n_size(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids,
        size_t * sizes, bool * needs_realloc) {
    ggml_gallocr_plan_graph(galloc, graph, node_buffer_ids, leaf_buffer_ids);
    for (int i = 0; i < galloc->n_buffers; i++) {
        sizes[i] = 0;
        if (needs_realloc) {
            needs_realloc[i] = false;
        }
        // backends of one buffer type share one buffer (the CPU and BLAS backends): its size is the first one's, as
        // ggml_gallocr_get_buffer_size reports it, so that a caller adding the sizes asks for that buffer once
        if (ggml_gallocr_is_shared_buffer(galloc, i)) {
            continue;
        }
        size_t new_size = 0;
        const bool realloc = ggml_gallocr_buffer_needs_realloc(galloc, i, &new_size);
        sizes[i] = new_size;
        if (needs_realloc) {
            needs_realloc[i] = realloc;
        }
    }
}

bool ggml_gallocr_alloc_reserved(ggml_gallocr_t galloc) {
    return ggml_gallocr_commit_buffers(galloc, /*no_alloc =*/ false);
}

void ggml_gallocr_reserve_n_size(
        ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids, size_t * sizes) {
    GGML_ASSERT(ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ true));
    for (int i = 0; i < galloc->n_buffers; i++) {
        sizes[i] = 0;
        // backends of one buffer type share one buffer (the CPU and BLAS backends): its size is the first one's, as
        // ggml_gallocr_get_buffer_size reports it, so that a caller adding the sizes asks for that buffer once
        if (ggml_gallocr_is_shared_buffer(galloc, i)) {
            continue;
        }
        for (int c = 0; c < galloc->buf_tallocs[i]->n_chunks; c++) {
            sizes[i] += galloc->buf_tallocs[i]->chunks[c]->max_size;
        }
    }
}

bool ggml_gallocr_reserve_n(ggml_gallocr_t galloc, struct ggml_cgraph * graph, const int * node_buffer_ids, const int * leaf_buffer_ids) {
    return ggml_gallocr_reserve_n_impl(galloc, graph, node_buffer_ids, leaf_buffer_ids, /*no_alloc =*/ false);
}

bool ggml_gallocr_reserve(ggml_gallocr_t galloc, struct ggml_cgraph *graph) {
    return ggml_gallocr_reserve_n(galloc, graph, NULL, NULL);
}

static void ggml_gallocr_init_tensor(ggml_gallocr_t galloc, struct ggml_tensor * tensor, struct tensor_alloc * tensor_alloc) {
    int buffer_id = tensor_alloc->buffer_id;
    assert(tensor->data || tensor->view_src || ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);

    if (tensor->view_src != NULL) {
        if (tensor->buffer == NULL) {
            assert(tensor_alloc->addr.offset == SIZE_MAX);
            if (tensor->view_src->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
            ggml_backend_view_init(tensor);
        }
    } else {
        if (tensor->data == NULL) {
            assert(tensor_alloc->addr.offset != SIZE_MAX);
            assert(ggml_backend_buft_get_alloc_size(galloc->bufts[buffer_id], tensor) <= tensor_alloc->size_max);
            ggml_vbuffer_tensor_alloc(galloc->buffers[buffer_id], tensor, tensor_alloc->addr);
        } else {
            if (tensor->buffer == NULL) {
                // this tensor was allocated without ggml-backend
                return;
            }
        }
    }
}

static bool ggml_gallocr_node_needs_realloc(ggml_gallocr_t galloc, struct ggml_tensor * node, struct tensor_alloc * talloc) {
    size_t node_size = 0;
    if (!node->data && !node->view_src) {
        // If we previously had data but don't now then reallocate
        if (talloc->buffer_id < 0) {
            return false;
        }
        node_size = ggml_backend_buft_get_alloc_size(galloc->bufts[talloc->buffer_id], node);
    }
    return talloc->size_max >= node_size;
}

static bool ggml_gallocr_needs_realloc(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    if (galloc->n_nodes != graph->n_nodes) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: graph has different number of nodes\n", __func__);
#endif
        return true;
    }

    if (galloc->n_leafs != graph->n_leafs) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: graph has different number of leafs\n", __func__);
#endif
        return true;
    }

    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];

        if (!ggml_gallocr_node_needs_realloc(galloc, node, &node_alloc->dst)) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: node %s is not valid\n", __func__, node->name);
#endif
            return true;
        }

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            if (!ggml_gallocr_node_needs_realloc(galloc, src, &node_alloc->src[j])) {
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: src %d (%s) of node %s is not valid\n", __func__, j, src->name, node->name);
#endif
                return true;
            }
        }
    }

    return false;
}

bool ggml_gallocr_alloc_graph(ggml_gallocr_t galloc, struct ggml_cgraph * graph) {
    if (ggml_gallocr_needs_realloc(galloc, graph)) {
        if (!galloc->auto_reserve) { return false; }
        if (galloc->n_buffers == 1) {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: reallocating buffers automatically\n", __func__);
#endif
            if (!ggml_gallocr_reserve(galloc, graph)) {
                return false;
            }
        } else {
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: cannot reallocate multi buffer graph automatically, call reserve\n", __func__);
#endif
            return false;
        }
    }

    // reset buffers
    for (int i = 0; i < galloc->n_buffers; i++) {
        if (galloc->buffers[i] != NULL) {
            ggml_vbuffer_reset(galloc->buffers[i]);
        }
    }

    // allocate the graph tensors from the previous assignments
    // leafs
    for (int i = 0; i < graph->n_leafs; i++) {
        struct ggml_tensor * leaf = graph->leafs[i];
        struct leaf_alloc * leaf_alloc = &galloc->leaf_allocs[i];
        ggml_gallocr_init_tensor(galloc, leaf, &leaf_alloc->leaf);
    }
    // nodes
    for (int i = 0; i < graph->n_nodes; i++) {
        struct ggml_tensor * node = graph->nodes[i];
        struct node_alloc * node_alloc = &galloc->node_allocs[i];
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            struct ggml_tensor * src = node->src[j];
            if (src == NULL) {
                continue;
            }
            ggml_gallocr_init_tensor(galloc, src, &node_alloc->src[j]);
        }
        ggml_gallocr_init_tensor(galloc, node, &node_alloc->dst);
    }

    return true;
}

void ggml_gallocr_set_auto_reserve(ggml_gallocr_t galloc, bool enabled) {
    GGML_ASSERT(galloc);
    galloc->auto_reserve = enabled;
}

size_t ggml_gallocr_get_buffer_size(ggml_gallocr_t galloc, int buffer_id) {
    GGML_ASSERT(buffer_id >= 0 && buffer_id < galloc->n_buffers);

    if (galloc->buffers[buffer_id] == NULL) {
        return 0;
    }

    for (int i = 0; i < buffer_id; i++) {
        if (galloc->buffers[i] == galloc->buffers[buffer_id]) {
            // this buffer is the same as a previous one due to the same buffer type being used multiple times
            // only return the buffer size the first time it appears to avoid double counting
            return 0;
        }
    }

    return ggml_vbuffer_size(galloc->buffers[buffer_id]);
}

uint64_t ggml_gallocr_get_buffer_epoch(ggml_gallocr_t galloc) {
    GGML_ASSERT(galloc);
    return galloc->buffer_epoch;
}

bool ggml_gallocr_buffers_stateless(ggml_gallocr_t galloc) {
    GGML_ASSERT(galloc);
    for (int i = 0; i < galloc->n_buffers; i++) {
        struct vbuffer * buf = galloc->buffers[i];
        if (buf == NULL) {
            continue;
        }
        for (int c = 0; c < GGML_VBUFFER_MAX_CHUNKS && buf->chunks[c]; ++c) {
            if (buf->chunks[c]->iface.init_tensor != NULL || buf->chunks[c]->iface.reset != NULL) {
                return false;
            }
        }
    }
    return true;
}

// utils

static void free_buffers(ggml_backend_buffer_t ** buffers, const size_t * n_buffers) {
    for (size_t i = 0; i < *n_buffers; i++) {
        ggml_backend_buffer_free((*buffers)[i]);
    }
    free(*buffers);
}

static bool alloc_tensor_range(struct ggml_context * ctx,
        struct ggml_tensor * first, struct ggml_tensor * last,
        ggml_backend_buffer_type_t buft, size_t size,
        ggml_backend_buffer_t ** buffers, size_t * n_buffers) {

    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer(buft, size);
    if (buffer == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %s buffer of size %zu\n", __func__, ggml_backend_buft_name(buft), size);
        free_buffers(buffers, n_buffers);
        return false;
    }

    *buffers = realloc(*buffers, sizeof(ggml_backend_buffer_t) * (*n_buffers + 1));
    (*buffers)[(*n_buffers)++] = buffer;

    struct ggml_tallocr tallocr = ggml_tallocr_new(buffer);

    for (struct ggml_tensor * t = first; t != last; t = ggml_get_next_tensor(ctx, t)) {
        enum ggml_status status = GGML_STATUS_SUCCESS;
        if (t->data == NULL) {
            if (t->view_src == NULL) {
                status = ggml_tallocr_alloc(&tallocr, t);
            } else if (t->buffer == NULL) {
                status = ggml_backend_view_init(t);
            }
        } else {
            if (t->view_src != NULL && t->buffer == NULL) {
                // view of a pre-allocated tensor
                status = ggml_backend_view_init(t);
            }
        }
        if (status != GGML_STATUS_SUCCESS) {
            GGML_LOG_ERROR("%s: failed to initialize tensor %s\n", __func__, t->name);
            free_buffers(buffers, n_buffers);
            return false;
        }
    }

    return true;
}

static ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors_from_buft_impl(
        struct ggml_context * ctx, ggml_backend_buffer_type_t buft, size_t * nbytes_total, bool no_alloc) {
    GGML_ASSERT(ggml_get_no_alloc(ctx) == true);

    size_t alignment = ggml_backend_buft_get_alignment(buft);
    size_t max_size = ggml_backend_buft_get_max_size(buft);

    ggml_backend_buffer_t * buffers = NULL;
    size_t n_buffers = 0;
    *nbytes_total = 0;

    size_t cur_buf_size = 0;
    struct ggml_tensor * first = ggml_get_first_tensor(ctx);
    for (struct ggml_tensor * t = first; t != NULL; t = ggml_get_next_tensor(ctx, t)) {
        size_t this_size = 0;
        if (t->data == NULL && t->view_src == NULL) {
            this_size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), alignment);
        }

        if (cur_buf_size > 0 && (cur_buf_size + this_size) > max_size) {
            // allocate tensors in the current buffer
            if (!no_alloc && !alloc_tensor_range(ctx, first, t, buft, cur_buf_size, &buffers, &n_buffers)) {
                return NULL;
            }
            first = t;
            *nbytes_total += cur_buf_size;
            cur_buf_size = this_size;
        } else {
            cur_buf_size += this_size;
        }
    }

    // allocate remaining tensors
    if (cur_buf_size > 0) {
        *nbytes_total += cur_buf_size;
        if (!no_alloc && !alloc_tensor_range(ctx, first, NULL, buft, cur_buf_size, &buffers, &n_buffers)) {
            return NULL;
        }
    }

    if (no_alloc) {
        return NULL;
    }

    if (n_buffers == 0) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: all tensors in the context are already allocated\n", __func__);
#endif
        GGML_ASSERT(!buffers);
        return NULL;
    }

    ggml_backend_buffer_t buffer;
    if (n_buffers == 1) {
        buffer = buffers[0];
    } else {
        buffer = ggml_backend_multi_buffer_alloc_buffer(buffers, n_buffers);
    }
    if (buffers) {
        free(buffers); // can be NULL if context is empty or no_alloc
    }
    return buffer;
}

size_t ggml_backend_alloc_ctx_tensors_from_buft_size(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    size_t nbytes_total = 0;
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft_impl(ctx, buft, &nbytes_total, /*no_alloc=*/ true);
    GGML_ASSERT(!buf);
    return nbytes_total;
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors_from_buft(struct ggml_context * ctx, ggml_backend_buffer_type_t buft) {
    size_t nbytes_total = 0;
    if (ggml_backend_buft_is_meta(buft)) {
        return ggml_backend_meta_alloc_ctx_tensors_from_buft(ctx, buft);
    }
    return ggml_backend_alloc_ctx_tensors_from_buft_impl(ctx, buft, &nbytes_total, /*no_alloc =*/ false);
}

ggml_backend_buffer_t ggml_backend_alloc_ctx_tensors(struct ggml_context * ctx, ggml_backend_t backend) {
    return ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(backend));
}
