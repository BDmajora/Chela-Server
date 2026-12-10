// helper functions for ggml-metal that are too difficult to implement in Objective-C

#pragma once

#include "ggml.h"

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;
struct ggml_cgraph;

enum ggml_mem_range_type {
    MEM_RANGE_TYPE_SRC = 0,
    MEM_RANGE_TYPE_DST = 1,
};

// a helper object that can be used for reordering operations to improve concurrency
//
// the fundamental idea is that a set of tasks (either ggml ops, or something else) can run concurrently if they
//   don't write to a memory that is being read by another task or written to by another task in the set
//
// with this structure, we can add tasks to the set, setting memory constraints. we can also check if a new task
//   can be added to the set without violating the constraints (i.e. if it can be executed concurrently with the
//   tasks already in the set)
//
typedef struct ggml_mem_ranges * ggml_mem_ranges_t;

ggml_mem_ranges_t ggml_mem_ranges_init(int debug);
void ggml_mem_ranges_free(ggml_mem_ranges_t mrs);

// remove all ranges from the set
void ggml_mem_ranges_reset(ggml_mem_ranges_t mrs);

// add src or dst ranges to track
bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, const struct ggml_tensor * tensor);
bool ggml_mem_ranges_add_src_range(ggml_mem_ranges_t mrs, uint64_t pb, uint64_t p0, uint64_t p1);

// return false if:
// - new src range overlaps with any existing dst range
// - new dst range overlaps with any existing range (src or dst)
bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, const struct ggml_tensor * tensor);
bool ggml_mem_ranges_check_src_range(ggml_mem_ranges_t mrs, uint64_t pb, uint64_t p0, uint64_t p1);

// reorder the nodes in the graph to improve concurrency, while respecting fusion
//
// note: this implementation is generic and not specific to metal
//       if it proves to work well, we can start using it for other backends in the future
void ggml_graph_optimize(struct ggml_cgraph * gf);

// whether two allocated tensors overlap in the same backend buffer
bool ggml_metal_tensors_overlap(const struct ggml_tensor * a, const struct ggml_tensor * b);

// few-row MMA mat-mul (ported from llama.cpp a3a1c4747 and 988190680)

// whether the few-row MMA kernels take mat-mul op: 2..16 src1 rows, from the per-type row count at which they beat mat-vec
bool ggml_metal_op_mul_mat_use_mma(const struct ggml_tensor * op);

// the few-row MMA kernel for a src0 type and rt src1 tiles: per 32-weight block (q4_0, q8_0 with one tile), q5_K, or the generic 64-weight chunk kernel
enum ggml_metal_mma_kind { GGML_METAL_MMA_KIND_BLK, GGML_METAL_MMA_KIND_Q5_K, GGML_METAL_MMA_KIND_GEN };
enum ggml_metal_mma_kind ggml_metal_mul_mv_mma_kind(enum ggml_type type, int rt);

// the src1 tiles of the few-row MMA kernels for mat-mul op: one 8-row tile, or two above 8 rows
int ggml_metal_mul_mv_mma_rt(const struct ggml_tensor * op);

// the weights of K per simdgroup step of the few-row MMA kernel for a src0 type and rt src1 tiles, 0 if none takes the type
int64_t ggml_metal_mul_mv_mma_k_step(enum ggml_type type, int rt);

struct ggml_metal_rope_set_rows_match {
    int raw_start;
    int raw_end;
    int n_non_empty;
    struct ggml_tensor * set_rows;
};

bool ggml_metal_match_rope_set_rows(
        const struct ggml_cgraph * gf,
        int raw_idx,
        struct ggml_metal_rope_set_rows_match * match);

struct ggml_metal_topk_moe_match {
    int raw_start;
    int raw_count;
    int last_non_empty_raw_idx;
    int n_non_empty;
    int ids_raw_idx;
    int weights_raw_idx;
    int gate_mode;
    int norm_mode;
    float norm_scale;
    float norm_param;
    float scale_val;
    struct ggml_tensor * logits;
    struct ggml_tensor * bias;
    struct ggml_tensor * ids;
    struct ggml_tensor * weights;
};

bool ggml_metal_match_topk_moe(
        const struct ggml_cgraph * gf,
        int raw_idx,
        struct ggml_metal_topk_moe_match * match);

bool ggml_metal_mul_mv_id_type_supported(
        enum ggml_type type,
        bool has_bfloat,
        size_t * out_align,
        int64_t * out_ne00_div);

struct ggml_metal_mul_mat_id_glu_match {
    int raw_start;
    int raw_count;
    int last_non_empty_raw_idx;
    int n_non_empty;
    bool is_merged;
    bool swapped;
    int32_t glu_op;
    float alpha;
    float limit;
    struct ggml_tensor * gate_node;
    struct ggml_tensor * up_node;
    struct ggml_tensor * w_gate;
    struct ggml_tensor * w_up;
    struct ggml_tensor * x;
    struct ggml_tensor * ids;
    struct ggml_tensor * glu;
};

bool ggml_metal_match_mul_mat_id_glu(
        const struct ggml_cgraph * gf,
        int raw_idx,
        struct ggml_metal_mul_mat_id_glu_match * match);

struct ggml_metal_mul_mat_id_reduce_match {
    int raw_start;
    int raw_count;
    int last_non_empty_raw_idx;
    int n_non_empty;
    struct ggml_tensor * down;
    struct ggml_tensor * probs;
    struct ggml_tensor * moe_out;
};

bool ggml_metal_match_mul_mat_id_reduce(
        const struct ggml_cgraph * gf,
        int raw_idx,
        struct ggml_metal_mul_mat_id_reduce_match * match);

struct ggml_metal_mul_mat_id_mul_match {
    int raw_start;
    int raw_count;
    int last_non_empty_raw_idx;
    int n_non_empty;
    struct ggml_tensor * down;
    struct ggml_tensor * probs;
    struct ggml_tensor * mul;
};

bool ggml_metal_match_mul_mat_id_mul(
        const struct ggml_cgraph * gf,
        int raw_idx,
        struct ggml_metal_mul_mat_id_mul_match * match);

struct ggml_metal_mul_mat_glu_match {
    int raw_start;
    struct ggml_tensor * mm_gate;
    struct ggml_tensor * mm_up;
    struct ggml_tensor * glu;
};

bool ggml_metal_match_mul_mat_glu(
        const struct ggml_cgraph * gf,
        int raw_idx,
        struct ggml_metal_mul_mat_glu_match * match);

#ifdef __cplusplus
}
#endif
