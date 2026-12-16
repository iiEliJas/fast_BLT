#ifndef BLT_TRAIN_DIST_H
#define BLT_TRAIN_DIST_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>

#include "core/distributed.h"
#include "models/model.h"

// Dense list of gradient tensors in checkpoint/visitor order. The plan is
// built once after the model and gradients exist, then reused every step.
// total_bytes is the payload size the per-tensor collectives move (world_size
// ranks each contribute their own copy).
typedef struct {
    blt_model_grad *grads;
    size_t n_tensors;
    size_t total_bytes;
    float **ptr;   // tensor data pointers
    size_t *numel; // elements per tensor
} blt_dist_grad_plan;

// Enumerates parameters with blt_model_visit_param_pairs, so plan order is the
// checkpoint order. The plan only collects pointers and sizes; it never
// inspects values, which keeps it valid on both backends.
void blt_dist_grad_plan_init(blt_dist_grad_plan *plan, const blt_model *model, blt_model_grad *grads);
void blt_dist_grad_plan_free(blt_dist_grad_plan *plan);

// Sums every gradient tensor across ranks in place, without scaling: the
// trainer multiplies by 1/world_size after the reduce. No-op when
// world_size <= 1. Fatal when world_size > 1 in a build without NCCL.
void blt_dist_allreduce_grads(const blt_dist_grad_plan *plan);

// Global sample index for data sharding: sample g of the global stream belongs
// to rank g % world at local position g / world.
static inline size_t blt_dist_sample_index(size_t step, size_t micro, size_t grad_accum, int world, int rank) {
    return (step * grad_accum + micro) * (size_t)world + (size_t)rank;
}

#ifdef __cplusplus
}
#endif
#endif // BLT_TRAIN_DIST_H
