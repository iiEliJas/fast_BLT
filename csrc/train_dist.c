#include "train_dist.h"

#include <stdlib.h>
#include <string.h>

#include "core/backend.h"
#include "models/param_visitor.h"

typedef struct {
    float **ptr;
    size_t *numel;
    size_t cap;
    size_t count;
} grad_plan_ctx;

static void grad_plan_count_fn(float *weight, float *grad, const blt_param_info *info, void *ctx) {
    (void)weight;
    (void)grad;
    (void)info;
    grad_plan_ctx *c = (grad_plan_ctx *)ctx;
    c->count++;
}

static void grad_plan_fill_fn(float *weight, float *grad, const blt_param_info *info, void *ctx) {
    (void)weight;
    grad_plan_ctx *c = (grad_plan_ctx *)ctx;
    BLT_REQUIRE(c->count < c->cap, "dist grad plan: visitor emitted more tensors than the counted %zu", c->cap);
    BLT_REQUIRE(grad != NULL, "dist grad plan: tensor %d has a NULL gradient pointer", info->idx);
    c->ptr[c->count] = grad;
    c->numel[c->count] = info->numel;
    c->count++;
}

void blt_dist_grad_plan_init(blt_dist_grad_plan *plan, const blt_model *model, blt_model_grad *grads) {
    BLT_REQUIRE(plan != NULL, "dist grad plan: plan is NULL");
    BLT_REQUIRE(model != NULL, "dist grad plan: model is NULL");
    BLT_REQUIRE(grads != NULL, "dist grad plan: grads is NULL");
    memset(plan, 0, sizeof(*plan));
    plan->grads = grads;

    grad_plan_ctx count_ctx;
    memset(&count_ctx, 0, sizeof(count_ctx));
    blt_model_visit_param_pairs(model, grads, grad_plan_count_fn, &count_ctx);
    BLT_REQUIRE(count_ctx.count > 0, "dist grad plan: model exposed no parameter tensors");

    plan->n_tensors = count_ctx.count;
    plan->ptr = (float **)malloc(count_ctx.count * sizeof(float *));
    plan->numel = (size_t *)malloc(count_ctx.count * sizeof(size_t));
    BLT_REQUIRE(plan->ptr != NULL && plan->numel != NULL, "dist grad plan: out of memory for %zu tensors",
                count_ctx.count);

    grad_plan_ctx fill_ctx;
    memset(&fill_ctx, 0, sizeof(fill_ctx));
    fill_ctx.ptr = plan->ptr;
    fill_ctx.numel = plan->numel;
    fill_ctx.cap = plan->n_tensors;
    blt_model_visit_param_pairs(model, grads, grad_plan_fill_fn, &fill_ctx);
    BLT_REQUIRE(fill_ctx.count == plan->n_tensors, "dist grad plan: visitor order changed between passes (%zu vs %zu)",
                fill_ctx.count, plan->n_tensors);

    size_t total = 0;
    for (size_t i = 0; i < plan->n_tensors; i++) {
        total += plan->numel[i] * sizeof(float);
    }
    plan->total_bytes = total;
}

void blt_dist_grad_plan_free(blt_dist_grad_plan *plan) {
    if (plan == NULL) return;
    free(plan->ptr);
    free(plan->numel);
    memset(plan, 0, sizeof(*plan));
}

void blt_dist_allreduce_grads(const blt_dist_grad_plan *plan) {
    BLT_REQUIRE(plan != NULL, "dist grad plan: plan is NULL");
    if (blt_dist_world() <= 1) return;
    BLT_REQUIRE(plan->ptr != NULL, "dist grad plan: plan was not initialised");
#ifdef BLT_WITH_NCCL
    // Per-tensor collectives keep the checkpoint order and need no assumption
    // about arena layout. A single dense-span collective is a later
    // optimisation and would replace only this loop.
    for (size_t i = 0; i < plan->n_tensors; i++) {
        BLT_REQUIRE(plan->ptr[i] != NULL, "dist grad plan: tensor %zu has a NULL gradient pointer", i);
        blt_dist_allreduce_sum_f32(plan->ptr[i], plan->numel[i]);
    }
#else
    BLT_FATAL("dist: gradient all-reduce needs a build with -DUSE_NCCL=ON (world_size %d)", blt_dist_world());
#endif
}
