#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "test_helpers.h"
#include "test_suite.h"

#include "core/allocator.h"
#include "core/distributed.h"
#include "models/checkpoint.h"
#include "models/model.h"
#include "models/model_builder.h"
#include "models/param_visitor.h"
#include "train_diag.h"
#include "train_dist.h"

#define TEST_DIST_MAX_PLAN_TENSORS 256

// Every global sample g maps to rank g % world at local position g / world.
// Walking g upwards makes each rank's local index run 0, 1, 2, ... without
// gaps, and every local index is hit exactly once, so the map is a bijection
// onto its image and the shards tile the global range.
static int check_shard_map(int world, size_t n) {
    TEST_ASSERT(world >= 1 && world <= 4);
    size_t local[4] = {0, 0, 0, 0};
    size_t expected[4] = {0, 0, 0, 0};
    for (int r = 0; r < world; r++) {
        expected[r] = (n + (size_t)world - 1 - (size_t)r) / (size_t)world;
    }

    for (size_t g = 0; g < n; g++) {
        const int r = (int)(g % (size_t)world);
        const size_t l = g / (size_t)world;
        TEST_ASSERT(l == local[r]);
        // The inline sample-index helper must reproduce the same global index
        // from (local position, rank) with a single micro-batch per step.
        TEST_ASSERT(blt_dist_sample_index(l, 0, 1, world, r) == g);
        local[r]++;
    }

    for (int r = 0; r < world; r++) {
        TEST_ASSERT(local[r] == expected[r]);
    }
    return 1;
}

// world == 1 must not alter the sample stream: the global index for step s is
// s, so the window order is exactly train_window_index(s, ...) as before.
static int check_world1_matches_unsharded(void) {
    const size_t window_counts[] = {1, 7, 100, 499674};
    const uint64_t seed = 12345;

    for (size_t wi = 0; wi < sizeof(window_counts) / sizeof(window_counts[0]); wi++) {
        const size_t nw = window_counts[wi];
        for (size_t step = 0; step < 1000; step++) {
            const size_t global = blt_dist_sample_index(step, 0, 1, 1, 0);
            TEST_ASSERT(global == step);
            TEST_ASSERT(train_window_index(global, nw, seed) == train_window_index(step, nw, seed));
        }
    }
    return 1;
}

// At optimizer step `step`, the micro-batches and ranks cover one contiguous
// block of global samples: [step*K*W, (step*K + K)*W). No duplicates.
static int check_step_composition(int world, size_t grad_accum) {
    const size_t step = 3;
    const size_t span = grad_accum * (size_t)world;
    const size_t base = step * span;
    TEST_ASSERT(span <= 64);

    uint8_t seen[64] = {0};
    size_t total = 0;
    for (int r = 0; r < world; r++) {
        for (size_t micro = 0; micro < grad_accum; micro++) {
            const size_t g = blt_dist_sample_index(step, micro, grad_accum, world, r);
            TEST_ASSERT(g >= base && g < base + span);
            TEST_ASSERT(seen[g - base] == 0);
            seen[g - base] = 1;
            total++;
        }
    }

    TEST_ASSERT(total == span);
    for (size_t i = 0; i < span; i++) {
        TEST_ASSERT(seen[i] == 1);
    }
    return 1;
}

int run_dist_shard_tests(void) {
    const int worlds[] = {1, 2, 3, 4};
    const size_t sample_counts[] = {1, 7, 100, 499674};

    for (size_t wi = 0; wi < sizeof(worlds) / sizeof(worlds[0]); wi++) {
        for (size_t ni = 0; ni < sizeof(sample_counts) / sizeof(sample_counts[0]); ni++) {
            TEST_ASSERT(check_shard_map(worlds[wi], sample_counts[ni]));
        }
    }

    TEST_ASSERT(check_world1_matches_unsharded());

    const size_t grad_accums[] = {1, 2, 4};
    for (size_t wi = 0; wi < sizeof(worlds) / sizeof(worlds[0]); wi++) {
        for (size_t ki = 0; ki < sizeof(grad_accums) / sizeof(grad_accums[0]); ki++) {
            TEST_ASSERT(check_step_composition(worlds[wi], grad_accums[ki]));
        }
    }

    // world_size == 1 init/barrier/all-reduce/shutdown; also proves this binary
    // links and loads against libnccl when the NCCL build is in use.
    TEST_ASSERT(blt_dist_selftest() == 0);
    TEST_ASSERT(blt_dist_world() == 1);
    TEST_ASSERT(blt_dist_rank() == 0);
    TEST_ASSERT(blt_dist_enabled() == 0);

    return 1;
}

typedef struct {
    float *ptr[TEST_DIST_MAX_PLAN_TENSORS];
    size_t numel[TEST_DIST_MAX_PLAN_TENSORS];
    size_t count;
    int overflow;
} walk_ctx;

static void walk_collect_fn(float *weight, float *grad, const blt_param_info *info, void *ctx) {
    (void)weight;
    walk_ctx *w = (walk_ctx *)ctx;
    if (w->count >= TEST_DIST_MAX_PLAN_TENSORS) {
        w->overflow = 1;
        return;
    }
    w->ptr[w->count] = grad;
    w->numel[w->count] = info->numel;
    w->count++;
}

int run_dist_grad_plan_tests(void) {
    blt_arena *arena = blt_arena_create(16 * 1024 * 1024, BLT_BACKEND_CPU);
    TEST_ASSERT(arena != NULL);

    blt_model_config cfg;
    blt_model_config_defaults(&cfg, 32, 64, 1, 1, 1, 64, 0);
    blt_model *model = blt_model_create(arena, &cfg);
    TEST_ASSERT(model != NULL);
    blt_model_grad *grads = blt_model_grad_create(arena, model);
    TEST_ASSERT(grads != NULL);

    blt_dist_grad_plan plan;
    blt_dist_grad_plan_init(&plan, model, grads);

    TEST_ASSERT(plan.grads == grads);
    TEST_ASSERT(plan.n_tensors == blt_model_num_tensors(model));
    TEST_ASSERT(plan.n_tensors > 0 && plan.n_tensors <= TEST_DIST_MAX_PLAN_TENSORS);
    TEST_ASSERT(plan.ptr != NULL && plan.numel != NULL);

    size_t plan_bytes = 0;
    for (size_t i = 0; i < plan.n_tensors; i++) {
        TEST_ASSERT(plan.ptr[i] != NULL);
        TEST_ASSERT(plan.numel[i] > 0);
        for (size_t j = 0; j < i; j++) {
            TEST_ASSERT(plan.ptr[i] != plan.ptr[j]);
        }
        plan_bytes += plan.numel[i] * sizeof(float);
    }
    TEST_ASSERT(plan.total_bytes == plan_bytes);

    // Independent second walk: same visitor, collected separately, so any
    // ordering or size mistake in the plan shows up as a mismatch here.
    walk_ctx walk;
    memset(&walk, 0, sizeof(walk));
    blt_model_visit_param_pairs(model, grads, walk_collect_fn, &walk);
    TEST_ASSERT(walk.overflow == 0);
    TEST_ASSERT(walk.count == plan.n_tensors);

    size_t walk_bytes = 0;
    for (size_t i = 0; i < walk.count; i++) {
        TEST_ASSERT(plan.ptr[i] == walk.ptr[i]);
        TEST_ASSERT(plan.numel[i] == walk.numel[i]);
        walk_bytes += walk.numel[i] * sizeof(float);
    }
    TEST_ASSERT(walk_bytes == plan.total_bytes);

    // world_size == 1: the per-tensor reduce is a no-op and must not touch the
    // gradient pointers.
    blt_dist_allreduce_grads(&plan);

    blt_dist_grad_plan_free(&plan);
    TEST_ASSERT(plan.ptr == NULL && plan.numel == NULL);
    TEST_ASSERT(plan.n_tensors == 0 && plan.total_bytes == 0);

    blt_arena_destroy(arena);
    return 1;
}
