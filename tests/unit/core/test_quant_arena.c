#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "core/allocator.h"
#include "core/backend.h"
#include "core/dtype.h"
#include "core/tensor.h"
#include "ops/cast.h"
#include "ops/matmul.h"

#include "test_helpers.h"
#include "test_suite.h"

// Repeated low-precision CPU matmuls share one process-wide scratch arena.
// This checks that reuse neither corrupts later results nor accumulates
// scratch across calls (the arena mark/restore path).
int run_quant_arena_tests(void) {
    blt_arena *arena = blt_arena_create(1 << 20, BLT_BACKEND_CPU);
    TEST_ASSERT(arena != NULL);

    const size_t M = 64, K = 16, N = 64;
    blt_tensor a = blt_tensor_create(arena, (size_t[]){M, K}, 2, BLT_DTYPE_FP32);
    blt_tensor b = blt_tensor_create(arena, (size_t[]){K, N}, 2, BLT_DTYPE_FP32);
    blt_tensor out = blt_tensor_create(arena, (size_t[]){M, N}, 2, BLT_DTYPE_FP32);
    blt_tensor a8 = blt_tensor_create(arena, (size_t[]){M, K}, 2, BLT_DTYPE_FP8_E4M3);
    blt_tensor b8 = blt_tensor_create(arena, (size_t[]){K, N}, 2, BLT_DTYPE_FP8_E4M3);
    blt_tensor ref = blt_tensor_create(arena, (size_t[]){M, N}, 2, BLT_DTYPE_FP32);

    float *af = (float *)a.data;
    float *bf = (float *)b.data;
    for (size_t i = 0; i < M * K; ++i) af[i] = (float)((int)(i % 17) - 8) * 0.25f;
    for (size_t i = 0; i < K * N; ++i) bf[i] = (float)((int)(i % 13) - 6) * 0.5f;
    blt_cast(&a, &a8);
    blt_cast(&b, &b8);

    blt_matmul(&a8, &b8, &ref);
    for (int iter = 0; iter < 2000; ++iter) {
        memset(out.data, 0, M * N * sizeof(float));
        blt_matmul(&a8, &b8, &out);
        if (iter % 250 == 0) {
            TEST_ASSERT(memcmp(out.data, ref.data, M * N * sizeof(float)) == 0);
        }
    }
    TEST_ASSERT(memcmp(out.data, ref.data, M * N * sizeof(float)) == 0);

    blt_arena_destroy(arena);
    return 1;
}
