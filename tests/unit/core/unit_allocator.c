#include <stdint.h>
#include <stdio.h>
#include "core/allocator.h"

#include "test_helpers.h"
#include "test_suite.h"

int run_allocator_core_tests(void) {
    blt_arena *arena = blt_arena_create(4096, BLT_BACKEND_CPU);
    if (!arena) {
        fprintf(stderr, "[FAIL] arena creation\n");
        return 0;
    }

    size_t shape[2] = {2, 3};
    blt_tensor tensor = blt_tensor_create(arena, shape, 2, BLT_DTYPE_FP32);
    TEST_ASSERT(tensor.numel == 6);
    TEST_ASSERT(tensor.ndim == 2);
    TEST_ASSERT(tensor.shape[0] == 2);
    TEST_ASSERT(tensor.shape[1] == 3);
    TEST_ASSERT(tensor.data != NULL);

    ((float *)tensor.data)[0] = 1.0f;
    blt_arena_reset(arena);
    TEST_ASSERT(arena->offset == 0);

    // Fatal paths (alignment 0 / non-power-of-two, capacity overflow, zero
    // capacity) call exit(), so they cannot be exercised in-process.
    {
        const size_t alignments[] = {1, 8, 64};
        for (size_t i = 0; i < sizeof(alignments) / sizeof(alignments[0]); ++i) {
            void *p = blt_arena_alloc(arena, 16, alignments[i]);
            TEST_ASSERT(p != NULL);
            TEST_ASSERT(((uintptr_t)p % alignments[i]) == 0);
        }
    }

    blt_arena_reset(arena);
    void *full = blt_arena_alloc(arena, arena->capacity, 1);
    TEST_ASSERT(full != NULL);
    blt_arena_reset(arena);

    // Mark/restore releases only the allocations made after the mark.
    void *outer = blt_arena_alloc(arena, 64, 8);
    TEST_ASSERT(outer != NULL);
    ((uint8_t *)outer)[0] = 0xA5;
    const size_t mark = blt_arena_mark(arena);
    TEST_ASSERT(mark == arena->offset);
    void *inner = blt_arena_alloc(arena, 128, 8);
    TEST_ASSERT(inner != NULL);
    TEST_ASSERT(arena->offset > mark);
    blt_arena_restore(arena, mark);
    TEST_ASSERT(arena->offset == mark);
    // The outer allocation survives and the released space is reusable.
    TEST_ASSERT(((uint8_t *)outer)[0] == 0xA5);
    void *again = blt_arena_alloc(arena, 128, 8);
    TEST_ASSERT(again == inner);

    blt_arena_reset(arena);
    blt_arena_destroy(arena);
    return 1;
}
