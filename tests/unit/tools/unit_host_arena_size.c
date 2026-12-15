#include <stdint.h>

#include "test_helpers.h"
#include "test_suite.h"

#include "tools/host_arena_size.h"

static int test_floor(void) {
    TEST_ASSERT(blt_host_arena_bytes(0) == (size_t)BLT_HOST_ARENA_FLOOR);
    TEST_ASSERT(blt_host_arena_bytes(1024ULL * 1024) == (size_t)BLT_HOST_ARENA_FLOOR);
    // 2x still lands below the floor
    TEST_ASSERT(blt_host_arena_bytes(16ULL * 1024 * 1024) == (size_t)BLT_HOST_ARENA_FLOOR);
    return 1;
}

static int test_scales_with_checkpoint(void) {
    // simplewiki-30m checkpoint size, the case that used to overflow 64 MiB.
    const uint64_t ckpt = 123467449ULL;
    const size_t got = blt_host_arena_bytes(ckpt);
    TEST_ASSERT(got > (size_t)ckpt);
    TEST_ASSERT(got >= (size_t)(ckpt + 64ULL * 1024 * 1024));
    TEST_ASSERT(got == (size_t)(ckpt * 2));
    return 1;
}

static int test_ceiling_and_overflow(void) {
    TEST_ASSERT(blt_host_arena_bytes(BLT_HOST_ARENA_CEIL) == (size_t)BLT_HOST_ARENA_CEIL);
    TEST_ASSERT(blt_host_arena_bytes(BLT_HOST_ARENA_CEIL * 4) == (size_t)BLT_HOST_ARENA_CEIL);
    TEST_ASSERT(blt_host_arena_bytes(UINT64_MAX) == (size_t)BLT_HOST_ARENA_CEIL);
    return 1;
}

static int test_monotonic(void) {
    // Growth is monotonic past the floor so a bigger checkpoint never gets a
    // smaller arena.
    const uint64_t sizes[] = {0, 1ULL << 20, 64ULL << 20, 128ULL << 20, 1ULL << 30, 3ULL << 30};
    size_t prev = 0;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); i++) {
        size_t cur = blt_host_arena_bytes(sizes[i]);
        TEST_ASSERT(cur >= prev);
        TEST_ASSERT(cur >= (size_t)sizes[i]);
        prev = cur;
    }
    return 1;
}

int run_host_arena_size_tests(void) {
    int ok = 1;
    ok &= test_floor();
    ok &= test_scales_with_checkpoint();
    ok &= test_ceiling_and_overflow();
    ok &= test_monotonic();
    return ok;
}
