#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "core/allocator.h"
#include "core/backend.h"
#include "core/rng.h"
#include "core/tensor.h"
#include "ops/vecmath.h"

#include "test_helpers.h"
#include "test_suite.h"

// Published SplitMix64 stream for seed 0, generated independently of this
// implementation (reference vectors from the original algorithm).
static const uint64_t k_seed0[4] = {
    0xE220A8397B1DCDAFULL,
    0x6E789E6AA1B965F4ULL,
    0x06C45D188009454FULL,
    0xF88BB8A8724C81ECULL,
};

static const uint64_t k_seed_1234[4] = {
    0x161922C645CE50E8ULL,
    0xAD760CAFA1697B60ULL,
    0x3501FF44902CA50DULL,
    0x417CB9A826D831DFULL,
};

static int test_reference_stream(void) {
    const uint64_t seeds[2] = {0, 0x123456789ABCDEF0ULL};
    const uint64_t *expected[2] = {k_seed0, k_seed_1234};
    for (int s = 0; s < 2; ++s) {
        uint64_t state = seeds[s];
        for (int i = 0; i < 4; ++i) {
            const uint64_t got = blt_splitmix64_next(&state);
            if (got != expected[s][i]) {
                fprintf(stderr, "  seed %llu step %d: 0x%016llX != 0x%016llX\n", (unsigned long long)seeds[s], i,
                        (unsigned long long)got, (unsigned long long)expected[s][i]);
                return 0;
            }
        }
    }
    return 1;
}

static int test_value_formula(void) {
    const uint64_t seed = 0xDEADBEEFULL;
    float got[5];
    float want[5];
    uint64_t state = seed;
    blt_fill_uniform(BLT_BACKEND_CPU, got, 5, &state);
    for (size_t i = 0; i < 5; ++i) {
        const uint64_t s = seed + ((uint64_t)i + 1) * BLT_SPLITMIX64_GOLDEN;
        want[i] = blt_splitmix64_uniform_f32(blt_splitmix64_mix(s));
    }
    TEST_ASSERT(memcmp(got, want, sizeof(got)) == 0);
    TEST_ASSERT(state == seed + 5 * BLT_SPLITMIX64_GOLDEN);
    return 1;
}

static int test_range_and_determinism(void) {
    enum { N = 4096 };
    static float a[N];
    static float b[N];
    static float c[N];

    uint64_t sa = 1234567;
    uint64_t sb = 1234567;
    uint64_t sc = 7654321;
    blt_fill_uniform(BLT_BACKEND_CPU, a, N, &sa);
    blt_fill_uniform(BLT_BACKEND_CPU, b, N, &sb);
    blt_fill_uniform(BLT_BACKEND_CPU, c, N, &sc);

    for (size_t i = 0; i < N; ++i) {
        TEST_ASSERT(a[i] >= -1.0f && a[i] < 1.0f);
    }
    TEST_ASSERT(sa == sb);
    TEST_ASSERT(memcmp(a, b, sizeof(a)) == 0);
    TEST_ASSERT(memcmp(a, c, sizeof(a)) != 0);
    return 1;
}

static int test_concatenation(void) {
    const uint64_t seed = 0x0BADC0DEULL;
    float split[20];
    float whole[20];
    uint64_t s_split = seed;
    uint64_t s_whole = seed;

    blt_fill_uniform(BLT_BACKEND_CPU, split, 7, &s_split);
    blt_fill_uniform(BLT_BACKEND_CPU, split + 7, 13, &s_split);
    blt_fill_uniform(BLT_BACKEND_CPU, whole, 20, &s_whole);

    TEST_ASSERT(s_split == s_whole);
    TEST_ASSERT(memcmp(split, whole, sizeof(whole)) == 0);
    return 1;
}

static int test_zero_length(void) {
    float x = 0.0f;
    uint64_t state = 0xABCDEF01ULL;
    blt_fill_uniform(BLT_BACKEND_CPU, &x, 0, &state);
    TEST_ASSERT(state == 0xABCDEF01ULL);
    TEST_ASSERT(x == 0.0f);
    return 1;
}

#ifdef BLT_WITH_CUDA
static int test_cuda_parity(void) {
    enum { N = 1000 };
    static float cpu_buf[N];
    static float split_buf[N];

    blt_arena *host = blt_arena_create(1 << 20, BLT_BACKEND_CPU);
    blt_arena *dev = blt_arena_create(1 << 20, BLT_BACKEND_CUDA);
    TEST_ASSERT(host != NULL && dev != NULL);

    const size_t shape[1] = {N};
    blt_tensor t = blt_tensor_create(dev, shape, 1, BLT_DTYPE_FP32);

    uint64_t s_cpu = 0xCAFEF00DULL;
    uint64_t s_dev = 0xCAFEF00DULL;
    blt_fill_uniform(BLT_BACKEND_CPU, cpu_buf, N, &s_cpu);
    blt_fill_uniform(BLT_BACKEND_CUDA, (float *)t.data, N, &s_dev);
    TEST_ASSERT(s_cpu == s_dev);

    blt_tensor h = blt_tensor_to_host(&t, host);
    TEST_ASSERT(memcmp(cpu_buf, h.data, N * sizeof(float)) == 0);

    // Split fills must concatenate identically on both backends.
    uint64_t s_cpu_split = 0xCAFEF00DULL;
    uint64_t s_dev_split = 0xCAFEF00DULL;
    blt_fill_uniform(BLT_BACKEND_CPU, split_buf, 7, &s_cpu_split);
    blt_fill_uniform(BLT_BACKEND_CPU, split_buf + 7, N - 7, &s_cpu_split);
    blt_fill_uniform(BLT_BACKEND_CUDA, (float *)t.data, 7, &s_dev_split);
    blt_fill_uniform(BLT_BACKEND_CUDA, (float *)t.data + 7, N - 7, &s_dev_split);
    TEST_ASSERT(s_cpu_split == s_dev_split);

    blt_tensor h_split = blt_tensor_to_host(&t, host);
    TEST_ASSERT(memcmp(split_buf, h_split.data, N * sizeof(float)) == 0);

    blt_arena_destroy(host);
    blt_arena_destroy(dev);
    return 1;
}
#endif

int run_fill_uniform_tests(void) {
    TEST_ASSERT(test_reference_stream());
    TEST_ASSERT(test_value_formula());
    TEST_ASSERT(test_range_and_determinism());
    TEST_ASSERT(test_concatenation());
    TEST_ASSERT(test_zero_length());
#ifdef BLT_WITH_CUDA
    TEST_ASSERT(test_cuda_parity());
#endif
    return 1;
}
