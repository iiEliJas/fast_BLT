#include "bench.h"

#include "test_helpers.h"
#include "test_suite.h"

static void bench_noop(void) {}

int run_bench_helper_tests(void) {
    blt_bench_stats stats = blt_bench_run(bench_noop, 0, 0);

    TEST_ASSERT(stats.min_time == 0.0);
    TEST_ASSERT(stats.max_time == 0.0);
    TEST_ASSERT(stats.avg_time == 0.0);
    TEST_ASSERT(stats.total_time == 0.0);
    TEST_ASSERT(stats.iterations == 0);
    return 1;
}
