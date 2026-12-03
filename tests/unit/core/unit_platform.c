#include "test_helpers.h"
#include "core/platform.h"

#include <math.h>
#include <stdint.h>

int run_platform_time_tests(void) {
    const uint64_t t0 = blt_time_ns();
    const uint64_t t1 = blt_time_ns();
    TEST_ASSERT(t1 >= t0);

    // Spin until the clock advances instead of sleeping.
    uint64_t prev = t1;
    int advanced = 0;
    for (long i = 0; i < 10000000L; ++i) {
        const uint64_t now = blt_time_ns();
        if (now > prev) {
            advanced = 1;
            break;
        }
        prev = now;
    }
    TEST_ASSERT(advanced);

    const double sec = blt_time_sec();
    TEST_ASSERT(sec >= 0.0);

    const double ns_sec = (double)blt_time_ns() * 1e-9;
    TEST_ASSERT(isfinite(ns_sec));
    TEST_ASSERT(ns_sec > 0.0);

    return 1;
}
