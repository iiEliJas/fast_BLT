#include <fenv.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "core/allocator.h"
#include "core/dtype.h"
#include "core/tensor.h"
#include "ops/cast.h"
#include "ops/fp8_convert.h"

#include "test_helpers.h"
#include "test_suite.h"

static int expect_e4(float in, uint8_t want) {
    uint8_t got = blt_f32_to_e4m3(in);
    if (got != want) {
        fprintf(stderr, "  e4m3(%.9g) = 0x%02X, want 0x%02X\n", (double)in, got, want);
        return 0;
    }
    return 1;
}

static int expect_e5(float in, uint8_t want) {
    uint8_t got = blt_f32_to_e5m2(in);
    if (got != want) {
        fprintf(stderr, "  e5m2(%.9g) = 0x%02X, want 0x%02X\n", (double)in, got, want);
        return 0;
    }
    return 1;
}

static int is_nan_encoding(blt_dtype fmt, uint8_t code) {
    if (fmt == BLT_DTYPE_FP8_E4M3) return (code & 0x7Fu) == 0x7Fu;
    return ((code >> 2) & 0x1Fu) == 0x1Fu && (code & 0x3u) != 0u;
}

static float decode_code(blt_dtype fmt, uint8_t code) {
    return fmt == BLT_DTYPE_FP8_E4M3 ? blt_e4m3_to_f32(code) : blt_e5m2_to_f32(code);
}

static uint8_t encode_value(blt_dtype fmt, float v) {
    return fmt == BLT_DTYPE_FP8_E4M3 ? blt_f32_to_e4m3(v) : blt_f32_to_e5m2(v);
}

static int check_decode_encode(blt_dtype fmt) {
    for (int raw = 0; raw < 256; ++raw) {
        uint8_t code = (uint8_t)raw;
        float v = decode_code(fmt, code);
        if (is_nan_encoding(fmt, code)) {
            TEST_ASSERT(isnan(v));
            continue;
        }
        uint8_t back = encode_value(fmt, v);
        if (isinf(v)) {
            // __NV_SATFINITE maps infinities to the largest finite code.
            uint8_t sat = v > 0.0f ? (uint8_t)0x7Bu : (uint8_t)0xFBu;
            if (back != sat) {
                fprintf(stderr, "  fmt %d: inf code 0x%02X re-encoded to 0x%02X, want 0x%02X\n", (int)fmt, code, back,
                        sat);
                return 0;
            }
            continue;
        }
        if (back != code) {
            fprintf(stderr, "  fmt %d: code 0x%02X decoded %g re-encoded to 0x%02X\n", (int)fmt, code, (double)v, back);
            return 0;
        }
    }
    return 1;
}

// One quantization step at the magnitude of x, for the subnormal and normal
// ranges of each format.
static double quantum_at(double ax, blt_dtype fmt) {
    if (fmt == BLT_DTYPE_FP8_E4M3) {
        if (ax < 0x1p-6) return 0x1p-9;
        int e;
        frexp(ax, &e);
        return ldexp(1.0, e - 4);
    }
    if (ax < 0x1p-14) return 0x1p-16;
    int e;
    frexp(ax, &e);
    return ldexp(1.0, e - 3);
}

static int check_sweep_value(float x, blt_dtype fmt) {
    if (!isfinite(x)) return 1;
    double ax = fabs((double)x);
    double maxv = fmt == BLT_DTYPE_FP8_E4M3 ? 448.0 : 57344.0;
    if (ax > maxv) return 1; // saturates to the format maximum, not a rounding step

    uint8_t code = encode_value(fmt, x);
    float y = decode_code(fmt, code);
    if (!isfinite(y)) {
        fprintf(stderr, "  fmt %d: finite %g encoded to non-finite code 0x%02X\n", (int)fmt, (double)x, code);
        return 0;
    }
    double step = quantum_at(ax, fmt);
    if (fabs((double)y - (double)x) > step * (1.0 + 1e-6)) {
        fprintf(stderr, "  fmt %d: %g -> %g exceeds one step %g\n", (int)fmt, (double)x, (double)y, step);
        return 0;
    }
    return 1;
}

static int check_sweep(blt_dtype fmt) {
    static const uint32_t mantissas[] = {0u, 1u, 0x400000u, 0x7FFFFFu};

    uint8_t prev = 0;
    int have_prev = 0;
    for (int e = -30; e <= 30; ++e) {
        for (size_t m = 0; m < sizeof(mantissas) / sizeof(mantissas[0]); ++m) {
            uint32_t bits = ((uint32_t)(e + 127) << 23) | mantissas[m];
            float x;
            memcpy(&x, &bits, 4);
            TEST_ASSERT(check_sweep_value(x, fmt));

            uint8_t code = encode_value(fmt, x);
            if (have_prev) TEST_ASSERT((code & 0x7Fu) >= prev);
            prev = (uint8_t)(code & 0x7Fu);
            have_prev = 1;

            // The formats are sign-symmetric.
            TEST_ASSERT(encode_value(fmt, -x) == (uint8_t)(0x80u | code));
            TEST_ASSERT(check_sweep_value(-x, fmt));
        }
    }

    uint32_t state = 0x12345678u;
    for (int i = 0; i < 20000; ++i) {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        if (((state >> 23) & 0xFFu) == 0xFFu) continue; // skip NaN/Inf patterns
        float x;
        memcpy(&x, &state, 4);
        TEST_ASSERT(check_sweep_value(x, fmt));
    }
    return 1;
}

#if defined(FE_UPWARD) && defined(FE_DOWNWARD)
static int check_rounding_mode_independence(void) {
    static const float ties[] = {
        0x1p-10f, 0x3p-10f, 0x5p-10f, 0x7p-10f, 0x1p-17f, 0x3p-17f, 0x5p-17f, 0x7p-17f,
    };
    const size_t n = sizeof(ties) / sizeof(ties[0]);
    uint8_t base4[sizeof(ties) / sizeof(ties[0])];
    uint8_t base5[sizeof(ties) / sizeof(ties[0])];

    int saved = fegetround();
    TEST_ASSERT(saved != -1);
    for (size_t i = 0; i < n; ++i) {
        base4[i] = blt_f32_to_e4m3(ties[i]);
        base5[i] = blt_f32_to_e5m2(ties[i]);
    }

    int modes[3];
    size_t nmodes = 0;
    modes[nmodes++] = FE_UPWARD;
    modes[nmodes++] = FE_DOWNWARD;
#ifdef FE_TOWARDZERO
    modes[nmodes++] = FE_TOWARDZERO;
#endif

    for (size_t m = 0; m < nmodes; ++m) {
        int rc = fesetround(modes[m]);
        uint8_t got4[sizeof(ties) / sizeof(ties[0])];
        uint8_t got5[sizeof(ties) / sizeof(ties[0])];
        for (size_t i = 0; i < n; ++i) {
            got4[i] = blt_f32_to_e4m3(ties[i]);
            got5[i] = blt_f32_to_e5m2(ties[i]);
        }
        int rc_restore = fesetround(saved);
        TEST_ASSERT(rc == 0 && rc_restore == 0);
        for (size_t i = 0; i < n; ++i) {
            if (got4[i] != base4[i] || got5[i] != base5[i]) {
                fprintf(stderr, "  rounding mode %d: %g -> e4 0x%02X/0x%02X e5 0x%02X/0x%02X\n", modes[m],
                        (double)ties[i], got4[i], base4[i], got5[i], base5[i]);
                return 0;
            }
        }
    }
    return 1;
}
#endif

#ifdef BLT_WITH_CUDA
static int check_cuda_parity(void) {
    static const float boundary[] = {
        0.0f,     -0.0f,     0x1p-9f,  0x1p-10f, 0x3p-10f, 0x5p-10f, 0x7p-10f, 0x1p-16f,
        0x1p-17f, 0x3p-17f,  0x5p-17f, 0x7p-17f, 448.0f,   464.0f,   1e30f,    57344.0f,
        INFINITY, -INFINITY, NAN,      -NAN,     1.0f,     -1.0f,    0.5f,     -2.0f,
    };
    const size_t n = sizeof(boundary) / sizeof(boundary[0]);

    blt_arena *host = blt_arena_create(1 << 20, BLT_BACKEND_CPU);
    blt_arena *dev = blt_arena_create(1 << 20, BLT_BACKEND_CUDA);
    TEST_ASSERT(host != NULL && dev != NULL);

    const size_t shape[1] = {n};
    blt_tensor hsrc = blt_tensor_create(host, shape, 1, BLT_DTYPE_FP32);
    memcpy(hsrc.data, boundary, n * sizeof(float));
    blt_tensor dsrc = blt_tensor_to_device(&hsrc, dev);

    const blt_dtype fmts[2] = {BLT_DTYPE_FP8_E4M3, BLT_DTYPE_FP8_E5M2};
    for (size_t f = 0; f < 2; ++f) {
        blt_tensor hq = blt_tensor_create(host, shape, 1, fmts[f]);
        blt_tensor dq = blt_tensor_create(dev, shape, 1, fmts[f]);
        blt_cast(&hsrc, &hq);
        blt_cast(&dsrc, &dq);
        blt_tensor back = blt_tensor_to_host(&dq, host); // also synchronizes
        TEST_ASSERT(back.numel == n);
        const uint8_t *a = (const uint8_t *)hq.data;
        const uint8_t *b = (const uint8_t *)back.data;
        for (size_t i = 0; i < n; ++i) {
            if (a[i] != b[i]) {
                fprintf(stderr, "  cuda encode fmt %d idx %zu: cpu 0x%02X gpu 0x%02X\n", (int)fmts[f], i, a[i], b[i]);
                return 0;
            }
        }
    }

    // Reverse direction: every 8-bit code, both formats.
    const size_t shape256[1] = {256};
    for (size_t f = 0; f < 2; ++f) {
        blt_tensor hcodes = blt_tensor_create(host, shape256, 1, fmts[f]);
        for (size_t i = 0; i < 256; ++i) ((uint8_t *)hcodes.data)[i] = (uint8_t)i;
        blt_tensor dcodes = blt_tensor_to_device(&hcodes, dev);
        blt_tensor hf = blt_tensor_create(host, shape256, 1, BLT_DTYPE_FP32);
        blt_tensor df = blt_tensor_create(dev, shape256, 1, BLT_DTYPE_FP32);
        blt_cast(&hcodes, &hf);
        blt_cast(&dcodes, &df);
        blt_tensor dback = blt_tensor_to_host(&df, host);
        const float *ca = (const float *)hf.data;
        const float *cb = (const float *)dback.data;
        for (size_t i = 0; i < 256; ++i) {
            if (isnan(ca[i]) || isnan(cb[i])) {
                // NaN payloads are unspecified; require both to be NaN.
                TEST_ASSERT(isnan(ca[i]) && isnan(cb[i]));
                continue;
            }
            uint32_t ba, bb;
            memcpy(&ba, &ca[i], 4);
            memcpy(&bb, &cb[i], 4);
            if (ba != bb) {
                fprintf(stderr, "  cuda decode fmt %d code 0x%02zX: cpu %08X gpu %08X\n", (int)fmts[f], i, ba, bb);
                return 0;
            }
        }
    }

    blt_arena_destroy(dev);
    blt_arena_destroy(host);
    return 1;
}
#endif

int run_fp8_convert_tests(void) {
    // a. Boundary vectors.
    TEST_ASSERT(expect_e4(0.0f, 0x00));
    TEST_ASSERT(expect_e4(-0.0f, 0x80));
    TEST_ASSERT(expect_e4(0x1p-9f, 0x01));
    TEST_ASSERT(expect_e4(0x1p-10f, 0x00));
    TEST_ASSERT(expect_e4(0x3p-10f, 0x02));
    TEST_ASSERT(expect_e4(0x5p-10f, 0x02));
    TEST_ASSERT(expect_e4(0x7p-10f, 0x04));
    TEST_ASSERT(expect_e4(448.0f, 0x7E));
    TEST_ASSERT(expect_e4(464.0f, 0x7E));
    TEST_ASSERT(expect_e4(1e30f, 0x7E));
    TEST_ASSERT(expect_e4(INFINITY, 0x7E));
    TEST_ASSERT(expect_e4(-INFINITY, 0xFE));
    TEST_ASSERT(expect_e4((float)NAN, 0x7F));
    TEST_ASSERT(expect_e4((float)-NAN, 0x7F));
    TEST_ASSERT(expect_e4(1.0f, 0x38));
    TEST_ASSERT(expect_e4(-1.0f, 0xB8));
    TEST_ASSERT(expect_e4(0.5f, 0x30));

    TEST_ASSERT(expect_e5(0.0f, 0x00));
    TEST_ASSERT(expect_e5(-0.0f, 0x80));
    TEST_ASSERT(expect_e5(0x1p-16f, 0x01));
    TEST_ASSERT(expect_e5(0x1p-17f, 0x00));
    TEST_ASSERT(expect_e5(0x3p-17f, 0x02));
    TEST_ASSERT(expect_e5(0x5p-17f, 0x02));
    TEST_ASSERT(expect_e5(0x7p-17f, 0x04));
    TEST_ASSERT(expect_e5(57344.0f, 0x7B));
    TEST_ASSERT(expect_e5(1e30f, 0x7B));
    TEST_ASSERT(expect_e5(INFINITY, 0x7B));
    TEST_ASSERT(expect_e5(-INFINITY, 0xFB));
    TEST_ASSERT(expect_e5((float)NAN, 0x7F));
    TEST_ASSERT(expect_e5((float)-NAN, 0x7F));
    TEST_ASSERT(expect_e5(1.0f, 0x3C));
    TEST_ASSERT(expect_e5(-2.0f, 0xC0));

    // b. Exhaustive decode/encode.
    TEST_ASSERT(check_decode_encode(BLT_DTYPE_FP8_E4M3));
    TEST_ASSERT(check_decode_encode(BLT_DTYPE_FP8_E5M2));

    // c. Sweep.
    TEST_ASSERT(check_sweep(BLT_DTYPE_FP8_E4M3));
    TEST_ASSERT(check_sweep(BLT_DTYPE_FP8_E5M2));

    // d. Rounding-mode independence.
#if defined(FE_UPWARD) && defined(FE_DOWNWARD)
    TEST_ASSERT(check_rounding_mode_independence());
#endif

    // e. CUDA parity.
#ifdef BLT_WITH_CUDA
    TEST_ASSERT(check_cuda_parity());
#endif

    return 1;
}
