#include <stdio.h>
#include <string.h>
#include "core/tensor.h"

#include "test_helpers.h"
#include "test_suite.h"

int run_tensor_core_tests(void) {
    size_t shape[3] = {2, 3, 4};
    size_t strides[BLT_MAX_NDIM] = {0};

    size_t numel = blt_tensor_compute_numel(shape, 3);
    TEST_ASSERT(numel == 24);

    blt_tensor_compute_row_major_strides(shape, 3, strides);
    TEST_ASSERT(strides[0] == 12);
    TEST_ASSERT(strides[1] == 4);
    TEST_ASSERT(strides[2] == 1);

    blt_tensor tensor = {0};
    tensor.dtype = BLT_DTYPE_FP32;
    tensor.numel = numel;
    TEST_ASSERT(blt_tensor_bytes(&tensor) == 96);

    // A poisoned descriptor must be fully reset by the view constructor.
    float buf[24] = {0};
    blt_tensor t;
    memset(&t, 0xAB, sizeof t);
    blt_tensor_view_3d(&t, buf, 2, 3, 4, BLT_DTYPE_FP32, BLT_BACKEND_CPU);
    TEST_ASSERT(t.ndim == 3);
    TEST_ASSERT(t.numel == 24);
    TEST_ASSERT(t.dtype == BLT_DTYPE_FP32);
    TEST_ASSERT(t.backend == BLT_BACKEND_CPU);
    TEST_ASSERT(t.is_view == true);
    TEST_ASSERT(t.scale == NULL);
    TEST_ASSERT(t.transposed == false);
    TEST_ASSERT(t.shape[3] == 0);
    TEST_ASSERT(t.strides[0] == 12);
    TEST_ASSERT(t.strides[1] == 4);
    TEST_ASSERT(t.strides[2] == 1);
    TEST_ASSERT(t.strides[3] == 0);
    TEST_ASSERT(blt_tensor_bytes(&t) == 24 * sizeof(float));

    // Non-FP32 views carry the requested dtype through to byte accounting.
    uint16_t bbuf[6] = {0};
    blt_tensor bf16;
    blt_tensor_view_2d(&bf16, bbuf, 2, 3, BLT_DTYPE_BF16, BLT_BACKEND_CPU);
    TEST_ASSERT(bf16.dtype == BLT_DTYPE_BF16);
    TEST_ASSERT(bf16.strides[0] == 3);
    TEST_ASSERT(bf16.strides[1] == 1);
    TEST_ASSERT(bf16.strides[2] == 0);
    TEST_ASSERT(bf16.strides[3] == 0);
    TEST_ASSERT(blt_tensor_bytes(&bf16) == 12);

    // General N-D constructor computes row-major strides for arbitrary rank.
    float buf4d[120] = {0};
    const size_t shape4d[4] = {2, 3, 4, 5};
    blt_tensor t4;
    blt_tensor_view_nd(&t4, buf4d, 4, shape4d, BLT_DTYPE_FP32, BLT_BACKEND_CPU);
    TEST_ASSERT(t4.ndim == 4);
    TEST_ASSERT(t4.numel == 120);
    TEST_ASSERT(t4.strides[0] == 60);
    TEST_ASSERT(t4.strides[1] == 20);
    TEST_ASSERT(t4.strides[2] == 5);
    TEST_ASSERT(t4.strides[3] == 1);

    return 1;
}
