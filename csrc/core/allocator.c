#include "core/allocator.h"
#include "core/backend.h"
#include "core/cuda_shim.h"

#include <errno.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <malloc.h>
#else
#include <unistd.h>
#endif

static void *aligned_malloc(size_t size, size_t alignment) {
#if defined(_WIN32)
    return _aligned_malloc(size, alignment);
#else
    void *ptr = NULL;
    if (posix_memalign(&ptr, alignment, size) != 0) {
        return NULL;
    }
    return ptr;
#endif
}

static void aligned_free(void *ptr) {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    free(ptr);
#endif
}

blt_arena *blt_arena_create(size_t capacity_bytes, blt_backend backend) {
    BLT_REQUIRE(capacity_bytes > 0, "arena capacity must be nonzero");

    blt_arena *arena = (blt_arena *)calloc(1, sizeof(*arena));
    if (!arena) {
        BLT_FATAL("failed to allocate arena struct");
    }

    arena->capacity = capacity_bytes;
    arena->backend = backend;

    if (backend == BLT_BACKEND_CUDA) {
#ifndef BLT_WITH_CUDA
        BLT_FATAL("CUDA backend requested but BLT_WITH_CUDA is not enabled");
#else
        arena->buffer = blt_cuda_malloc(capacity_bytes);
        if (!arena->buffer) {
            free(arena);
            BLT_FATAL("failed to allocate CUDA arena buffer");
        }
        return arena;
#endif
    }

    arena->buffer = aligned_malloc(capacity_bytes, 64);
    if (!arena->buffer) {
        free(arena);
        BLT_FATAL("failed to allocate arena buffer");
    }

    return arena;
}

void blt_arena_destroy(blt_arena *arena) {
    if (!arena) {
        return;
    }
    if (arena->backend == BLT_BACKEND_CUDA) {
#ifdef BLT_WITH_CUDA
        blt_cuda_free(arena->buffer);
#endif
    } else {
        aligned_free(arena->buffer);
    }
    free(arena);
}

void blt_arena_reset(blt_arena *arena) {
    if (!arena) {
        return;
    }
    arena->offset = 0;
}

size_t blt_arena_mark(const blt_arena *arena) {
    if (!arena) {
        BLT_FATAL("blt_arena_mark: NULL arena");
    }
    return arena->offset;
}

void blt_arena_restore(blt_arena *arena, size_t mark) {
    if (!arena) {
        BLT_FATAL("blt_arena_restore: NULL arena");
    }
    if (mark > arena->offset) {
        BLT_FATAL("blt_arena_restore: mark %zu exceeds current offset %zu", mark, arena->offset);
    }
    arena->offset = mark;
}

void *blt_arena_alloc(blt_arena *arena, size_t bytes, size_t alignment) {
    if (!arena || !arena->buffer) {
        BLT_FATAL("invalid arena");
    }

    // Alignment must be a power of two; 1 is allowed for byte buffers.
    if (alignment == 0 || (alignment & (alignment - 1)) != 0) {
        BLT_FATAL("arena alignment must be a nonzero power of two: got %zu", alignment);
    }

    size_t current = arena->offset;
    if (current > arena->capacity) {
        BLT_FATAL("arena offset exceeds capacity: offset %zu, capacity %zu", current, arena->capacity);
    }
    size_t aligned = (current + (alignment - 1)) & ~(alignment - 1);
    if (aligned > arena->capacity || bytes > arena->capacity - aligned) {
        BLT_FATAL("arena allocation exceeded capacity: need %zu (aligned %zu), "
                  "offset %zu, capacity %zu",
                  bytes, aligned, current, arena->capacity);
    }

    void *ptr = (char *)arena->buffer + aligned;
    arena->offset = aligned + bytes;
    return ptr;
}

blt_tensor blt_tensor_create_uninit(blt_arena *arena, const size_t *shape, size_t ndim, blt_dtype dtype) {
    blt_tensor tensor;
    BLT_REQUIRE(arena != NULL, "blt_tensor_create_uninit requires a non-NULL arena");
    memset(&tensor, 0, sizeof(tensor));

    tensor.dtype = dtype;
    tensor.backend = arena->backend;
    tensor.is_view = false;
    tensor.ndim = ndim;

    for (size_t i = 0; i < BLT_MAX_NDIM; ++i) {
        tensor.shape[i] = (i < ndim) ? shape[i] : 0;
    }

    tensor.numel = blt_tensor_compute_numel(shape, ndim);
    blt_tensor_compute_row_major_strides(shape, ndim, tensor.strides);

    size_t bytes = blt_tensor_bytes(&tensor);
    tensor.data = blt_arena_alloc(arena, bytes, 64);
    // Caller is responsible for fully writing tensor.data before reading.
    return tensor;
}

blt_tensor blt_tensor_create(blt_arena *arena, const size_t *shape, size_t ndim, blt_dtype dtype) {
    blt_tensor tensor;
    BLT_REQUIRE(arena != NULL, "blt_tensor_create requires a non-NULL arena");
    memset(&tensor, 0, sizeof(tensor));

    tensor.dtype = dtype;
    tensor.backend = arena->backend;
    tensor.is_view = false;
    tensor.ndim = ndim;

    for (size_t i = 0; i < BLT_MAX_NDIM; ++i) {
        tensor.shape[i] = (i < ndim) ? shape[i] : 0;
    }

    tensor.numel = blt_tensor_compute_numel(shape, ndim);
    blt_tensor_compute_row_major_strides(shape, ndim, tensor.strides);

    size_t bytes = blt_tensor_bytes(&tensor);
    tensor.data = blt_arena_alloc(arena, bytes, 64);
    if (tensor.data) {
        if (tensor.backend == BLT_BACKEND_CUDA) {
#ifdef BLT_WITH_CUDA
            blt_cuda_memset(tensor.data, 0, bytes);
#endif
        } else {
            memset(tensor.data, 0, bytes);
        }
    }

    return tensor;
}
