#ifndef BLT_TOOLS_HOST_ARENA_SIZE_H
#define BLT_TOOLS_HOST_ARENA_SIZE_H

#include <stddef.h>
#include <stdint.h>

// Host arenas in the checkpoint-loading tools hold every weight tensor twice
// over: the file image is read in, then tensor structs and alignment padding
// sit alongside it. A checkpoint whose file is larger than the fixed 64 MiB
// these tools used to request therefore overflows mid-load. Scale the request
// with the on-disk weight volume instead, with a floor for tiny test
// checkpoints and a ceiling so a bogus path cannot turn into an absurd
// allocation.
#define BLT_HOST_ARENA_FLOOR (64ULL * 1024 * 1024)
#define BLT_HOST_ARENA_CEIL (8ULL * 1024 * 1024 * 1024)

static inline size_t blt_host_arena_bytes(uint64_t weights_bytes) {
    uint64_t want;
    if (weights_bytes > UINT64_MAX / 2) return (size_t)BLT_HOST_ARENA_CEIL;
    want = weights_bytes * 2;
    if (want < BLT_HOST_ARENA_FLOOR) want = BLT_HOST_ARENA_FLOOR;
    if (want > BLT_HOST_ARENA_CEIL) want = BLT_HOST_ARENA_CEIL;
    return (size_t)want;
}

#endif
