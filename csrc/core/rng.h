#ifndef BLT_CORE_RNG_H
#define BLT_CORE_RNG_H

#include <stdint.h>

#if defined(__CUDACC__)
#define BLT_RNG_HD __host__ __device__
#else
#define BLT_RNG_HD
#endif

// Golden-ratio 64-bit increment used by SplitMix64.
#define BLT_SPLITMIX64_GOLDEN 0x9E3779B97F4A7C15ULL

// SplitMix64: pure output mixing of a state value. This is the single RNG
// definition shared by the CPU and CUDA backends so seeded results are
// reproducible across devices.
BLT_RNG_HD static inline uint64_t blt_splitmix64_mix(uint64_t z) {
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

// Advances a SplitMix64 state and returns the mixed output.
BLT_RNG_HD static inline uint64_t blt_splitmix64_next(uint64_t *s) {
    return blt_splitmix64_mix(*s += BLT_SPLITMIX64_GOLDEN);
}

// Maps a SplitMix64 output to [-1, 1) using the top 24 bits.
BLT_RNG_HD static inline float blt_splitmix64_uniform_f32(uint64_t x) {
    return ((float)(x >> 40) / 16777216.0f) * 2.0f - 1.0f;
}

#endif // BLT_CORE_RNG_H
