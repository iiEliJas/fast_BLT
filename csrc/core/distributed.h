#ifndef BLT_CORE_DISTRIBUTED_H
#define BLT_CORE_DISTRIBUTED_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stddef.h>

// Multi-process data-parallel transport over NCCL. One process per GPU; the
// engine itself has no device dimension. Builds without NCCL carry the same
// entry points as no-ops, so call sites never need a preprocessor branch.
//
// Rendezvous is by file: rank 0 publishes the ncclUniqueId to cfg->init_file
// atomically, every other rank polls it until the deadline. There is no MPI
// and no TCP listener.
//
// world_size == 1 is the default single-process path: init stores the config
// and every collective is a no-op, so behaviour is identical to a build
// without this layer.

typedef struct {
    int rank;              // process rank in [0, world_size)
    int world_size;        // number of processes; 1 disables every collective
    int local_device;      // cudaSetDevice(local_device) before NCCL init; -1 = leave as is
    const char *init_file; // rendezvous path; rank 0 publishes the unique id
    double timeout_s;      // rendezvous wait; <= 0 selects the 300 s default
} blt_dist_config;

// Validates the config and either stores it (world_size == 1: no NCCL call, no
// CUDA call, no file access) or performs the rendezvous and brings up one
// communicator and one collective stream. Fatal on every failure path.
int blt_dist_init(const blt_dist_config *cfg);

// Destroys the communicator, the collective stream and the staging buffers.
// Safe to call when init never ran or after a previous shutdown.
void blt_dist_shutdown(void);

int blt_dist_rank(void);    // 0 before init
int blt_dist_world(void);   // 1 before init
int blt_dist_enabled(void); // world_size > 1

void blt_dist_barrier(void);

// Sums the buffer across ranks in place, without scaling. dev_buf is device
// memory; host_buf is host memory and is staged through a small device buffer.
// n == 0 returns immediately. Both are no-ops when world_size <= 1.
void blt_dist_allreduce_sum_f32(float *dev_buf, size_t n);
void blt_dist_allreduce_sum_f64(double *host_buf, size_t n);

// Runs init, barrier, a 4-float all-reduce and shutdown with world_size == 1.
// The test suite calls this to prove the binary links and loads against
// libnccl without requiring a GPU. Returns 0 on success.
int blt_dist_selftest(void);

#ifdef __cplusplus
}
#endif
#endif // BLT_CORE_DISTRIBUTED_H
