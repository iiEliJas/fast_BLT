#include "core/distributed.h"

#include <stdio.h>
#include <string.h>
#include <time.h>

#include "core/backend.h"
#include "core/platform.h"

#if defined(BLT_WITH_NCCL) && !defined(BLT_WITH_CUDA)
#error "BLT_WITH_NCCL requires BLT_WITH_CUDA"
#endif

#ifdef BLT_WITH_NCCL
#include <cuda_runtime.h>
#include <errno.h>
#include <nccl.h>
#endif

#define BLT_DIST_DEFAULT_TIMEOUT_S 300.0
#define BLT_DIST_POLL_MS 50

static struct {
    int initialized;
    int rank;
    int world;
    double timeout_s;
#ifdef BLT_WITH_NCCL
    ncclComm_t comm;
    cudaStream_t stream;
    int stream_ready;
    void *f64_dev;
    size_t f64_cap_bytes;
    float *barrier_dev;
#endif
} g_dist = {.world = 1, .timeout_s = BLT_DIST_DEFAULT_TIMEOUT_S};

static void dist_validate_config(const blt_dist_config *cfg) {
    BLT_REQUIRE(cfg != NULL, "dist: config is NULL");
    BLT_REQUIRE(cfg->world_size >= 1, "dist: world_size must be >= 1 (got %d)", cfg->world_size);
    BLT_REQUIRE(cfg->rank >= 0 && cfg->rank < cfg->world_size, "dist: rank %d is outside [0, %d) for world_size %d",
                cfg->rank, cfg->world_size, cfg->world_size);
    BLT_REQUIRE(cfg->local_device >= -1, "dist: local_device must be -1 or a device index (got %d)", cfg->local_device);
    if (cfg->world_size > 1) {
        BLT_REQUIRE(cfg->init_file != NULL && cfg->init_file[0] != '\0',
                    "dist: world_size %d needs a non-empty init_file for rendezvous", cfg->world_size);
    }
}

static double dist_timeout(const blt_dist_config *cfg) {
    return cfg->timeout_s > 0.0 ? cfg->timeout_s : BLT_DIST_DEFAULT_TIMEOUT_S;
}

#ifndef BLT_WITH_NCCL

int blt_dist_init(const blt_dist_config *cfg) {
    dist_validate_config(cfg);
    BLT_REQUIRE(!g_dist.initialized, "dist: blt_dist_init called twice");
    g_dist.rank = cfg->rank;
    g_dist.world = cfg->world_size;
    g_dist.timeout_s = dist_timeout(cfg);
    g_dist.initialized = 1;
    if (g_dist.world > 1) {
        BLT_FATAL("dist: world_size %d needs NCCL, but this binary was built without it; "
                  "reconfigure with -DUSE_NCCL=ON (requires -DUSE_CUDA=ON)",
                  g_dist.world);
    }
    return 0;
}

void blt_dist_shutdown(void) {
    g_dist.initialized = 0;
    g_dist.rank = 0;
    g_dist.world = 1;
}

void blt_dist_barrier(void) {}

void blt_dist_allreduce_sum_f32(float *dev_buf, size_t n) {
    if (n == 0) return;
    BLT_REQUIRE(dev_buf != NULL, "dist: allreduce_sum_f32 received a NULL buffer (n=%zu)", n);
    if (g_dist.world <= 1) return;
    BLT_FATAL("dist: collectives need a build with -DUSE_NCCL=ON");
}

void blt_dist_allreduce_sum_f64(double *host_buf, size_t n) {
    if (n == 0) return;
    BLT_REQUIRE(host_buf != NULL, "dist: allreduce_sum_f64 received a NULL buffer (n=%zu)", n);
    if (g_dist.world <= 1) return;
    BLT_FATAL("dist: collectives need a build with -DUSE_NCCL=ON");
}

#else

#define DIST_CUDA_CHECK(expr)                                                                                          \
    do {                                                                                                               \
        cudaError_t _err = (expr);                                                                                     \
        if (_err != cudaSuccess) {                                                                                     \
            BLT_FATAL("dist: %s failed: %s", #expr, cudaGetErrorString(_err));                                         \
        }                                                                                                              \
    } while (0)

#define DIST_NCCL_CHECK(expr)                                                                                          \
    do {                                                                                                               \
        ncclResult_t _res = (expr);                                                                                    \
        if (_res != ncclSuccess) {                                                                                     \
            BLT_FATAL("dist: %s failed: %s", #expr, ncclGetErrorString(_res));                                         \
        }                                                                                                              \
    } while (0)

static void dist_sleep_ms(long ms) {
#ifdef _WIN32
    Sleep((DWORD)ms);
#else
    struct timespec ts;
    ts.tv_sec = ms / 1000;
    ts.tv_nsec = (ms % 1000) * 1000000L;
    while (nanosleep(&ts, &ts) != 0) {
        // EINTR only shortens the sleep; retry with the remaining time.
    }
#endif
}

static void dist_publish_id(const char *path, const ncclUniqueId *id) {
    char tmp[4096];
    remove(path);
    FILE *f = blt_atomic_begin(path, tmp, sizeof(tmp));
    BLT_REQUIRE(f != NULL, "dist: init_file path is too long: '%s'", path);
    if (fwrite(id, 1, sizeof(*id), f) != sizeof(*id)) {
        fclose(f);
        remove(tmp);
        BLT_FATAL("dist: failed to write rendezvous id to '%s.tmp': %s", path, strerror(errno));
    }
    BLT_REQUIRE(blt_atomic_end(f, tmp, path) == 0, "dist: failed to publish rendezvous id to '%s': %s", path,
                strerror(errno));
}

static int dist_try_read_id(const char *path, ncclUniqueId *id) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    const size_t n = fread(id, 1, sizeof(*id), f);
    fclose(f);
    return n == sizeof(*id);
}

static void dist_wait_id(const char *path, ncclUniqueId *id, double timeout_s, int rank) {
    const double start = blt_time_sec();
    for (;;) {
        if (dist_try_read_id(path, id)) return;
        const double elapsed = blt_time_sec() - start;
        if (elapsed >= timeout_s) {
            BLT_FATAL("dist: rank %d timed out after %.1f s waiting for rendezvous file '%s'; "
                      "check that rank 0 is running and every rank sees the same path",
                      rank, elapsed, path);
        }
        dist_sleep_ms(BLT_DIST_POLL_MS);
    }
}

int blt_dist_init(const blt_dist_config *cfg) {
    dist_validate_config(cfg);
    BLT_REQUIRE(!g_dist.initialized, "dist: blt_dist_init called twice");
    g_dist.rank = cfg->rank;
    g_dist.world = cfg->world_size;
    g_dist.timeout_s = dist_timeout(cfg);
    g_dist.initialized = 1;

    if (g_dist.world <= 1) return 0;

    // Rank 0 clears a stale rendezvous file before doing any slow device work,
    // so peers are less likely to read the previous run's id.
    if (g_dist.rank == 0) remove(cfg->init_file);

    if (cfg->local_device >= 0) DIST_CUDA_CHECK(cudaSetDevice(cfg->local_device));

    ncclUniqueId id;
    if (g_dist.rank == 0) {
        // Rank 0 publishes before ncclCommInitRank: the other ranks block in
        // ncclCommInitRank and only need the id to get there.
        DIST_NCCL_CHECK(ncclGetUniqueId(&id));
        dist_publish_id(cfg->init_file, &id);
    } else {
        dist_wait_id(cfg->init_file, &id, g_dist.timeout_s, g_dist.rank);
    }

    DIST_CUDA_CHECK(cudaStreamCreate(&g_dist.stream));
    g_dist.stream_ready = 1;

    DIST_NCCL_CHECK(ncclCommInitRank(&g_dist.comm, g_dist.world, id, g_dist.rank));

    char hostname[256] = "?";
    gethostname(hostname, sizeof(hostname) - 1);
    fprintf(stderr, "[DIST] rank %d/%d ready on device %d (host %s)\n", g_dist.rank, g_dist.world, cfg->local_device,
            hostname);
    return 0;
}

void blt_dist_shutdown(void) {
    if (g_dist.comm) {
        DIST_NCCL_CHECK(ncclCommDestroy(g_dist.comm));
        g_dist.comm = NULL;
    }
    if (g_dist.f64_dev) {
        DIST_CUDA_CHECK(cudaFree(g_dist.f64_dev));
        g_dist.f64_dev = NULL;
        g_dist.f64_cap_bytes = 0;
    }
    if (g_dist.barrier_dev) {
        DIST_CUDA_CHECK(cudaFree(g_dist.barrier_dev));
        g_dist.barrier_dev = NULL;
    }
    if (g_dist.stream_ready) {
        DIST_CUDA_CHECK(cudaStreamDestroy(g_dist.stream));
        g_dist.stream_ready = 0;
    }
    g_dist.initialized = 0;
    g_dist.rank = 0;
    g_dist.world = 1;
}

void blt_dist_barrier(void) {
    if (g_dist.world <= 1) return;
    // NCCL has no barrier primitive; a one-element sum all-reduce is the
    // standard rendezvous and the stream sync makes it a real barrier.
    if (g_dist.barrier_dev == NULL) {
        DIST_CUDA_CHECK(cudaMalloc((void **)&g_dist.barrier_dev, sizeof(float)));
    }
    DIST_CUDA_CHECK(cudaMemsetAsync(g_dist.barrier_dev, 0, sizeof(float), g_dist.stream));
    DIST_NCCL_CHECK(
        ncclAllReduce(g_dist.barrier_dev, g_dist.barrier_dev, 1, ncclFloat32, ncclSum, g_dist.comm, g_dist.stream));
    DIST_CUDA_CHECK(cudaStreamSynchronize(g_dist.stream));
}

void blt_dist_allreduce_sum_f32(float *dev_buf, size_t n) {
    if (n == 0) return;
    BLT_REQUIRE(dev_buf != NULL, "dist: allreduce_sum_f32 received a NULL buffer (n=%zu)", n);
    if (g_dist.world <= 1) return;
    DIST_NCCL_CHECK(ncclAllReduce(dev_buf, dev_buf, n, ncclFloat32, ncclSum, g_dist.comm, g_dist.stream));
    DIST_CUDA_CHECK(cudaStreamSynchronize(g_dist.stream));
}

static void dist_reserve_f64(size_t bytes) {
    if (g_dist.f64_cap_bytes >= bytes) return;
    if (g_dist.f64_dev) {
        DIST_CUDA_CHECK(cudaFree(g_dist.f64_dev));
        g_dist.f64_dev = NULL;
        g_dist.f64_cap_bytes = 0;
    }
    DIST_CUDA_CHECK(cudaMalloc(&g_dist.f64_dev, bytes));
    g_dist.f64_cap_bytes = bytes;
}

void blt_dist_allreduce_sum_f64(double *host_buf, size_t n) {
    if (n == 0) return;
    BLT_REQUIRE(host_buf != NULL, "dist: allreduce_sum_f64 received a NULL buffer (n=%zu)", n);
    if (g_dist.world <= 1) return;
    const size_t bytes = n * sizeof(double);
    dist_reserve_f64(bytes);
    DIST_CUDA_CHECK(cudaMemcpyAsync(g_dist.f64_dev, host_buf, bytes, cudaMemcpyHostToDevice, g_dist.stream));
    DIST_NCCL_CHECK(ncclAllReduce(g_dist.f64_dev, g_dist.f64_dev, n, ncclFloat64, ncclSum, g_dist.comm, g_dist.stream));
    DIST_CUDA_CHECK(cudaMemcpyAsync(host_buf, g_dist.f64_dev, bytes, cudaMemcpyDeviceToHost, g_dist.stream));
    DIST_CUDA_CHECK(cudaStreamSynchronize(g_dist.stream));
}

#endif // BLT_WITH_NCCL

int blt_dist_rank(void) { return g_dist.rank; }

int blt_dist_world(void) { return g_dist.world; }

int blt_dist_enabled(void) { return g_dist.world > 1; }

int blt_dist_selftest(void) {
    blt_dist_config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.rank = 0;
    cfg.world_size = 1;
    cfg.local_device = -1;
    cfg.init_file = NULL;
    cfg.timeout_s = 1.0;

    blt_dist_init(&cfg);
    blt_dist_barrier();

    float buf[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    blt_dist_allreduce_sum_f32(buf, 4);

    blt_dist_shutdown();

    // world_size == 1 must leave the buffer bit-identical.
    if (buf[0] != 1.0f || buf[1] != 2.0f || buf[2] != 3.0f || buf[3] != 4.0f) return 1;
    return 0;
}
