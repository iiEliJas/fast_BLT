#include "harness.h"

#include "core/backend.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

// Timer

uint64_t bench_timer_end_ns(bench_timer *t) {
    const uint64_t now = blt_time_ns();
    return now >= t->start_ns ? now - t->start_ns : 0;
}

double bench_timer_end_sec(bench_timer *t) { return (double)bench_timer_end_ns(t) * 1e-9; }

// Statistics

static int bench_cmp_double(const void *a, const void *b) {
    double da = *(const double *)a;
    double db = *(const double *)b;
    if (da < db) return -1;
    if (da > db) return 1;
    return 0;
}

// Nearest-rank percentile on a sorted array of size n (n >= 1)
static double bench_percentile_sorted(const double *sorted, size_t n, double q) {
    double rank = (q / 100.0) * (double)n;
    size_t idx = (size_t)ceil(rank);
    if (idx == 0) idx = 1;
    if (idx > n) idx = n;
    return sorted[idx - 1];
}

void bench_stats_compute(bench_stats *out, const double *samples, size_t n) {
    memset(out, 0, sizeof(*out));
    if (n == 0 || samples == NULL) return;

    out->n = n;

    double total = 0.0;
    double min = samples[0];
    double max = samples[0];
    for (size_t i = 0; i < n; ++i) {
        total += samples[i];
        if (samples[i] < min) min = samples[i];
        if (samples[i] > max) max = samples[i];
    }
    out->mean = total / (double)n;
    out->min = min;
    out->max = max;

    double sq_total = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = samples[i] - out->mean;
        sq_total += d * d;
    }
    out->stddev = sqrt(sq_total / (double)n);

    double *sorted = (double *)malloc(n * sizeof(double));
    if (sorted == NULL) {
        BLT_FATAL("bench_stats_compute: out of memory");
    }
    memcpy(sorted, samples, n * sizeof(double));
    qsort(sorted, n, sizeof(double), bench_cmp_double);
    out->p50 = bench_percentile_sorted(sorted, n, 50.0);
    out->p90 = bench_percentile_sorted(sorted, n, 90.0);
    out->p99 = bench_percentile_sorted(sorted, n, 99.0);
    free(sorted);
}

// Result

static void bench_copy_str(char *dst, size_t cap, const char *src) {
    if (src == NULL) src = "";
    strncpy(dst, src, cap - 1);
    dst[cap - 1] = '\0';
}

void bench_result_init(bench_result *r, const char *name, const char *tag, const char *phase) {
    memset(r, 0, sizeof(*r));
    bench_copy_str(r->name, BENCH_NAME_LEN, name);
    bench_copy_str(r->tag, BENCH_TAG_LEN, tag);
    bench_copy_str(r->phase, BENCH_TAG_LEN, phase);
}

void bench_result_add_metric(bench_result *r, const char *key, double value) {
    for (size_t i = 0; i < r->num_metrics; ++i) {
        if (strncmp(r->metrics[i].key, key, BENCH_KEY_LEN) == 0) {
            r->metrics[i].value = value;
            return;
        }
    }
    if (r->num_metrics >= BENCH_MAX_METRICS) {
        BLT_FATAL("bench_result_add_metric: metric map full (%d)", BENCH_MAX_METRICS);
    }
    bench_copy_str(r->metrics[r->num_metrics].key, BENCH_KEY_LEN, key);
    r->metrics[r->num_metrics].value = value;
    ++r->num_metrics;
}

// Collection

void bench_collect_samples(bench_fn fn, void *arg, size_t warmup, size_t iterations, double *samples) {
    bench_timer t;
    bench_timer_begin(&t);
    fn(arg);
    bench_timer_end_ns(&t);

    for (size_t i = 0; i < warmup; ++i) {
        fn(arg);
    }

    for (size_t i = 0; i < iterations; ++i) {
        bench_timer_begin(&t);
        fn(arg);
        samples[i] = bench_timer_end_sec(&t);
    }
}

// JSONL output

typedef struct {
    char *data;
    size_t len;
    size_t cap;
} bench_buf;

static int bench_buf_reserve(bench_buf *b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return 0;
    size_t ncap = b->cap ? b->cap : 256;
    while (ncap < b->len + extra + 1) ncap *= 2;
    char *nd = (char *)realloc(b->data, ncap);
    if (nd == NULL) return -1;
    b->data = nd;
    b->cap = ncap;
    return 0;
}

static int bench_buf_append(bench_buf *b, const char *s, size_t n) {
    if (bench_buf_reserve(b, n) != 0) return -1;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return 0;
}

static int bench_buf_append_str(bench_buf *b, const char *s) { return bench_buf_append(b, s, strlen(s)); }

static int bench_buf_appendf(bench_buf *b, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    va_list ap2;
    va_copy(ap2, ap);
    const int need = vsnprintf(NULL, 0, fmt, ap);
    va_end(ap);
    if (need < 0) {
        va_end(ap2);
        return -1;
    }
    if (bench_buf_reserve(b, (size_t)need) != 0) {
        va_end(ap2);
        return -1;
    }
    vsnprintf(b->data + b->len, b->cap - b->len, fmt, ap2);
    va_end(ap2);
    b->len += (size_t)need;
    return 0;
}

// Appends a JSON string body with all reserved characters escaped. Control
// bytes below 0x20 become \u00XX; everything else is copied verbatim.
static int bench_buf_append_escaped(bench_buf *b, const char *s) {
    if (s == NULL) s = "";
    for (const unsigned char *p = (const unsigned char *)s; *p != '\0'; ++p) {
        switch (*p) {
        case '"':
            if (bench_buf_append_str(b, "\\\"") != 0) return -1;
            break;
        case '\\':
            if (bench_buf_append_str(b, "\\\\") != 0) return -1;
            break;
        case '\n':
            if (bench_buf_append_str(b, "\\n") != 0) return -1;
            break;
        case '\r':
            if (bench_buf_append_str(b, "\\r") != 0) return -1;
            break;
        case '\t':
            if (bench_buf_append_str(b, "\\t") != 0) return -1;
            break;
        case '\b':
            if (bench_buf_append_str(b, "\\b") != 0) return -1;
            break;
        case '\f':
            if (bench_buf_append_str(b, "\\f") != 0) return -1;
            break;
        default:
            if (*p < 0x20) {
                char esc[8];
                snprintf(esc, sizeof(esc), "\\u%04X", (unsigned)*p);
                if (bench_buf_append_str(b, esc) != 0) return -1;
            } else {
                const char c = (char)*p;
                if (bench_buf_append(b, &c, 1) != 0) return -1;
            }
            break;
        }
    }
    return 0;
}

int bench_write_json(const char *path, const bench_result *r) {
    bench_buf b;
    memset(&b, 0, sizeof(b));
    int rc = -1;
    const time_t now = time(NULL);

    if (bench_buf_appendf(&b, "{\"timestamp\":%lld,\"phase\":\"", (long long)now) != 0) goto done;
    if (bench_buf_append_escaped(&b, r->phase) != 0) goto done;
    if (bench_buf_append_str(&b, "\",\"name\":\"") != 0) goto done;
    if (bench_buf_append_escaped(&b, r->name) != 0) goto done;
    if (bench_buf_append_str(&b, "\",\"tag\":\"") != 0) goto done;
    if (bench_buf_append_escaped(&b, r->tag) != 0) goto done;
    if (bench_buf_append_str(&b, "\",") != 0) goto done;

    if (bench_buf_appendf(&b,
                          "\"latency\":{\"n\":%zu,\"mean\":%.9e,\"stddev\":%.9e,"
                          "\"min\":%.9e,\"max\":%.9e,\"p50\":%.9e,\"p90\":%.9e,\"p99\":%.9e}",
                          r->latency.n, r->latency.mean, r->latency.stddev, r->latency.min, r->latency.max,
                          r->latency.p50, r->latency.p90, r->latency.p99) != 0) {
        goto done;
    }

    if (bench_buf_append_str(&b, ",\"metrics\":{") != 0) goto done;
    for (size_t i = 0; i < r->num_metrics; ++i) {
        if (i > 0 && bench_buf_append_str(&b, ",") != 0) goto done;
        if (bench_buf_append_str(&b, "\"") != 0) goto done;
        if (bench_buf_append_escaped(&b, r->metrics[i].key) != 0) goto done;
        if (bench_buf_appendf(&b, "\":%.9e", r->metrics[i].value) != 0) goto done;
    }
    if (bench_buf_append_str(&b, "}}\n") != 0) goto done;

    // The record is fully built; append it with one locked write so concurrent
    // writers cannot interleave a partial line.
#ifdef _WIN32
    {
        const int fd = _open(path, _O_WRONLY | _O_CREAT | _O_APPEND | _O_BINARY, _S_IREAD | _S_IWRITE);
        if (fd < 0) goto done;
        size_t off = 0;
        while (off < b.len) {
            const int n = _write(fd, b.data + off, (unsigned int)(b.len - off));
            if (n <= 0) {
                _close(fd);
                goto done;
            }
            off += (size_t)n;
        }
        if (_close(fd) != 0) goto done;
    }
#else
    {
        const int fd = open(path, O_WRONLY | O_CREAT | O_APPEND, 0666);
        if (fd < 0) goto done;
        if (flock(fd, LOCK_EX) != 0) {
            close(fd);
            goto done;
        }
        size_t off = 0;
        while (off < b.len) {
            const ssize_t n = write(fd, b.data + off, b.len - off);
            if (n < 0) {
                if (errno == EINTR) continue;
                flock(fd, LOCK_UN);
                close(fd);
                goto done;
            }
            off += (size_t)n;
        }
        flock(fd, LOCK_UN);
        if (close(fd) != 0) goto done;
    }
#endif

    rc = 0;
done:
    free(b.data);
    return rc;
}
