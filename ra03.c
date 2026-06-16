#define _POSIX_C_SOURCE 200809L
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <pthread.h>
#include <errno.h>
#include <sched.h>
#include <unistd.h>

#ifndef likely
#  define likely(x)   __builtin_expect(!!(x), 1)
#  define unlikely(x) __builtin_expect(!!(x), 0)
#endif

typedef struct {
    float * __restrict X;
    float * __restrict T;
    int n;
    int c0, c1;
    int r0, r1;
    double * __restrict psum_cols;
    double * __restrict pssq_cols;
    int thread_index;
    int two_phase_rows;
    const double * __restrict means;
    const double * __restrict sds;
    int use_affinity;
    int cpu_id;
    size_t stride;
} Task;

typedef struct {
    pthread_t th;
    Task task;
} ThreadSlot;

static inline size_t idx(int i, int j, int n) {
    return (size_t)i * (size_t)n + (size_t)j;
}

static void *xaligned_malloc(size_t bytes) {
    void *p = NULL;
    int rc = posix_memalign(&p, 64, bytes);
    if (rc != 0 || !p) {
        fprintf(stderr, "ERROR: aligned malloc (%zu bytes) rc=%d\n", bytes, rc);
        exit(1);
    }
    return p;
}

static double wall_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static float *make_nonzero_int_matrix(int n, unsigned int *rng) {
    float *X = (float*)xaligned_malloc((size_t)n * (size_t)n * sizeof(float));
    for (int i = 0; i < n; ++i) {
        float *row = X + (size_t)i * n;
        for (int j = 0; j < n; ++j) {
            int v = 0;
            while (v == 0) {
                *rng = 1664525u * (*rng) + 1013904223u;
                v = (int)(*rng % 19u) - 9;
            }
            row[j] = (float)v;
        }
    }
    return X;
}

static void maybe_pin_to_cpu(int use_affinity, int cpu_id) {
    if (!use_affinity) return;
#ifdef __linux__
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    int err = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    if (err != 0) {
        fprintf(stderr, "WARN: pthread_setaffinity_np failed for cpu %d (err=%d)\n", cpu_id, err);
    }
#else
    (void)cpu_id;
#endif
}

static int get_online_cpus(void) {
#ifdef __linux__
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return (n > 0) ? (int)n : 1;
#else
    return 1;
#endif
}

static void zsn_cols_block(const float * __restrict X,
                           float * __restrict T,
                           int n, int c0, int c1)
{
    for (int j = c0; j < c1; ++j) {
        double mean = 0.0, M2 = 0.0;
        int count = 0;

        for (int i = 0; i < n; ++i) {
            double x = (double)X[(size_t)i * n + j];
            ++count;
            double d  = x - mean;
            mean += d / (double)count;
            double d2 = x - mean;
            M2 += d * d2;
        }

        double var = (count > 0) ? (M2 / (double)count) : 0.0;
        if (var < 0.0) var = 0.0;
        double sd = sqrt(var);

        if (sd == 0.0) {
            for (int i = 0; i < n; ++i)
                T[(size_t)i * n + j] = 0.0f;
        } else {
            const double inv = 1.0 / sd;
            #pragma GCC ivdep
            for (int i = 0; i < n; ++i) {
                double x = (double)X[(size_t)i * n + j];
                T[(size_t)i * n + j] = (float)((x - mean) * inv);
            }
        }
    }
}

static void row_phase1_partial(const float * __restrict X, int n,
                               int r0, int r1,
                               double * __restrict psum,
                               double * __restrict pssq)
{
    const size_t bytes = (size_t)n * sizeof(double);
    memset(psum, 0, bytes);
    memset(pssq, 0, bytes);

    for (int i = r0; i < r1; ++i) {
        const float * __restrict row = X + (size_t)i * n;
        if (likely(i + 1 < r1)) {
            __builtin_prefetch(row + n, 0, 1);
        }
        #pragma GCC ivdep
        for (int j = 0; j < n; ++j) {
            const double v = (double)row[j];
            psum[j]  += v;
            pssq[j]  += v * v;
        }
    }
}

static void row_phase2_normalize(const float * __restrict X,
                                 float * __restrict T,
                                 int n, int r0, int r1,
                                 const double * __restrict means,
                                 const double * __restrict sds)
{
    for (int i = r0; i < r1; ++i) {
        const float * __restrict rowX = X + (size_t)i * n;
        float * __restrict rowT = T + (size_t)i * n;

        if (likely(i + 1 < r1)) {
            __builtin_prefetch(rowX + n, 0, 1);
            __builtin_prefetch(rowT + n, 1, 1);
        }

        #pragma GCC ivdep
        for (int j = 0; j < n; ++j) {
            const double sd = sds[j];
            if (sd == 0.0) {
                rowT[j] = 0.0f;
            } else {
                rowT[j] = (float)(((double)rowX[j] - means[j]) / sd);
            }
        }
    }
}

static void *worker(void *arg) {
    Task *t = (Task*)arg;
    maybe_pin_to_cpu(t->use_affinity, t->cpu_id);
    if (t->two_phase_rows) {
        row_phase1_partial(t->X, t->n, t->r0, t->r1, t->psum_cols, t->pssq_cols);
    } else {
        zsn_cols_block(t->X, t->T, t->n, t->c0, t->c1);
    }
    return NULL;
}

static void *worker_phase2(void *arg) {
    Task *t = (Task*)arg;
    maybe_pin_to_cpu(t->use_affinity, t->cpu_id);
    row_phase2_normalize(t->X, t->T, t->n, t->r0, t->r1, t->means, t->sds);
    return NULL;
}

static void usage(const char *prog) {
    fprintf(stderr, "Usage: %s n t [--rows|--cols] [--seed=INT] [--cores=INT]\n", prog);
}

int main(int argc, char **argv) {
    if (argc < 3) { usage(argv[0]); return 1; }

    int n = atoi(argv[1]);
    int t = atoi(argv[2]);
    if (n <= 0 || t <= 0) { usage(argv[0]); return 1; }

    int two_phase_rows = (n >= 4096) ? 1 : 0;
    unsigned int seed = (unsigned int)time(NULL) ^ (unsigned int)clock();

    int online = get_online_cpus();
    int cores_to_use = (online > 1) ? (online - 1) : 1;

    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--rows") == 0) {
            two_phase_rows = 1;
        } else if (strcmp(argv[i], "--cols") == 0) {
            two_phase_rows = 0;
        } else if (strncmp(argv[i], "--seed=", 8) == 0) {
            seed = (unsigned int)strtoul(argv[i] + 8, NULL, 10);
        } else if (strncmp(argv[i], "--cores=", 9) == 0) {
            cores_to_use = (int)strtol(argv[i] + 9, NULL, 10);
            if (cores_to_use <= 0 || cores_to_use > online) {
                fprintf(stderr, "WARN: --cores=%d invalid; using default = %d\n",
                        cores_to_use, (online > 1) ? (online - 1) : 1);
                cores_to_use = (online > 1) ? (online - 1) : 1;
            }
        } else {
            usage(argv[0]); return 1;
        }
    }

    if (t > n) t = n;

    float *X = make_nonzero_int_matrix(n, &seed);
    float *T = (float*)xaligned_malloc((size_t)n * (size_t)n * sizeof(float));
    ThreadSlot *slots = (ThreadSlot*)xaligned_malloc((size_t)t * sizeof(ThreadSlot));

    int *cpu_ids = (int*)xaligned_malloc((size_t)cores_to_use * sizeof(int));
    for (int k = 0; k < cores_to_use; ++k) cpu_ids[k] = k;

    double t0 = wall_seconds();

    if (!two_phase_rows) {
        int base = n / t, rem = n % t, col = 0;
        for (int k = 0; k < t; ++k) {
            int width = base + (k < rem ? 1 : 0);
            slots[k].task.X = X;
            slots[k].task.T = T;
            slots[k].task.n = n;
            slots[k].task.c0 = col;
            slots[k].task.c1 = col + width;
            slots[k].task.two_phase_rows = 0;
            slots[k].task.thread_index = k;
            slots[k].task.use_affinity = 1;
            slots[k].task.cpu_id = cpu_ids[k % cores_to_use];
            col += width;
        }
        for (int k = 0; k < t; ++k) pthread_create(&slots[k].th, NULL, worker, &slots[k].task);
        for (int k = 0; k < t; ++k) pthread_join(slots[k].th, NULL);

    } else {
        int base = n / t, rem = n % t, row = 0;

        const size_t pad_doubles = 64 / sizeof(double);
        const size_t stride = ((size_t)n + pad_doubles - 1) / pad_doubles * pad_doubles;

        double *partials_sum = (double*)xaligned_malloc((size_t)t * stride * sizeof(double));
        double *partials_ssq = (double*)xaligned_malloc((size_t)t * stride * sizeof(double));

        for (int k = 0; k < t; ++k) {
            int height = base + (k < rem ? 1 : 0);
            slots[k].task.X = X;
            slots[k].task.T = T;
            slots[k].task.n = n;
            slots[k].task.r0 = row;
            slots[k].task.r1 = row + height;
            slots[k].task.two_phase_rows = 1;
            slots[k].task.thread_index = k;
            slots[k].task.psum_cols = partials_sum + (size_t)k * stride;
            slots[k].task.pssq_cols = partials_ssq + (size_t)k * stride;
            slots[k].task.use_affinity = 1;
            slots[k].task.cpu_id = cpu_ids[k % cores_to_use];
            slots[k].task.stride = stride;
            row += height;
        }

        for (int k = 0; k < t; ++k) pthread_create(&slots[k].th, NULL, worker, &slots[k].task);
        for (int k = 0; k < t; ++k) pthread_join(slots[k].th, NULL);

        double *means = (double*)xaligned_malloc((size_t)n * sizeof(double));
        double *sds   = (double*)xaligned_malloc((size_t)n * sizeof(double));

        for (int j = 0; j < n; ++j) {
            double s = 0.0, q = 0.0;
            for (int k = 0; k < t; ++k) {
                s += partials_sum[(size_t)k * stride + j];
                q += partials_ssq[(size_t)k * stride + j];
            }
            const double mean = s / (double)n;
            double var  = (q / (double)n) - (mean * mean);
            if (var < 0.0) var = 0.0;
            means[j] = mean;
            sds[j]   = sqrt(var);
        }

        for (int k = 0; k < t; ++k) {
            slots[k].task.means = means;
            slots[k].task.sds   = sds;
            pthread_create(&slots[k].th, NULL, worker_phase2, &slots[k].task);
        }
        for (int k = 0; k < t; ++k) pthread_join(slots[k].th, NULL);

        free(means);
        free(sds);
        free(partials_sum);
        free(partials_ssq);
    }

    double t1 = wall_seconds();
    printf("time elapsed: %.6f seconds\n", t1 - t0);

    free(cpu_ids);
    free(slots);
    free(T);
    free(X);
    return 0;
}
