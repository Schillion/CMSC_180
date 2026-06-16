#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <pthread.h>
#include <errno.h>

typedef struct {
    float *X;
    float *T;
    int n;
    int c0, c1;
    int r0, r1;
    double *psum_cols;
    double *pssq_cols;
    int thread_index;
    int two_phase_rows;
    double *sum_cols;
    double *sumsq_cols;
    const double *means;
    const double *sds;
} Task;

static inline size_t idx(int i, int j, int n) {
    return (size_t)i * (size_t)n + (size_t)j;
}

static float *make_nonzero_int_matrix(int n, unsigned int *rng) {
    float *X = (float*)malloc((size_t)n * (size_t)n * sizeof(float));
    if (!X) { fprintf(stderr, "ERROR: malloc X failed\n"); exit(1); }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            int v = 0;
            while (v == 0) {
                v = (int)((*rng = 1664525u * (*rng) + 1013904223u) % 19u) - 9;
            }
            X[idx(i,j,n)] = (float)v;
        }
    }
    return X;
}

static double wall_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void zsn_cols_block(const float *X, float *T, int n, int c0, int c1) {
    for (int j = c0; j < c1; ++j) {
        double sum = 0.0;
        for (int i = 0; i < n; ++i) sum += (double)X[idx(i,j,n)];
        double mean = sum / (double)n;

        double sq = 0.0;
        for (int i = 0; i < n; ++i) {
            double d = (double)X[idx(i,j,n)] - mean;
            sq += d * d;
        }
        double sd = sqrt(sq / (double)n);

        if (sd == 0.0) {
            for (int i = 0; i < n; ++i) T[idx(i,j,n)] = 0.0f;
        } else {
            double inv = 1.0 / sd;
            for (int i = 0; i < n; ++i) {
                T[idx(i,j,n)] = (float)(((double)X[idx(i,j,n)] - mean) * inv);
            }
        }
    }
}

static void row_phase1_partial(const float *X, int n, int r0, int r1, double *psum, double *pssq) {
    for (int j = 0; j < n; ++j) { psum[j] = 0.0; pssq[j] = 0.0; }
    for (int i = r0; i < r1; ++i) {
        const float *row = X + (size_t)i * n;
        for (int j = 0; j < n; ++j) {
            double v = (double)row[j];
            psum[j]  += v;
            pssq[j]  += v * v;
        }
    }
}

static void row_phase2_normalize(const float *X, float *T, int n, int r0, int r1,
                                 const double *means, const double *sds) {
    for (int i = r0; i < r1; ++i) {
        const float *rowX = X + (size_t)i * n;
        float *rowT = T + (size_t)i * n;
        for (int j = 0; j < n; ++j) {
            double sd = sds[j];
            if (sd == 0.0) rowT[j] = 0.0f;
            else rowT[j] = (float)(((double)rowX[j] - means[j]) / sd);
        }
    }
}

typedef struct {
    pthread_t th;
    Task task;
} ThreadSlot;

static void *worker(void *arg) {
    Task *t = (Task*)arg;
    if (!t->two_phase_rows) {
        zsn_cols_block(t->X, t->T, t->n, t->c0, t->c1);
    } else {
        row_phase1_partial(t->X, t->n, t->r0, t->r1, t->psum_cols, t->pssq_cols);
    }
    return NULL;
}

static void *worker_phase2(void *arg) {
    Task *t = (Task*)arg;
    row_phase2_normalize(t->X, t->T, t->n, t->r0, t->r1, t->means, t->sds);
    return NULL;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s n t [--rows] [--seed=INT]\n", prog);
}

int main(int argc, char **argv) {
    if (argc < 3) { usage(argv[0]); return 1; }

    int n = atoi(argv[1]);
    int t = atoi(argv[2]);
    if (n <= 0 || t <= 0) { usage(argv[0]); return 1; }

    int two_phase_rows = 0;
    unsigned int seed = (unsigned int)time(NULL) ^ (unsigned int)clock();

    for (int i = 3; i < argc; ++i) {
        if (strcmp(argv[i], "--rows") == 0) two_phase_rows = 1;
        else if (strncmp(argv[i], "--seed=", 8) == 0) {
            seed = (unsigned int)strtoul(argv[i] + 8, NULL, 10);
        } else {
            usage(argv[0]); return 1;
        }
    }

    if (t > n) t = n;

    float *X = make_nonzero_int_matrix(n, &seed);
    float *T = (float*)malloc((size_t)n * (size_t)n * sizeof(float));
    if (!T) { fprintf(stderr, "ERROR: malloc T failed\n"); exit(1); }

    ThreadSlot *slots = (ThreadSlot*)malloc((size_t)t * sizeof(ThreadSlot));
    if (!slots) { fprintf(stderr, "ERROR: malloc thread slots failed\n"); exit(1); }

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
            col += width;
        }
        for (int k = 0; k < t; ++k) pthread_create(&slots[k].th, NULL, worker, &slots[k].task);
        for (int k = 0; k < t; ++k) pthread_join(slots[k].th, NULL);
    } else {
        int base = n / t, rem = n % t, row = 0;
        double *partials_sum  = (double*)malloc((size_t)t * (size_t)n * sizeof(double));
        double *partials_ssq  = (double*)malloc((size_t)t * (size_t)n * sizeof(double));
        if (!partials_sum || !partials_ssq) { fprintf(stderr, "ERROR: malloc partials failed\n"); exit(1); }

        for (int k = 0; k < t; ++k) {
            int height = base + (k < rem ? 1 : 0);
            slots[k].task.X = X;
            slots[k].task.T = T;
            slots[k].task.n = n;
            slots[k].task.r0 = row;
            slots[k].task.r1 = row + height;
            slots[k].task.two_phase_rows = 1;
            slots[k].task.thread_index = k;
            slots[k].task.psum_cols = partials_sum + (size_t)k * n;
            slots[k].task.pssq_cols = partials_ssq + (size_t)k * n;
            row += height;
        }
        for (int k = 0; k < t; ++k) pthread_create(&slots[k].th, NULL, worker, &slots[k].task);
        for (int k = 0; k < t; ++k) pthread_join(slots[k].th, NULL);

        double *means = (double*)malloc((size_t)n * sizeof(double));
        double *sds   = (double*)malloc((size_t)n * sizeof(double));
        if (!means || !sds) { fprintf(stderr, "ERROR: malloc reductions failed\n"); exit(1); }

        for (int j = 0; j < n; ++j) {
            double s = 0.0, q = 0.0;
            for (int k = 0; k < t; ++k) {
                s += partials_sum[(size_t)k * n + j];
                q += partials_ssq[(size_t)k * n + j];
            }
            double mean = s / (double)n;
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

        free(partials_sum);
        free(partials_ssq);
        free(means);
        free(sds);
    }

    double t1 = wall_seconds();
    printf("time elapsed: %.6f seconds\n", t1 - t0);

    free(slots);
    free(T);
    free(X);
    return 0;
}
