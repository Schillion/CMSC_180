#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <netdb.h>
#include <netinet/in.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/types.h>
#include <unistd.h>

#define MAX_SLAVES 64
#define MAXLINE 256

typedef struct {
    char host[128];
    int port;
} Slave;

typedef struct {
    uint32_t start_col;
    uint32_t cols;
    uint32_t rows;
} __attribute__((packed)) BlockHeader;

typedef struct {
    uint32_t start_col;
    uint32_t cols;
    double computation_time;
} __attribute__((packed)) SlaveReport;

static double now_seconds(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec / 1e6;
}

static void die(const char *msg) { perror(msg); exit(EXIT_FAILURE); }
static void must(int ok, const char *where) { if (!ok) die(where); }

static void send_all(int fd, const void *buf, size_t len) {
    const char *p = buf;
    while (len) {
        ssize_t s = send(fd, p, len, 0);
        if (s < 0) { if (errno == EINTR) continue; die("send"); }
        p += s; len -= (size_t)s;
    }
}

static void recv_all(int fd, void *buf, size_t len) {
    char *p = buf;
    while (len) {
        ssize_t r = recv(fd, p, len, 0);
        if (r <= 0) { if (r < 0 && errno == EINTR) continue; die("recv"); }
        p += r; len -= (size_t)r;
    }
}

static void pin_to_core(int core_id) {
    if (core_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET((unsigned)core_id, &set);
    if (sched_setaffinity(0, sizeof(set), &set) != 0) perror("sched_setaffinity");
}

static inline int value_rc(uint32_t r, uint32_t c, uint32_t n) {
    uint32_t idx = r * n + c;
    uint32_t x = 1103515245u * idx + 12345u;
    return (int)((x ^ (x >> 16)) % 100) + 1;
}

static int load_slaves(const char *path, Slave out[], int max_out) {
    FILE *fp = fopen(path, "r");
    if (!fp) die("open config.txt");

    int count = 0;
    char line[MAXLINE];
    while (fgets(line, sizeof(line), fp)) {
        char *p = line;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '\0' || *p == '\n' || *p == '#') continue;
        if (sscanf(p, "%127s %d", out[count].host, &out[count].port) == 2) {
            if (++count >= max_out) break;
        }
    }
    fclose(fp);
    return count;
}

static int connect_to_slave(const Slave *sl) {
    int sock = socket(AF_INET, SOCK_STREAM, 0);
    must(sock >= 0, "socket");

    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(sl->port);

    if (inet_pton(AF_INET, sl->host, &addr.sin_addr) != 1) {
        struct hostent *he = gethostbyname(sl->host);
        if (!he) die("resolve host");
        memcpy(&addr.sin_addr, he->h_addr_list[0], he->h_length);
    }

    must(connect(sock, (struct sockaddr *)&addr, sizeof(addr)) == 0, "connect");
    return sock;
}

static void send_columns_of_X(int sock, uint32_t start_col, uint32_t cols, uint32_t n) {
    BlockHeader hdr = { start_col, cols, n };
    send_all(sock, &hdr, sizeof(hdr));

    int *colbuf = malloc(n * sizeof(int));
    if (!colbuf) die("malloc colbuf");

    for (uint32_t c = 0; c < cols; ++c) {
        for (uint32_t r = 0; r < n; ++r)
            colbuf[r] = value_rc(r, start_col + c, n);
        send_all(sock, colbuf, n * sizeof(int));
    }
    free(colbuf);
}

typedef struct {
    int fd;
    double *map;
    size_t bytes;
} TStorage;

static TStorage open_T_storage(uint32_t n, const char *path) {
    TStorage st = {0};
    st.bytes = (size_t)n * n * sizeof(double);

    st.fd = open(path, O_CREAT | O_TRUNC | O_RDWR, 0644);
    if (st.fd < 0) die("open T.bin");
    must(ftruncate(st.fd, (off_t)st.bytes) == 0, "ftruncate");

    st.map = mmap(NULL, st.bytes, PROT_READ | PROT_WRITE, MAP_SHARED, st.fd, 0);
    if (st.map == MAP_FAILED) die("mmap");

    return st;
}

static void write_T_block(TStorage *st, uint32_t start_col, uint32_t cols,
                          uint32_t n, const double *buf) {
    size_t offset = (size_t)start_col * n * sizeof(double);
    memcpy((char *)st->map + offset, buf, (size_t)n * cols * sizeof(double));
}

static void finalize_T_storage(TStorage *st) {
    msync(st->map, st->bytes, MS_SYNC);
    munmap(st->map, st->bytes);
    close(st->fd);
}

static void slave_run(int port, int core_id) {
    pin_to_core(core_id);

    int server = socket(AF_INET, SOCK_STREAM, 0);
    must(server >= 0, "socket");

    int reuse = 1;
    setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

    struct sockaddr_in addr = {0};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = INADDR_ANY;
    addr.sin_port = htons(port);

    must(bind(server, (struct sockaddr *)&addr, sizeof(addr)) == 0, "bind");
    must(listen(server, 8) == 0, "listen");

    int sock = accept(server, NULL, NULL);
    must(sock >= 0, "accept");

    BlockHeader hdr;
    recv_all(sock, &hdr, sizeof(hdr));

    uint32_t n = hdr.rows, cols = hdr.cols;
    int *X = malloc((size_t)n * cols * sizeof(int));
    double *T = malloc((size_t)n * cols * sizeof(double));

    for (uint32_t c = 0; c < cols; ++c)
        recv_all(sock, &X[(size_t)c * n], n * sizeof(int));

    double t0 = now_seconds();

    for (uint32_t c = 0; c < cols; ++c) {
        double mean = 0.0, var = 0.0;
        for (uint32_t r = 0; r < n; ++r) mean += X[(size_t)c * n + r];
        mean /= n;

        for (uint32_t r = 0; r < n; ++r) {
            double d = X[(size_t)c * n + r] - mean;
            var += d * d;
        }
        double std = sqrt(var / n);
        if (std == 0.0) std = 1.0;

        for (uint32_t r = 0; r < n; ++r)
            T[(size_t)c * n + r] = (X[(size_t)c * n + r] - mean) / std;
    }

    double comp_time = now_seconds() - t0;

    send_all(sock, T, (size_t)n * cols * sizeof(double));

    SlaveReport rep = { hdr.start_col, hdr.cols, comp_time };
    send_all(sock, &rep, sizeof(rep));

    free(X);
    free(T);
    close(sock);
    close(server);
}

static void master_run(uint32_t n) {
    Slave slaves[MAX_SLAVES];
    int t = load_slaves("config.txt", slaves, MAX_SLAVES);

    uint32_t base = n / t, rem = n % t;
    TStorage st = open_T_storage(n, "T.bin");

    double t0 = now_seconds();
    uint32_t cstart = 0;

    for (int i = 0; i < t; ++i) {
        uint32_t cols = base + (i < (int)rem);
        int sock = connect_to_slave(&slaves[i]);

        send_columns_of_X(sock, cstart, cols, n);

        double *buf = malloc((size_t)n * cols * sizeof(double));
        recv_all(sock, buf, (size_t)n * cols * sizeof(double));
        write_T_block(&st, cstart, cols, n, buf);

        SlaveReport rep;
        recv_all(sock, &rep, sizeof(rep));

        free(buf);
        close(sock);
        cstart += cols;
    }

    finalize_T_storage(&st);
    printf("MASTER: time_elapsed = %.6f seconds\n", now_seconds() - t0);
}

int main(int argc, char **argv) {
    if (argc != 4 && argc != 5) return 1;

    uint32_t n = (uint32_t)strtoul(argv[1], NULL, 10);
    int port = atoi(argv[2]);
    int role = atoi(argv[3]);

    if (role == 0) {
        master_run(n);
    } else {
        int core_id = (argc == 5) ? atoi(argv[4]) : -1;
        slave_run(port, core_id);
    }
    return 0;
}
