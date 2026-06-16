#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#include <inttypes.h>
#include <netdb.h>
#define MAX_SLAVES 64
#define MAXLINE 256

typedef struct {
    char host[128];
    int port;
} Slave;

typedef struct {
    uint32_t start_row;
    uint32_t rows;
    uint32_t cols;
} __attribute__((packed)) BlockHeader;

typedef struct {
    uint32_t start_row;
    uint32_t rows;
    uint64_t checksum;
} __attribute__((packed)) AckPacket;

static double now_seconds(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec / 1e6;
}

static void die(const char *msg) { perror(msg); exit(EXIT_FAILURE); }
static void must(int ok, const char *where) { if (!ok) die(where); }

static void send_all(int fd, const void *buf, size_t len) {
    const char *p = (const char *)buf;
    while (len) {
        ssize_t s = send(fd, p, len, 0);
        if (s < 0) { if (errno == EINTR) continue; die("send"); }
        p += s; len -= (size_t)s;
    }
}

static void recv_all(int fd, void *buf, size_t len) {
    char *p = (char *)buf;
    while (len) {
        ssize_t r = recv(fd, p, len, 0);
        if (r <= 0) { if (r < 0 && errno == EINTR) continue; die("recv"); }
        p += r; len -= (size_t)r;
    }
}

static inline int value_rc(uint32_t r, uint32_t c, uint32_t n) {
    uint32_t idx = r * n + c;
    uint32_t x = 1103515245u * idx + 12345u;
    return (int)((x ^ (x >> 16)) % 100) + 1;
}

static uint64_t stream_block_to_slave(int sock, uint32_t start_row, uint32_t rows, uint32_t n) {
    BlockHeader hdr = { start_row, rows, n };
    send_all(sock, &hdr, sizeof(hdr));

    uint64_t checksum = 0;
    int *rowbuf = (int *)malloc(n * sizeof(int));
    if (!rowbuf) die("malloc rowbuf");

    for (uint32_t r = 0; r < rows; ++r) {
        uint32_t gr = start_row + r;
        for (uint32_t c = 0; c < n; ++c) {
            int v = value_rc(gr, c, n);
            rowbuf[c] = v;
            checksum += (uint64_t)v;
        }
        send_all(sock, rowbuf, n * sizeof(int));
    }

    free(rowbuf);
    return checksum;
}

static AckPacket receive_block_from_master_and_ack(int sock) {
    BlockHeader hdr;
    recv_all(sock, &hdr, sizeof(hdr));

    uint32_t n = hdr.cols;
    uint32_t rows = hdr.rows;

    uint64_t checksum = 0;
    int *rowbuf = (int *)malloc(n * sizeof(int));
    if (!rowbuf) die("malloc rowbuf (slave)");

    for (uint32_t r = 0; r < rows; ++r) {
        recv_all(sock, rowbuf, n * sizeof(int));
        for (uint32_t c = 0; c < n; ++c) checksum += (uint64_t)rowbuf[c];
    }
    free(rowbuf);

    AckPacket ack = { hdr.start_row, rows, checksum };
    send_all(sock, &ack, sizeof(ack));
    return ack;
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

        char host[128];
        int port;
        if (sscanf(p, "%127s %d", host, &port) == 2) {
            if (count >= max_out) { fclose(fp); fprintf(stderr,"Too many slaves\n"); exit(1); }
            strncpy(out[count].host, host, sizeof(out[count].host)-1);
            out[count].host[sizeof(out[count].host)-1] = '\0';
            out[count].port = port;
            count++;
        }
    }
    fclose(fp);
    return count;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "Usage: %s <n> <port> <s>\n  s = 0 (master) or 1 (slave)\n", argv[0]);
        return 1;
    }
    uint32_t n = (uint32_t)strtoul(argv[1], NULL, 10);
    int my_port = atoi(argv[2]);
    int s = atoi(argv[3]);

    Slave slaves[MAX_SLAVES];
    int t = load_slaves("config.txt", slaves, MAX_SLAVES);
    if (t <= 0) { fprintf(stderr, "config.txt has no slaves\n"); return 1; }

    if (s == 0) {
        printf("MASTER: n=%u, t=%d\n", n, t);

        uint32_t base = n / (uint32_t)t;
        uint32_t rem  = n % (uint32_t)t;

        double time_before = now_seconds();

        for (int i = 0, rstart = 0; i < t; ++i) {
            uint32_t rows = base + (i < (int)rem ? 1u : 0u);

            int sock = socket(AF_INET, SOCK_STREAM, 0);
            must(sock >= 0, "socket");

            struct sockaddr_in addr;
            memset(&addr, 0, sizeof(addr));
            addr.sin_family = AF_INET;
            addr.sin_port = htons(slaves[i].port);

            if (inet_pton(AF_INET, slaves[i].host, &addr.sin_addr) != 1) {
                struct hostent *he = gethostbyname(slaves[i].host);
                if (!he) die("resolve host");
                memcpy(&addr.sin_addr, he->h_addr_list[0], he->h_length);
            }

            if (connect(sock, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
                fprintf(stderr, "MASTER: connect failed to %s:%d\n", slaves[i].host, slaves[i].port);
                die("connect");
            }

            uint64_t expect = stream_block_to_slave(sock, (uint32_t)rstart, rows, n);

            AckPacket ack;
            recv_all(sock, &ack, sizeof(ack));

            const char *ok = (ack.start_row == (uint32_t)rstart && ack.rows == rows && ack.checksum == expect)
                             ? "OK" : "MISMATCH";
            printf("MASTER: slave %d ack start_row=%u rows=%u checksum=%" PRIu64 " -> %s\n",
                   i+1, ack.start_row, ack.rows, ack.checksum, ok);

            close(sock);
            rstart += rows;
        }

        printf("MASTER: time_elapsed = %.6f seconds\n", now_seconds() - time_before);

    } else {
        int server = socket(AF_INET, SOCK_STREAM, 0);
        must(server >= 0, "socket");

        int reuse = 1;
        setsockopt(server, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));

        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons(my_port);

        must(bind(server, (struct sockaddr *)&addr, sizeof(addr)) == 0, "bind");
        must(listen(server, 8) == 0, "listen");

        printf("SLAVE: listening on *:%d ...\n", my_port);

        struct sockaddr_in cli;
        socklen_t clilen = sizeof(cli);
        int sock = accept(server, (struct sockaddr *)&cli, &clilen);
        must(sock >= 0, "accept");

        double time_before = now_seconds();
        AckPacket ack = receive_block_from_master_and_ack(sock);
        double time_after = now_seconds();

        printf("SLAVE: got start_row=%u rows=%u, checksum=%" PRIu64 "\n",
               ack.start_row, ack.rows, ack.checksum);
        printf("SLAVE: time_elapsed = %.6f seconds\n", (time_after - time_before));

        close(sock);
        close(server);
    }

    return 0;
}
