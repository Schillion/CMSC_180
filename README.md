# CMSC 180 — Parallel and Distributed Computing

Laboratory Research Activities for CMSC 180 at the University of the Philippines Los Baños.

The five labs form a progression from serial computation → shared-memory parallelism → CPU-affine parallelism → distributed socket programming → distributed parallel computation.

---

## Lab 01 — Serial Z-Score Normalization (`lab01.py`)

Baseline serial implementation in Python. Normalizes each column of an n×n matrix to zero mean and unit variance. Used as the timing baseline for all subsequent labs.

**Run:**
```bash
python lab01.py <n>
```

---

## Lab 02 — Multithreaded Z-Score Normalization (`ra02.c`)

Parallel implementation using POSIX threads (pthreads). Supports two decomposition strategies:

- **Column-mode** (default for small n): each thread owns a column slice; computes mean and SD in one pass using Welford's online algorithm.
- **Row-mode** (`--rows`): two-phase approach — phase 1 computes per-thread partial sums/sum-of-squares over row slices; master thread reduces to global means/SDs; phase 2 normalizes rows in parallel.

**Compile & run (Linux/WSL):**
```bash
gcc -O2 -pthread ra02.c -o ra02 -lm
./ra02 <n> <t> [--rows] [--seed=INT]
```

---

## Lab 03 — Core-Affine Threaded Z-Score Normalization (`ra03.c`)

Extends Lab 02 with CPU core affinity (`pthread_setaffinity_np`). Each thread is pinned to a dedicated physical core to eliminate OS-level context switching and cache thrashing. Uses 64-byte-aligned allocations (`posix_memalign`) and cache-line-padded partial arrays to prevent false sharing. Auto-detects available cores and leaves one free by convention.

**Compile & run (Linux/WSL):**
```bash
gcc -O3 -Ofast -march=native -pthread ra03.c -o ra03 -lm
./ra03 <n> <t> [--rows|--cols] [--seed=INT] [--cores=INT]
```

---

## Lab 04 — Distributed Matrix Transfer with Checksum (`ra04.c`)

Introduces TCP socket programming in a master/slave architecture. The master reads slave endpoints from `config.txt`, connects to each slave, and streams a block of matrix rows. Each slave receives its block, computes a 64-bit checksum, and sends an acknowledgement packet back. The master verifies each checksum.

**config.txt format:**
```
127.0.0.1 9001
127.0.0.1 9002
```

**Compile & run (Linux/WSL):**
```bash
gcc -O2 ra04.c -o ra04
# Start slaves first:
./ra04 <n> <port> 1
# Then run master:
./ra04 <n> 0 0
```

---

## Lab 05 — Distributed Z-Score Normalization (`ra05.c`)

Combines all previous labs. The master distributes columns of matrix X to slave processes over TCP sockets. Each slave computes Z-score normalization on its assigned columns and returns the result along with a computation-time report. The master reassembles the full normalized matrix T using `mmap`-backed file storage (`T.bin`). Slaves optionally pin to a specific CPU core.

**Compile & run (Linux/WSL):**
```bash
gcc -O2 ra05.c -o ra05 -lm
# Start slaves:
./ra05 <n> <port> 1 [core_id]
# Run master:
./ra05 <n> 0 0
```

---

## Summary

| Lab | Method | Language | Key concept |
|-----|--------|----------|-------------|
| 01 | Serial | Python | Baseline |
| 02 | pthreads | C | Shared-memory parallelism |
| 03 | pthreads + affinity | C | Core pinning, false-sharing prevention |
| 04 | TCP sockets | C | Master/slave, checksum verification |
| 05 | Distributed + mmap | C | Distributed parallelism, file-backed output |
