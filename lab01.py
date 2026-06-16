import sys, time, random
from math import sqrt

def make_nonzero_int_matrix(n):
    X = [[0]*n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            v = 0
            while v == 0:
                v = random.randint(-9, 9)
            X[i][j] = v
    return X

def zsn(X, m, n):
    for j in range(n):
        s = 0.0
        for i in range(m):
            s += X[i][j]
        a = s / m

        sq = 0.0
        for i in range(m):
            d = X[i][j] - a
            sq += d * d
        d = sqrt(sq / m)

        if d == 0.0:
            for i in range(m):
                X[i][j] = 0.0
        else:
            invd = 1.0 / d
            for i in range(m):
                X[i][j] = (X[i][j] - a) * invd
    return X

def main():
    data = sys.stdin.read().strip()
    if data:
        n = int(data.split()[0])
    elif len(sys.argv) >= 2:
        n = int(sys.argv[1])
    else:
        print("Provide n via stdin or argv")
        return

    X = make_nonzero_int_matrix(n)
    time_before = time.perf_counter()
    zsn(X, n, n)
    time_after = time.perf_counter()
    time_elapsed = time_after - time_before
    print(f"time elapsed: {time_elapsed:.4f} seconds")

if __name__ == "__main__":
    main()
