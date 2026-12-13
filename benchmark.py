"""Seeded end-to-end timings, including input generation. No external data."""

from random import Random
from time import perf_counter

from exact_vector_balancing import Balancer, balance, verify


def pairs(count, dimensions):
    rng = Random(2026)
    for _ in range(count):
        yield (tuple(rng.getrandbits(16) for _ in range(dimensions)),
               tuple(rng.getrandbits(16) for _ in range(dimensions)))


def main(count=100_000, dimensions=8):
    state = Balancer()
    start = perf_counter()
    for a, b in pairs(count, dimensions):
        state.choose(a, b)
    mid = perf_counter()
    cert = balance(pairs(count, dimensions))
    end = perf_counter()
    if not verify(pairs(count, dimensions), cert):
        raise RuntimeError("certificate verification failed")
    stop = perf_counter()
    if (cert.discrepancy, cert.budget) != (state.discrepancy, state.budget):
        raise RuntimeError("stream and batch disagree")
    print(f"{count:,} pairs, {dimensions} dimensions, seed 2026")
    print(f"stream {mid - start:.3f}s; batch {end - mid:.3f}s; verify {stop - end:.3f}s")
    print(f"squared discrepancy {cert.norm2:,} <= budget {cert.budget:,}")


if __name__ == "__main__":
    main()
