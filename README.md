# Exact vector balancing

Split each incoming pair of work items between two teams. Each item has
several integer costs, such as compute time and memory usage. At each step,
choose the assignment that minimizes the **current squared Euclidean gap**
between team totals. Ties give the first item to team A.

Python 3.10+, standard library only. Copy `exact_vector_balancing.py` next
to your script. No installation or service needed.

## Streaming

```python
from exact_vector_balancing import Balancer

state = Balancer()
for pair in [((8, 1), (2, 1)), ((7, 5), (3, 2)), ((4, 9), (1, 2))]:
    i = state.choose(*pair)
    print("A:", pair[i], "B:", pair[1 - i])

assert state.discrepancy == (5, 4)  # total A minus total B
assert state.norm2 == 41
assert state.budget == 119
```

For ordinary signed-vector balancing, pair each vector with a zero vector.
Index 0 gives a positive sign and index 1 a negative sign.

## Auditable batch

```python
from exact_vector_balancing import balance, verify

pairs = [((8, 1), (2, 1)), ((7, 5), (3, 2)), ((4, 9), (1, 2))]
cert = balance(iter(pairs))
assert cert.choices == (0, 1, 0)
assert verify(iter(pairs), cert)
```

The immutable certificate stores choices, final discrepancy and budget.
Verification needs a fresh pass over the original pairs. It keeps separate
totals, evaluates both assignment costs directly, and checks each choice,
tie, prefix bound and final result without calling the chooser. This checks
the calculation, not input provenance or cryptographic integrity.

## Guarantee and limits

This is the standard **method of conditional expectations** applied to
independent fair assignments. For the current gap `D` and pair difference
`v = left - right`, the two next gaps are `D + v` and `D - v`. Their mean
squared norm is `||D||² + ||v||²`. The smaller is at most that mean; we
select left precisely when `D · v <= 0`. Starting from zero, every prefix
therefore satisfies:

    squared gap <= sum of squared distances within pairs so far

The bound is attained on orthogonal differences. This greedy algorithm
does not minimize the final gap over all assignments, and changing input
order can change the result. Rescale costs if the units are not comparable.

- Vectors must have the same positive dimension. Coordinates must be
  built-in integers; negative values are fine. Floats and booleans are
  rejected. An empty input stream has gap `()` and budget 0.
- For rational data, multiply every coordinate by a **common** positive
  denominator before processing. Divide the gap by this scale and both
  squared quantities by its square. No floating-point conversion is needed.
- Invalid vectors raise `ValueError` or `TypeError`; a failed call does not
  change the balancer. Verification returns `False` for a mismatched
  certificate and may stop before consuming the whole stream.
- Each step uses O(d) integer operations and O(d) working integers for d
  dimensions. The batch certificate also stores one index per pair.
  Arithmetic costs depend on bit length.

## Reproduce

```sh
python3 -B -m unittest -v
python3 -B benchmark.py
```

The tests compare against a full-history oracle on 1,640 small cases and
2,000 seeded inputs. They also exercise orthogonal ties, forged certificates,
scaled fractions and exact cancellation with 8,193-bit coordinates. The
benchmark generates the same 100,000 eight-dimensional pairs for each pass
and checks both implementations agree. Timings include generation.

MIT license.
