"""Online two-choice balancing in integer coordinates. Zero selects the left vector."""

from collections.abc import Iterable
from dataclasses import dataclass


Vector = tuple[int, ...]
Pairs = Iterable[tuple[Iterable[int], Iterable[int]]]


def _vector(values: Iterable[int]) -> Vector:
    v = tuple(values)
    if not v:
        raise ValueError("vectors must have at least one coordinate")
    if any(type(x) is not int for x in v):
        raise TypeError("coordinates must be built-in integers, not bools or floats")
    return v


def _pair(left: Iterable[int], right: Iterable[int], dimension: int) -> tuple[Vector, Vector]:
    a, b = _vector(left), _vector(right)
    if len(a) != len(b) or dimension not in (0, len(a)):
        raise ValueError("all vectors must have the same dimension")
    return a, b


def _norm2(v: Vector) -> int:
    return sum(x * x for x in v)


class Balancer:
    """Choose online without retaining prior pairs or choices."""

    def __init__(self) -> None:
        self._discrepancy: Vector = ()
        self._budget = 0

    @property
    def discrepancy(self) -> Vector:
        """Sum of selected vectors minus sum of rejected vectors."""
        return self._discrepancy

    @property
    def budget(self) -> int:
        """Sum of squared pair distances so far."""
        return self._budget

    @property
    def norm2(self) -> int:
        return _norm2(self._discrepancy)

    def choose(self, left: Iterable[int], right: Iterable[int]) -> int:
        """Return 0 for left or 1 for right. Ties always favor the left."""
        a, b = _pair(left, right, len(self._discrepancy))
        delta = tuple(x - y for x, y in zip(a, b))
        old = self._discrepancy or (0,) * len(delta)
        dot = sum(x * y for x, y in zip(old, delta))
        sign = -1 if dot > 0 else 1
        self._discrepancy = tuple(x + sign * y for x, y in zip(old, delta))
        self._budget += _norm2(delta)
        return int(sign == -1)


@dataclass(frozen=True, slots=True)
class Certificate:
    choices: tuple[int, ...]
    discrepancy: Vector
    budget: int

    @property
    def norm2(self) -> int:
        return _norm2(self.discrepancy)


def balance(pairs: Pairs) -> Certificate:
    """Process the input once, retaining the sequence of chosen indices."""
    state = Balancer()
    choices = tuple(state.choose(a, b) for a, b in pairs)
    return Certificate(choices, state.discrepancy, state.budget)


def verify(pairs: Pairs, cert: Certificate) -> bool:
    """Replay both alternatives at each step, without using the chooser."""
    if (type(cert) is not Certificate or type(cert.choices) is not tuple
            or type(cert.discrepancy) is not tuple or type(cert.budget) is not int
            or any(type(x) is not int for x in cert.discrepancy)):
        return False
    selected: Vector = ()
    rejected: Vector = ()
    budget = count = 0
    for left, right in pairs:
        a, b = _pair(left, right, len(selected))
        if count >= len(cert.choices):
            return False
        bit = cert.choices[count]
        if type(bit) is not int or bit not in (0, 1):
            return False
        if not selected:
            selected = rejected = (0,) * len(a)
        costs = []
        for chosen, other in ((a, b), (b, a)):
            costs.append(sum((x + u - y - v) ** 2
                             for x, u, y, v in zip(selected, chosen, rejected, other)))
        expected = 0 if costs[0] <= costs[1] else 1
        budget += sum((u - v) ** 2 for u, v in zip(a, b))
        if bit != expected or costs[bit] > budget:
            return False
        take, skip = (a, b) if bit == 0 else (b, a)
        selected = tuple(x + u for x, u in zip(selected, take))
        rejected = tuple(y + v for y, v in zip(rejected, skip))
        count += 1
    difference = tuple(x - y for x, y in zip(selected, rejected))
    return (count == len(cert.choices) and difference == cert.discrepancy
            and budget == cert.budget)
