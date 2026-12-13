from dataclasses import replace
from fractions import Fraction
from itertools import product
from random import Random
from unittest import TestCase, main
from unittest.mock import patch

from exact_vector_balancing import Balancer, Certificate, balance, verify


def oracle(pairs):
    """Select by recomputing the full history for each possible next bit."""
    if not pairs:
        return Certificate((), (), 0)
    bits = []
    for end in range(len(pairs)):
        options = []
        for bit in (0, 1):
            history = list(zip(pairs[:end + 1], bits + [bit]))
            d = tuple(sum(ab[c][j] for ab, c in history)
                      - sum(ab[1 - c][j] for ab, c in history)
                      for j in range(len(pairs[0][0])))
            options.append((sum(x**2 for x in d), bit, d))
        _, bit, d = min(options)
        bits.append(bit)
    budget = sum((a - b)**2 for l, r in pairs for a, b in zip(l, r))
    return Certificate(tuple(bits), d, budget)


class BalancingTests(TestCase):
    def test_example_and_one_pass(self):
        pairs = [((8, 1), (2, 1)), ((7, 5), (3, 2)), ((4, 9), (1, 2))]
        cert = balance((iter(a), iter(b)) for a, b in pairs)
        self.assertEqual(cert, Certificate((0, 1, 0), (5, 4), 119))
        self.assertEqual(cert.norm2, 41)
        self.assertTrue(verify(iter(pairs), cert))
        self.assertEqual(balance([]), Certificate((), (), 0))
        self.assertTrue(verify([], balance([])))

    def test_exhaustive_small_oracle(self):
        cases = 0
        for alphabet in (list(product(product(range(-1, 2), repeat=1), repeat=2)),
                         [(d, (0, 0)) for d in product(range(-1, 2), repeat=2)]):
            for n in range(4):
                for seq in product(alphabet, repeat=n):
                    self.assertEqual(balance(seq), oracle(seq))
                    self.assertTrue(verify(seq, balance(seq)))
                    cases += 1
        self.assertEqual(cases, 1640)

    def test_seeded_properties(self):
        rng = Random(517)
        for _ in range(2000):
            d = rng.randrange(1, 7)
            def vec():
                return tuple(rng.randrange(-100, 101) for _ in range(d))
            pairs = [(vec(), vec()) for _ in range(rng.randrange(1, 10))]
            cert = balance(pairs)
            self.assertEqual(cert, oracle(pairs))
            self.assertTrue(verify(iter(pairs), cert))
            state = Balancer()
            for (a, b), expected in zip(pairs, cert.choices):
                self.assertEqual(state.choose(a, b), expected)
                self.assertLessEqual(state.norm2, state.budget)
            offset = vec()
            def translate(v):
                return tuple(x + y for x, y in zip(v, offset))
            self.assertEqual(balance((translate(a), translate(b)) for a, b in pairs), cert)

    def test_orthogonal_ties_make_bound_sharp(self):
        state = Balancer()
        for i in range(64):
            self.assertEqual(state.choose(tuple(int(j == i) for j in range(64)), (0,) * 64), 0)
            self.assertEqual(state.norm2, state.budget)
        self.assertEqual(state.budget, 64)

    def test_large_integer_near_cancellation(self):
        m = 2**8192
        pairs = [((m, m - 1), (0, 0)), ((m, -m - 1), (0, 0))]
        # Second dot product is exactly +1 despite cancellation at magnitude 2**16384.
        cert = balance(pairs)
        self.assertEqual(cert.choices, (0, 1))
        self.assertEqual(cert.discrepancy, (0, 2 * m))
        self.assertTrue(verify(pairs, cert))

    def test_scaled_rationals(self):
        scale = 10**200 + 39
        pairs = [((Fraction(x, scale),), (Fraction(y, scale),))
                 for x, y in [(4, 3), (9, 7), (-3, 17), (5, 5)]]
        scaled = [(tuple(int(x * scale) for x in a), tuple(int(y * scale) for y in b))
                  for a, b in pairs]
        cert = balance(scaled)
        self.assertEqual(cert, replace(oracle(pairs), discrepancy=(19,), budget=405))
        self.assertEqual(Fraction(cert.discrepancy[0], scale), oracle(pairs).discrepancy[0])
        self.assertEqual(Fraction(cert.budget, scale**2), oracle(pairs).budget)
        self.assertTrue(verify(scaled, cert))

    def test_tampering_and_independent_replay(self):
        pairs = [((1,), (0,)), ((1,), (0,)), ((5,), (5,))]
        cert = balance(pairs)
        with patch.object(Balancer, "choose", side_effect=AssertionError):
            self.assertTrue(verify(pairs, cert))
            for bits in ((0, 1), (0, 1, 0, 0), (False, 1, 0), (0, 1, 2), (0, 1, 1), (1, 0, 0)):
                self.assertFalse(verify(pairs, replace(cert, choices=bits)))
            for false_cert in (replace(cert, discrepancy=(False,)), replace(cert, discrepancy=(1,)),
                               replace(cert, budget=3), replace(cert, budget=2.0), None):
                self.assertFalse(verify(pairs, false_cert))
            self.assertFalse(verify(pairs[:-1], cert))

    def test_invalid_inputs_do_not_advance_state(self):
        state = Balancer()
        state.choose([4], [2])
        for a, b, exc in [([], [], ValueError), ([1], [1, 2], ValueError),
                          ([1, 2], [1, 2], ValueError), ([True], [0], TypeError),
                          ([2.0], [0], TypeError), ([Fraction(1, 2)], [0], TypeError)]:
            with self.assertRaises(exc):
                state.choose(a, b)
            self.assertEqual((state.discrepancy, state.budget), ((2,), 4))
        self.assertEqual(state.choose([2], [1]), 1)


if __name__ == "__main__":
    main()
