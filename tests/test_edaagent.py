import random
import unittest
from fractions import Fraction

from edaagent.core import (
    Design, anneal, anneal_vector, best_of, enumerate_3d, enumerate_all,
    evaluate, evaluate_3d, hill_climb, pareto_frontier, random_design,
    random_search, scalar_cost,
)


def small_design():
    # 3x3 die, 4 cells, hand-checkable nets.
    return Design(3, 3, 4, [
        ((0, 1), 1, True),
        ((1, 2), 2, False),
        ((0, 2, 3), 1, False),
    ])


class TestEvaluate(unittest.TestCase):
    def test_hand_computed(self):
        d = small_design()
        # cells at (0,0),(1,0),(2,0),(0,1): sites 0,1,2,3
        m = evaluate(d, (0, 1, 2, 3))
        self.assertEqual(m["hpwl"], 1 + 2 * 1 + (2 + 1))
        self.assertEqual(m["wire"], 1 + 2 * 1 + 3)  # MST of net3: 1+2
        self.assertEqual(m["area"], 3 * 2)
        self.assertEqual(m["overflow"], 0)  # capacity 2, max usage 2
        self.assertEqual(m["delay"], 1)

    def test_overflow_capacity_one(self):
        d = Design(3, 3, 3, [((0, 2), 1, False), ((1, 2), 1, False)],
                   capacity=1)
        # (0,0),(0,1),(2,0): both nets share edge (1,0)-(2,0)? net1 path
        # (0,0)->(2,0); net2 (0,1)->(2,1)->(2,0) horiz-first: no share.
        m = evaluate(d, (0, 3, 2))
        self.assertEqual(m["overflow"], 0)
        # (0,0),(1,0),(2,0): net2 path inside net1 path -> 1 shared edge
        m = evaluate(d, (0, 1, 2))
        self.assertEqual(m["overflow"], 1)
        self.assertEqual(m["congestion_pairs"], 1)
        self.assertEqual(m["power"], m["wire"] + 3)

    def test_hpwl_le_wire(self):
        rng = random.Random(7)
        for _ in range(30):
            d = random_design(rng, 4, 4, 5, 7)
            p = tuple(rng.sample(range(16), 5))
            m = evaluate(d, p)
            self.assertLessEqual(m["hpwl"], m["wire"])

    def test_two_pin_hpwl_equals_wire(self):
        d = Design(4, 4, 3, [((0, 1), 2, True), ((1, 2), 1, False)])
        m = evaluate(d, (0, 5, 15))
        self.assertEqual(m["hpwl"], m["wire"])

    def test_delay_penalises_hot_critical(self):
        d = Design(3, 3, 3, [((0, 2), 1, True), ((1, 2), 1, False),
                             ((0, 1), 1, False)], capacity=1)
        m = evaluate(d, (0, 1, 2))
        # critical net length 2, both its edges hot -> delay 2+4
        self.assertEqual(m["delay"], 6)


class TestCensus(unittest.TestCase):
    def test_census_size_and_optimum(self):
        d = small_design()
        cen = enumerate_all(d)
        self.assertEqual(len(cen), 9 * 8 * 7 * 6)
        joint = best_of(cen, lambda m: scalar_cost(m))
        hp = best_of(cen, lambda m: m["hpwl"])
        self.assertLessEqual(scalar_cost(joint[1]), scalar_cost(hp[1]))

    def test_joint_never_worse_than_sequential_tiebreak(self):
        rng = random.Random(11)
        for _ in range(3):
            d = random_design(rng, 3, 4, 4, 6)
            cen = enumerate_all(d)
            hp_min = min(m["hpwl"] for _, m in cen)
            seq_best = min(scalar_cost(m) for _, m in cen
                           if m["hpwl"] == hp_min)
            joint = min(scalar_cost(m) for _, m in cen)
            self.assertLessEqual(joint, seq_best)

    def test_pareto_frontier_nondominated(self):
        d = small_design()
        cen = enumerate_all(d)
        frontier, _ = pareto_frontier(cen, ("wire", "overflow", "delay"))
        for a in frontier:
            for b in frontier:
                if a != b:
                    self.assertFalse(all(b[i] <= a[i] for i in range(3)))

    def test_lambda_monotone_overflow(self):
        # Larger overflow penalty -> optimal overflow non-increasing.
        rng = random.Random(3)
        d = random_design(rng, 3, 4, 4, 7)
        cen = enumerate_all(d)
        prev = None
        for lam in (0, 1, 2, 4, 8, 16, 64):
            best = min(cen, key=lambda pm: scalar_cost(pm[1], lam=lam))
            if prev is not None:
                self.assertLessEqual(best[1]["overflow"], prev)
            prev = best[1]["overflow"]


class TestSearch(unittest.TestCase):
    def test_hill_climb_local_optimum(self):
        rng = random.Random(5)
        d = random_design(rng, 4, 4, 6, 8)
        best, cost, evals = hill_climb(d, rng)
        self.assertEqual(cost, scalar_cost(evaluate(d, best)))
        self.assertGreater(evals, 1)

    def test_anneal_beats_random_same_budget(self):
        rng = random.Random(9)
        d = random_design(rng, 5, 4, 7, 10)
        _, c_rand, _ = random_search(d, 3000, random.Random(1))
        _, c_ann, _ = anneal(d, 3000, random.Random(1))
        self.assertLess(c_ann, c_rand)

    def test_anneal_finds_exact_optimum_small(self):
        d = small_design()
        cen = enumerate_all(d)
        joint = min(scalar_cost(m) for _, m in cen)
        hits = 0
        for s in range(10):
            _, c, _ = anneal(d, 1500, random.Random(s))
            hits += c == joint
        self.assertGreaterEqual(hits, 8)

    def test_vector_anneal_runs(self):
        rng = random.Random(13)
        d = random_design(rng, 5, 4, 7, 10)
        best, cost, evals = anneal_vector(d, 2000, random.Random(2))
        self.assertEqual(evals, 2000)
        self.assertEqual(cost, scalar_cost(evaluate(d, best)))

    def test_search_respects_budget(self):
        rng = random.Random(17)
        d = random_design(rng, 4, 4, 5, 7)
        _, _, e1 = random_search(d, 123, rng)
        _, _, e2 = anneal(d, 123, rng)
        self.assertEqual((e1, e2), (123, 123))


class Test3D(unittest.TestCase):
    def test_footprint_and_via(self):
        d = Design(3, 3, 2, [((0, 1), 1, True)])
        same = evaluate_3d(d, ((0, 0), (0, 1)))
        cross = evaluate_3d(d, ((0, 0), (1, 1)))
        self.assertEqual(same["footprint"], 9)
        self.assertEqual(cross["wire"] - same["wire"], 2)  # via cost

    def test_enumerate_3d_symmetry(self):
        d = Design(2, 2, 3, [((0, 1), 1, True), ((1, 2), 1, False)])
        cen = enumerate_3d(d)
        self.assertTrue(all(p[0][0] == 0 for p, _ in cen))
        self.assertTrue(all(len(set(p)) == 3 for p, _ in cen))

    def test_3d_can_beat_2d_wire(self):
        # 4 cells fully connected-ish on 2x2 footprint: 3D stacking lets
        # every pair be close; compare best wire 3D (2x2x2) vs 2D 3x3.
        nets = [((i, j), 1, i == 0) for i in range(4) for j in range(i + 1, 4)]
        d3 = Design(2, 2, 4, nets)
        best3 = min(m["wire"] for _, m in enumerate_3d(d3))
        d2 = Design(3, 3, 4, nets)
        best2 = min(m["wire"] for _, m in enumerate_all(d2))
        self.assertLessEqual(best3, best2 + 2)


class TestDesignGen(unittest.TestCase):
    def test_random_design_has_critical(self):
        for s in range(20):
            d = random_design(random.Random(s), 4, 4, 5, 7)
            self.assertTrue(any(c for _, _, c in d.nets))
            self.assertTrue(all(2 <= len(p) <= 3 for p, _, _ in d.nets))

    def test_fraction_ratios(self):
        self.assertEqual(Fraction(1, 4) + Fraction(1, 4), Fraction(1, 2))


if __name__ == "__main__":
    unittest.main()
