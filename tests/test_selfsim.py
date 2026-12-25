import unittest
from fractions import Fraction

from selfsim.core import (
    contains, family, gaps, geometric_limit_estimate, hausdorff_dim_single,
    level, max_component, max_gap, measure, merge_intervals, parity_census,
    plane_area, plane_ratios, plane_rectangles, plane_section,
    single_base_measure, sum_ratios, two_base,
)


class TestIntervals(unittest.TestCase):
    def test_merge_touching_and_nested(self):
        iv = [(Fraction(1, 2), Fraction(1)), (Fraction(0), Fraction(1, 2)),
              (Fraction(1, 4), Fraction(1, 3)), (Fraction(2), Fraction(3))]
        self.assertEqual(merge_intervals(iv),
                         [(Fraction(0), Fraction(1)), (Fraction(2), Fraction(3))])

    def test_level_zero_and_one(self):
        comp = level(two_base(3), 1)
        # F_64 images tile [1/64, 63/64]; F_27 images lie inside it.
        self.assertEqual(comp, [(Fraction(1, 64), Fraction(63, 64))])
        self.assertEqual(measure(comp), Fraction(62, 64))

    def test_measure_decreasing_and_inside_outer_gaps(self):
        fams = two_base(2)
        vals = [measure(level(fams, k)) for k in range(6)]
        self.assertTrue(all(vals[i] > vals[i + 1] for i in range(5)))
        comp = level(fams, 3)
        self.assertGreaterEqual(comp[0][0], Fraction(1, 16))
        self.assertLessEqual(comp[-1][1], Fraction(15, 16))
        total_gap = comp[0][0] + sum(gaps(comp)) + (1 - comp[-1][1])
        self.assertEqual(measure(comp) + total_gap, 1)


class TestSingleBase(unittest.TestCase):
    def test_single_base_measure_formula(self):
        for base in (3, 4, 9, 16, 27):
            for k in range(5):
                comp = level([family(base)], k)
                self.assertEqual(measure(comp), single_base_measure(base, k))

    def test_single_base_components(self):
        comp = level([family(16)], 3)
        self.assertEqual(len(comp), 14 ** 2)  # level 1 is one interval
        self.assertEqual(max_gap(comp), Fraction(17, 2048))

    def test_dimension_tends_to_one(self):
        self.assertLess(hausdorff_dim_single(4), hausdorff_dim_single(64))
        self.assertGreater(hausdorff_dim_single(1024), 0.999)


class TestTwoBase(unittest.TestCase):
    def test_sum_ratios_threshold(self):
        self.assertEqual(sum_ratios(two_base(1)), Fraction(5, 6))
        self.assertLess(sum_ratios(two_base(1)), 1)
        self.assertGreater(sum_ratios(two_base(2)), 1)
        self.assertGreater(sum_ratios(two_base(3)), 1)

    def test_s1_exact_geometric_decay(self):
        # s=1: from level 2 on, measure multiplies by exactly 5/6 and
        # the component count by exactly 3, so L(K) = 0 for s=1.
        fams = two_base(1)
        for k in range(2, 8):
            comp = level(fams, k)
            self.assertEqual(measure(comp),
                             Fraction(3, 8) * Fraction(5, 6) ** (k - 2))
            self.assertEqual(len(comp), 3 ** (k - 2))

    def test_s2_s3_level_values(self):
        self.assertEqual(measure(level(two_base(2), 2)), Fraction(55, 64))
        self.assertAlmostEqual(float(measure(level(two_base(2), 7))),
                               0.850743, places=6)
        self.assertAlmostEqual(float(measure(level(two_base(3), 5))),
                               0.966544, places=6)

    def test_duplicate_base_is_single_base(self):
        dup = level([family(16), family(16)], 4)
        single = level([family(16)], 4)
        self.assertEqual(dup, single)

    def test_full_digits_give_interval(self):
        comp = level([family(16, range(16)), family(9)], 3)
        self.assertEqual(comp, [(Fraction(0), Fraction(1))])

    def test_removing_map_reduces_measure(self):
        full = measure(level(two_base(2), 4))
        cut = measure(level([family(16, list(range(2, 15))), family(9)], 4))
        self.assertLess(cut, full)

    def test_max_gap_persists_max_component_shrinks(self):
        fams = two_base(2)
        gap3 = max_gap(level(fams, 3))
        gap6 = max_gap(level(fams, 6))
        # a genuine complementary gap: it only widens as levels shrink,
        # converging to about 0.00463 instead of closing
        self.assertGreater(gap6, gap3)
        self.assertLess(float(gap6), 0.0047)
        self.assertLess(float(gap6 - gap3), 0.0001)
        self.assertLess(max_component(level(fams, 7)),
                        max_component(level(fams, 3)))

    def test_outer_endpoints(self):
        # min K = 1/(M-1) (fixed point of x -> (x+1)/M), so the outer
        # gaps of A_k increase to exactly 1/(M-1) on each side.
        for s, kmax in ((1, 6), (2, 5), (3, 4)):
            comp = level(two_base(s), kmax)
            self.assertLess(comp[0][0], Fraction(1, 4 ** s - 1))
            self.assertGreater(comp[0][0], Fraction(1, 4 ** s))
            self.assertEqual(comp[0][0], 1 - comp[-1][1])

    def test_contains(self):
        comp = level(two_base(2), 3)
        self.assertTrue(contains(comp, Fraction(1, 2)))
        self.assertFalse(contains(comp, Fraction(0)))
        self.assertFalse(contains(comp, Fraction(1)))


class TestParity(unittest.TestCase):
    def test_s1_small_h_odd_points_excluded(self):
        c = parity_census(1, 1)
        self.assertEqual(c["odd_in"], 0)
        c = parity_census(1, 2)
        self.assertEqual(c["odd_in"], 0)

    def test_small_s_obstruction_not_visible(self):
        # The paper needs odd s >= 65; at s=3 most odd points survive
        # finite levels, so finite census cannot replace the proof.
        c = parity_census(3, 1)
        self.assertGreater(c["odd_in"], c["odd_total"] // 2)


class TestPlane(unittest.TestCase):
    def test_ratios(self):
        for m in (2, 3, 5, 8):
            a, b = plane_ratios(m)
            self.assertAlmostEqual(a ** m, 0.5, places=12)
            self.assertAlmostEqual(a + b, 1.0, places=12)

    def test_area_decreasing(self):
        areas = [plane_area(plane_rectangles(3, k)) for k in range(1, 6)]
        self.assertTrue(all(areas[i] > areas[i + 1] for i in range(4)))
        self.assertGreater(areas[-1], 0)

    def test_section_mean_matches_area(self):
        rects = plane_rectangles(2, 6)
        secs = [plane_section(rects, (i + 0.5) / 200)[0] for i in range(200)]
        self.assertAlmostEqual(sum(secs) / 200, plane_area(rects), delta=0.02)

    def test_sections_contain_intervals(self):
        rects = plane_rectangles(4, 6)
        longest = [plane_section(rects, (i + 0.5) / 100)[1]
                   for i in range(100)]
        self.assertGreater(sum(x > 0.1 for x in longest), 80)


class TestEstimate(unittest.TestCase):
    def test_geometric_estimate(self):
        vals = [Fraction(1) - Fraction(1, 2) ** k for k in range(6)]
        self.assertAlmostEqual(geometric_limit_estimate(
            [1 - v for v in vals]), 0.0, places=9)


if __name__ == "__main__":
    unittest.main()
