"""Benchmark tables for selfsim-lab.  Run: python3 -m benchmarks.bench"""

from fractions import Fraction

from selfsim.core import (
    contains, family, gaps, geometric_limit_estimate, hausdorff_dim_single,
    level, max_component, max_gap, measure, parity_census, plane_area,
    plane_ratios, plane_rectangles, plane_section, single_base_measure,
    sum_ratios, two_base,
)


def table1_levels():
    print("== 1. Two-base system F_{4^s} u F_{3^s}: exact level measures ==")
    depths = {1: 10, 2: 7, 3: 5, 4: 3, 5: 2, 6: 2}
    for s, kmax in depths.items():
        fams = two_base(s)
        vals = [measure(level(fams, k)) for k in range(kmax + 1)]
        print(f"s={s} M={4**s} N={3**s} sum_ratios={float(sum_ratios(fams)):.6f}")
        print("   measures:", " ".join(f"{float(v):.6f}" for v in vals))
        if kmax >= 4:
            print(f"   geometric-difference limit estimate: "
                  f"{geometric_limit_estimate(vals):.6f} (estimate only)")


def table2_single_base():
    print("\n== 2. Single family ablation: measure ((D-2)/D)^k -> 0 ==")
    for base in (3, 4, 9, 16, 27, 64, 243, 1024):
        print(f"D={base:5d} ratio={(base-2)/base:.6f} "
              f"dim={hausdorff_dim_single(base):.6f} "
              f"measure k=5: {float(single_base_measure(base, 5)):.6f}")


def table3_components_gaps():
    print("\n== 3. Components, largest gap, largest component (exact) ==")
    for s, kmax in ((1, 8), (2, 7), (3, 5), (4, 3)):
        fams = two_base(s)
        for k in range(kmax + 1):
            comp = level(fams, k)
            print(f"s={s} k={k} components={len(comp):6d} "
                  f"max_gap={float(max_gap(comp)):.6f} "
                  f"max_component={float(max_component(comp)):.6f} "
                  f"outer_gaps={float(comp[0][0]):.6f}+"
                  f"{float(1 - comp[-1][1]):.6f}")


def table4_pair_census():
    print("\n== 4. Pair census F_D1 u F_D2, level-6 measure (float) ==")
    print("D1\\D2 " + " ".join(f"{d:6d}" for d in range(3, 13)))
    for d1 in range(3, 13):
        row = []
        for d2 in range(3, 13):
            comp = level([family(d1), family(d2)], 6)
            row.append(float(measure(comp)))
        print(f"{d1:4d}  " + " ".join(f"{v:.3f} " for v in row))


def table5_commensurate():
    print("\n== 5. Commensurate bases overlap badly ==")
    cases = [("F4 u F8", [family(4), family(8)]),
             ("F4 u F16", [family(4), family(16)]),
             ("F9 u F27", [family(9), family(27)]),
             ("F8 u F9", [family(8), family(9)]),
             ("F16 u F9 (s=2)", two_base(2)),
             ("F16 u F16 duplicate", [family(16), family(16)])]
    for name, fams in cases:
        vals = [float(measure(level(fams, k))) for k in range(7)]
        print(f"{name:22s} sum_ratios={float(sum_ratios(fams)):.4f} "
              + " ".join(f"{v:.4f}" for v in vals))


def table6_remove_map():
    print("\n== 6. Removing one map (s=2, exact level measures) ==")
    m_digits = list(range(1, 15))
    cases = [("full", two_base(2)),
             ("minus M-digit 1", [family(16, m_digits[1:]), family(9)]),
             ("minus M-digit 7", [family(16, [j for j in m_digits if j != 7]),
                                  family(9)]),
             ("minus N-digit 1", [family(16), family(9, list(range(2, 8)))]),
             ("M digits include 0,15", [family(16, range(16)), family(9)])]
    for name, fams in cases:
        vals = [float(measure(level(fams, k))) for k in range(6)]
        print(f"{name:24s} " + " ".join(f"{v:.6f}" for v in vals))


def table7_parity():
    print("\n== 7. Parity points k/M^h surviving in A_{h+3} (exact) ==")
    print("paper: odd k never in K for odd s>=65; small s is different")
    for s in (1, 2, 3, 4, 5):
        for h in (1, 2):
            if (4 ** s) ** h > 70000:
                continue
            c = parity_census(s, h)
            print(f"s={s} h={h} odd in {c['odd_in']}/{c['odd_total']}  "
                  f"even in {c['even_in']}/{c['even_total']}")


def table8_bound():
    print("\n== 8. Paper bound 1 - 2^44/3^s vs level data ==")
    for s in (3, 5, 10, 20, 40, 65, 67):
        bound_gap = 2 ** 44 / 3 ** s
        print(f"s={s:3d} bound gap 2^44/3^s = {bound_gap:.3e}   "
              f"level-1 outer gaps 2/4^s = {2 / 4**s:.3e}")
    print("level measures are upper bounds for L(K); the paper's lower")
    print("bound needs the full proof and only applies for odd s>=65.")


def table9_plane_area():
    print("\n== 9. Plane example: level areas (numerical) ==")
    for m in (2, 3, 4, 6, 8):
        a, b = plane_ratios(m)
        areas = [plane_area(plane_rectangles(m, k)) for k in range(1, 7)]
        print(f"m={m} a={a:.4f} b={b:.4f} box width a/b={a/b:.3f} "
              + " ".join(f"{v:.4f}" for v in areas))


def table10_plane_sections():
    print("\n== 10. Plane horizontal sections at level 6 (numerical) ==")
    for m in (2, 3, 4, 6):
        rects = plane_rectangles(m, 6)
        secs = [plane_section(rects, (i + 0.5) / 100) for i in range(100)]
        lens = [x[0] for x in secs]
        longest = [x[1] for x in secs]
        print(f"m={m} section length mean={sum(lens)/100:.4f} "
              f"min={min(lens):.4f} max={max(lens):.4f} | "
              f"longest interval mean={sum(longest)/100:.4f} "
              f"share>0.1: {sum(x > 0.1 for x in longest)/100:.2f}")


if __name__ == "__main__":
    table1_levels()
    table2_single_base()
    table3_components_gaps()
    table4_pair_census()
    table5_commensurate()
    table6_remove_map()
    table7_parity()
    table8_bound()
    table9_plane_area()
    table10_plane_sections()
