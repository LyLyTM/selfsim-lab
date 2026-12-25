"""Exact level approximations for two-base self-similar sets on the line.

The line example studied here is the union of two digit families

    F_D = { x -> (x + j) / D : 1 <= j <= D - 2 }

with D = M = 4**s and D = N = 3**s in the same iterated function
system.  A single family forbids the extreme base-D digits 0 and D-1;
the union lets every step choose base M or base N, which creates heavy
overlap.  Level-k approximations A_k = F(A_{k-1}), A_0 = [0, 1], are
computed exactly with fractions.Fraction interval unions, so every
measure / component / gap number for the line is exact.  A_k decreases
to the attractor K, hence measure(A_k) is an upper bound for the
Lebesgue measure of K, never a lower bound.

The plane example (four similarities with ratios a = 2**(-1/m) and
b = 1 - a) is explored numerically with float rectangles; those
numbers are labelled as numerical wherever they are reported.
"""

from __future__ import annotations

import bisect
import math
from fractions import Fraction

Interval = tuple[Fraction, Fraction]
# A family is (base D, tuple of allowed digits j).
Family = tuple[int, tuple[int, ...]]


def family(base: int, digits=None) -> Family:
    """Digit family F_base; default digits are 1..base-2 (extremes removed)."""
    if base < 3:
        raise ValueError("base must be at least 3")
    if digits is None:
        digits = tuple(range(1, base - 1))
    return (base, tuple(digits))


def two_base(s: int) -> list[Family]:
    """The paper's line system for a given s: F_{4**s} union F_{3**s}."""
    if s < 1:
        raise ValueError("s must be positive")
    return [family(4 ** s), family(3 ** s)]


def merge_intervals(intervals) -> list[Interval]:
    """Merge a collection of closed intervals into sorted components."""
    out: list[Interval] = []
    for a, b in sorted(intervals):
        if a > b:
            raise ValueError("interval with a > b")
        if out and a <= out[-1][1]:
            if b > out[-1][1]:
                out[-1] = (out[-1][0], b)
        else:
            out.append((a, b))
    return out


def apply_families(families, components) -> list[Interval]:
    """One IFS step: union of f(C) over all maps f and components C."""
    pieces = []
    for base, digits in families:
        for j in digits:
            for a, b in components:
                pieces.append(((a + j) / base, (b + j) / base))
    return merge_intervals(pieces)


def level(families, k: int) -> list[Interval]:
    """Exact level-k approximation A_k starting from A_0 = [0, 1]."""
    if k < 0:
        raise ValueError("k must be nonnegative")
    components = [(Fraction(0), Fraction(1))]
    for _ in range(k):
        components = apply_families(families, components)
    return components


def measure(components) -> Fraction:
    return sum((b - a for a, b in components), Fraction(0))


def gaps(components) -> list[Fraction]:
    """Lengths of the open gaps between consecutive components."""
    return [components[i + 1][0] - components[i][1]
            for i in range(len(components) - 1)]


def max_gap(components) -> Fraction:
    g = gaps(components)
    return max(g) if g else Fraction(0)


def max_component(components) -> Fraction:
    return max(b - a for a, b in components)


def sum_ratios(families) -> Fraction:
    """Sum of contraction ratios; < 1 forces Lebesgue measure zero."""
    return sum((Fraction(len(digits), base) for base, digits in families),
               Fraction(0))


def single_base_measure(base: int, k: int) -> Fraction:
    """Exact measure of the level-k approximation for one family F_base.

    The images of [0, 1] tile [1/base, (base-1)/base] without overlap
    (they only touch), and the same holds inside every component, so
    the measure multiplies by (base-2)/base at every level.
    """
    return Fraction(base - 2, base) ** k


def hausdorff_dim_single(base: int) -> float:
    """Similarity dimension log(base-2)/log(base) of one digit family."""
    return math.log(base - 2) / math.log(base)


def contains(components, x: Fraction) -> bool:
    starts = [a for a, _ in components]
    i = bisect.bisect_right(starts, x) - 1
    return i >= 0 and components[i][0] <= x <= components[i][1]


def parity_census(s: int, h: int, extra_levels: int = 3) -> dict:
    """How many points k / M**h (M = 4**s) survive in A_{h+extra}.

    The paper proves that for odd s >= 65 no odd k point lies in the
    attractor at all; those points are dense, which forces empty
    interior.  For small s this census shows the obstruction is not
    yet visible at finite level.
    """
    m = 4 ** s
    components = level(two_base(s), h + extra_levels)
    odd_in = odd_total = even_in = even_total = 0
    for k in range(1, m ** h):
        inside = contains(components, Fraction(k, m ** h))
        if k % 2:
            odd_total += 1
            odd_in += inside
        else:
            even_total += 1
            even_in += inside
    return {"odd_in": odd_in, "odd_total": odd_total,
            "even_in": even_in, "even_total": even_total}


def geometric_limit_estimate(values) -> float:
    """Extrapolate a decreasing sequence assuming geometric differences.

    This is only an estimate for reporting; exact statements in this
    lab use the level values themselves.
    """
    if len(values) < 3:
        raise ValueError("need at least three values")
    v = [float(x) for x in values]
    d_last = v[-2] - v[-1]
    d_prev = v[-3] - v[-2]
    if d_prev <= 0:
        return v[-1]
    ratio = d_last / d_prev
    if ratio >= 1:
        return v[-1]
    return v[-1] - d_last * ratio / (1 - ratio)


# ---------------------------------------------------------------------------
# Plane example (numerical): a = 2**(-1/m), b = 1 - a, maps for j = 0, 1
#   F_{0,j}(x, y) = (a (x + j), a y)
#   F_{1,j}(x, y) = (b (x + j), a + b y)
# The attractor lies in [0, a/b] x [0, 1]: x <= a/b is preserved because
# a (a/b + 1) = a/b and b (a/b + 1) = a + b = 1 <= a/b for a >= 1/2.
# ---------------------------------------------------------------------------

def plane_ratios(m: int) -> tuple[float, float]:
    if m < 2:
        raise ValueError("m must be at least 2")
    a = 2.0 ** (-1.0 / m)
    return a, 1.0 - a


def plane_rectangles(m: int, k: int):
    """Level-k rectangles (x0, y0, x1, y1) from the invariant box."""
    a, b = plane_ratios(m)
    rects = [(0.0, 0.0, a / b, 1.0)]
    for _ in range(k):
        nxt = []
        for x0, y0, x1, y1 in rects:
            for j in (0, 1):
                nxt.append((a * (x0 + j), a * y0, a * (x1 + j), a * y1))
                nxt.append((b * (x0 + j), a + b * y0, b * (x1 + j), a + b * y1))
        rects = nxt
    return rects


def _union_length(intervals) -> float:
    total = 0.0
    end = None
    for s, e in sorted(intervals):
        if end is None or s > end:
            total += e - s
            end = e
        elif e > end:
            total += e - end
            end = e
    return total


def plane_area(rects) -> float:
    """Exact area of a union of axis-aligned rectangles (float inputs)."""
    xs = sorted({r[0] for r in rects} | {r[2] for r in rects})
    total = 0.0
    for i in range(len(xs) - 1):
        xm = (xs[i] + xs[i + 1]) / 2
        cover = [(r[1], r[3]) for r in rects if r[0] <= xm <= r[2]]
        if cover:
            total += (xs[i + 1] - xs[i]) * _union_length(cover)
    return total


def plane_section(rects, y: float):
    """(total length, longest interval, #components) of the section at y."""
    pieces = sorted((r[0], r[2]) for r in rects if r[1] <= y <= r[3])
    merged = []
    for s, e in pieces:
        if merged and s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    if not merged:
        return 0.0, 0.0, 0
    return (sum(e - s for s, e in merged),
            max(e - s for s, e in merged), len(merged))
