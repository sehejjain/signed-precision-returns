"""Exhaustively check the first negative exterior-grid contrast in SM1."""

from fractions import Fraction
import json
from math import lcm
from pathlib import Path
from runpy import run_path

routines = run_path(
    str(Path(__file__).resolve().parents[1] / "artifact/independent/reproduce.py")
)
determinant = routines["det"]
minor = routines["minor"]


def quadratic_at_zero(values):
    """Interpolate the coefficients in increasing degree from f(0), f(1), f(2)."""
    y0, y1, y2 = values
    quadratic = Fraction(y2 - 2 * y1 + y0, 2)
    return y0, y1 - y0 - quadratic, quadratic


def evaluate(coefficients, index):
    constant, linear, quadratic = coefficients
    return (quadratic * index + linear) * index + constant


def main():
    f = Fraction
    diagonal = [1, 1, 1, 41, 2]
    base = [
        [3, 1, 1, f(1, 4), f(-1, 8)],
        [1, 3, 1, f(-1, 4), f(1, 3)],
        [1, 1, 3, f(1, 6), f(1, 4)],
        [f(1, 4), f(-1, 4), f(1, 6), 2, f(-1, 2)],
        [f(-1, 8), f(1, 3), f(1, 4), f(-1, 2), 3],
    ]
    q = [[f(value * diagonal[i] * diagonal[j]) for j, value in enumerate(row)]
         for i, row in enumerate(base)]
    h, t, path_load = f(3, 7), f(27), f(9, 7)
    matrix_scale = lcm(h.denominator, t.denominator, path_load.denominator,
                       *(entry.denominator for row in q for entry in row))
    indices = list(range(5))
    cofactor_indices = [[j for j in indices if j != i] for i in indices]
    numerators, denominators = [], []

    for x, y in ((0, 0), (h, 0), (0, h), (h, h)):
        values_n, values_d = [], []
        for index in range(3):
            load = [t + x, t + y, path_load, index * h, index * h]
            matrix = [[int(matrix_scale * (value + (load[i] if i == j else 0)))
                       for j, value in enumerate(row)] for i, row in enumerate(q)]
            values_d.append(determinant(matrix))
            values_n.append(matrix_scale * sum(
                minor(matrix, complement, complement)
                for complement in cofactor_indices
            ))
        # Only two diagonals vary with the grid index. Each determinant
        # and the trace numerator (sum of principal cofactors) have degree <= 2.
        numerator = quadratic_at_zero(values_n)
        denominator = quadratic_at_zero(values_d)
        scale = lcm(*(v.denominator for v in numerator + denominator))
        numerators.append(tuple(int(scale * v) for v in numerator))
        denominators.append(tuple(int(scale * v) for v in denominator))

    first_negative = 19_069
    for index in range(first_negative + 1):
        n0, n1, n2, n3 = (evaluate(poly, index) for poly in numerators)
        d0, d1, d2, d3 = (evaluate(poly, index) for poly in denominators)
        assert min(d0, d1, d2, d3) > 0
        signed_numerator = (
            n0 * d1 * d2 * d3 - n1 * d0 * d2 * d3
            - n2 * d0 * d1 * d3 + n3 * d0 * d1 * d2
        )
        if index < first_negative:
            assert signed_numerator >= 0, index
        else:
            assert signed_numerator < 0
    contrast = f(signed_numerator, d0 * d1 * d2 * d3)
    print(json.dumps({
        "smaller_loads_checked": first_negative,
        "first_negative_grid_index": first_negative,
        "step": str(h),
        "contrast_exact": str(contrast),
        "contrast_approx": float(contrast),
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
