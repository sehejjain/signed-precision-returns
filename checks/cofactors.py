"""Check the equality cases by principal cofactors, independently of inversion.

All determinant expansions use exact integers. The triangle also uses the
ring Z[sqrt(99)]. We clear denominators before testing equalities.
"""
from dataclasses import dataclass
from fractions import Fraction as F
from functools import cache
import json
from math import prod


@dataclass(frozen=True)
class Radical:
    """a + b sqrt(99), with 99 nonsquare."""
    a: int
    b: int

    def __add__(self, other):
        if isinstance(other, int):
            return Radical(self.a + other, self.b)
        return Radical(self.a + other.a, self.b + other.b)

    __radd__ = __add__

    def __mul__(self, other):
        if isinstance(other, int):
            return Radical(self.a * other, self.b * other)
        return Radical(self.a * other.a + 99 * self.b * other.b,
                       self.a * other.b + self.b * other.a)

    __rmul__ = __mul__


def pair_gains(q):
    """Return the two-singleton sum and the joint gain with a common factor."""
    @cache
    def det(rows, cols):
        if not rows:
            return 1
        # Laplace expansion in the last remaining row.
        row = q[rows[-1]]
        return sum((-1)**(len(rows) - 1 + k) * row[j]
                   * det(rows[:-1], cols[:k] + cols[k + 1:])
                   for k, j in enumerate(cols) if row[j] != 0)

    numerators, determinants = [], []
    for deleted in ((), (0,), (1,), (0, 1)):
        keep = tuple(i for i in range(len(q)) if i not in deleted)
        determinants.append(det(keep, keep))
        minors = [keep[:i] + keep[i + 1:] for i in range(len(keep))]
        numerators.append(sum(det(t, t) for t in minors))
    assert all(d != 0 and d != Radical(0, 0) for d in determinants)
    # Cofactor trace identity, multiplied by the product of the four determinants.
    f, fj, fk, fjk = [v * prod(determinants[:i] + determinants[i+1:])
                      for i, v in enumerate(numerators)]
    return 2*f + (-1)*fj + (-1)*fk, f + (-1)*fjk, prod(determinants)


def check():
    # The four states in Colbrook's Proposition 4.3, also called Proposition 11.
    colbrook = [[5, 1, -2], [1, 5, -2], [-2, -2, 6]]
    num, den, factor = pair_gains(colbrook)
    contrast = F(num - den, factor)
    assert contrast == F(-1, 1092)
    assert F(num, den) == (F(19, 28) - F(11, 26)) * 2 / (F(19, 28) - F(1, 6))

    # Three times the loaded precision in S3. The common scaling cancels.
    a = Radical(21, 2)
    num, den, _ = pair_gains([[a, 3, 3], [3, a, 3], [3, 3, 9]])
    assert den != Radical(0, 0)
    gamma = Radical(-198, 20)
    assert num == gamma * den
    # Dividing the excess by the singleton sum gives (10/sqrt(99) - 1)/2.
    assert Radical(0, 2) * (den + (-1)*num) == Radical(10, -1) * num

    equalities = []
    for n, diag, edge, leaf, expected in [(8, 12, 6, 2, F(8, 9)),
                                          (12, 40, 10, 4, F(24, 25))]:
        q = [[0] * n for _ in range(n)]
        q[0][0] = q[1][1] = diag
        q[0][1] = q[1][0] = edge
        for i in range(2, n):
            q[i][i] = leaf
            q[i][0] = q[i][1] = q[0][i] = q[1][i] = 1
        num, den, _ = pair_gains(q)
        assert den > 0 and F(num, den) == expected
        equalities.append([n, str(expected)])
    return {"colbrook_contrast": str(contrast),
            "triangle": "20*sqrt(99)-198", "equalities": equalities}


if __name__ == "__main__":
    print(json.dumps(check(), indent=2, sort_keys=True))
