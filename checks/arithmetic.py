"""Exact, dependency-free arithmetic for the revision checks. Indices start at 0."""

from fractions import Fraction as F
from itertools import combinations


def inverse(a):
    """Gauss--Jordan inverse. Positive pivots also check positive definiteness."""
    n = len(a)
    assert all(a[i][j] == a[j][i] for i, j in combinations(range(n), 2))
    rows = [list(map(F, row)) + [F(i == j) for j in range(n)]
            for i, row in enumerate(a)]
    for j in range(n):
        pivot = rows[j][j]
        assert pivot > 0, (j, pivot)
        rows[j] = [x / pivot for x in rows[j]]
        for i in range(n):
            coeff = rows[i][j]
            if i != j and coeff:
                rows[i] = [x - coeff * y for x, y in zip(rows[i], rows[j])]
    return [row[n:] for row in rows]


def covariance(q, actions=()):
    """Each action is (index, finite increment) or (index, None) for deletion."""
    diag = [F(0)] * len(q)
    keep = set(range(len(q)))
    for j, h in actions:
        if h is None:
            keep.discard(j)
        else:
            assert h >= 0
            diag[j] += h
    keep = sorted(keep)
    c = inverse([[q[i][j] + (diag[i] if i == j else 0) for j in keep] for i in keep])
    result = [[F(0) for _ in q] for _ in q]
    for i, a in enumerate(keep):
        for j, b in enumerate(keep):
            result[a][b] = c[i][j]
    return result


def loss(c, weights=None):
    return sum(c[i][i] * (1 if weights is None else weights[i]) for i in range(len(c)))


def ratio(q, base, bundle, weights=None):
    """Direct inverse traces only, without using any gain or Schur formula."""
    before = loss(covariance(q, base), weights)
    joint = before - loss(covariance(q, base + bundle), weights)
    singles = sum(before - loss(covariance(q, base + [a]), weights) for a in bundle)
    assert singles >= 0 and joint >= 0
    if joint == 0:
        assert singles == 0
        return None
    return singles / joint


def row_fraction(q):
    return max(F(sum(abs(x) for j, x in enumerate(row) if j != i), row[i])
               for i, row in enumerate(q))
