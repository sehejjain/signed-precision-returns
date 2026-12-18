"""Rational checks for the prescribed-weight converse and its endpoint increments."""

from fractions import Fraction as F
from itertools import chain, combinations, permutations, product
from math import prod
from pathlib import Path
from runpy import run_path
import json

core = run_path(str(Path(__file__).with_name("arithmetic.py")))
covariance, loss = core["covariance"], core["loss"]


def mixed(c, w, j, k):
    return 2 * c[j][k] * sum(row[j] * row[k] * weight for row, weight in zip(c, w))


def check_rectangle(q, w, base, j, k, increments):
    cache = {}

    def f(x, y):
        if (x, y) not in cache:
            c = covariance(q, base + [(j, x), (k, y)])
            if x is not None and y is not None:
                assert mixed(c, w, j, k) < 0
            cache[x, y] = loss(c, w)
        return cache[x, y]

    for x, y in increments:
        assert f(0, 0) - f(x, 0) - f(0, y) + f(x, y) < 0


def negative_cycle(q):
    for length in range(3, len(q) + 1):
        for cycle in permutations(range(len(q)), length):
            if cycle[0] != min(cycle) or cycle[1] > cycle[-1]:
                continue
            if prod(-q[i][j] for i, j in zip(cycle, cycle[1:] + cycle[:1])) < 0:
                return cycle
    return ()


def path_to_target(q, cycle, w):
    """Shortest path from the selected cycle to a positively weighted vertex."""
    paths = [[i] for i in cycle]
    seen = set(cycle)
    while paths:
        path = paths.pop(0)
        i = path[-1]
        if w[i]:
            return path
        for j, v in enumerate(q[i]):
            if v and j not in seen:
                paths.append(path + [j])
                seen.add(j)
    return []


def witness(q, cycle, w, h):
    path = path_to_target(q, cycle, w)
    target = path[-1]
    active = sorted(set(cycle) | set(path))
    outside = sorted(set(range(len(q))) - set(active))
    deletion = [(i, None) for i in outside]
    edges = list(zip(cycle, cycle[1:] + cycle[:1]))
    if target in cycle:
        j, k = next((j, k) for j, k in edges if target != j and target != k)
        inner = sorted(set(cycle) - {j, k})
        path_load = 32 * h
        # Test the derivative directly at successively larger endpoint loads.
        for exp in range(40):
            base = [(i, path_load) for i in inner] + [(j, h * 2**exp), (k, h * 2**exp)]
            if mixed(covariance(q, base + deletion), w, j, k) < 0:
                break
        else:
            raise AssertionError(("endpoint search", q, cycle, w))
    else:
        # Distinct bounded diagonal offsets remove exact cancellations.
        unit = [tuple(int(i == j) for i in active) for j in cycle]
        for shifts in chain([[0] * len(active)], unit,
                            product(range(len(cycle) + 1), repeat=len(active))):
            base = [(i, h * (256 + shift)) for i, shift in zip(active, shifts)]
            c = covariance(q, base + deletion)
            assert all(q[j][k] * c[j][k] < 0 for j, k in edges)
            if all(c[target][i] for i in cycle):
                j, k = next((j, k) for j, k in edges if mixed(c, w, j, k) < 0)
                break
        else:
            raise AssertionError(("off-cycle search", q, cycle, w))
    for exp in range(0, 120, 4):
        loaded = base + [(i, 2**exp * h) for i in outside]
        if mixed(covariance(q, loaded), w, j, k) < 0:
            assert all(v % h == 0 for _, v in loaded)
            return loaded, j, k
    raise AssertionError(("exterior search", q, cycle, w))


def patterns():
    n = 4
    counts = dict(cycle=0, outside=0, inactive=0, unbalanced=0, pairs=0)
    for pattern in product((-1, 0, 1), repeat=6):
        q = [[0] * n for _ in range(n)]
        for (i, j), sign in zip(combinations(range(n), 2), pattern):
            q[i][j] = q[j][i] = sign * (1 + (i + j) % 3)
        for i in range(n):
            q[i][i] = 1 + sum(map(abs, q[i]))
        cycle = negative_cycle(q)
        is_switchable = any(all(q[i][j] * s[i] * s[j] <= 0
                                for i, j in combinations(range(n), 2))
                            for s in product((-1, 1), repeat=n))
        assert is_switchable == (not cycle)
        if not cycle:
            continue
        counts["unbalanced"] += 1
        for w in [(1, 1, 1, 1), (0, 1, 2, 0)] + [
                tuple(int(i == j) for i in range(n)) for j in range(n)]:
            path = path_to_target(q, cycle, w)
            if not path:
                assert all(not w[i] for i in cycle) and len(cycle) == 3
                counts["inactive"] += 1
                continue
            counts["cycle" if len(path) == 1 else "outside"] += 1
            h = F(2, 3)
            base, j, k = witness(q, cycle, w, h)
            increments = [(h, h), (F(1, 17), 13), (None, h), (None, None)]
            check_rectangle(q, w, base, j, k, increments)
            counts["pairs"] += len(increments)
    assert counts["unbalanced"] == 336
    return counts


def cancellation():
    # A scalar shift leaves two off-diagonal zeros on the cycle.
    q = [[3, -1, 0, 1], [-1, 3, -1, 0], [0, -1, 3, -1], [1, 0, -1, 3]]
    c = covariance(q)
    assert c[0][2] == c[1][3] == 0
    c2 = covariance(q, [(1, 1)])
    assert c2[0][2] == -F(1, 70) and c2[2][2] == F(29, 70)
    assert c2[0][0] - covariance(q, [(1, 1), (2, 1)])[0][0] == F(1, 6930)
    # Attach a chain to the first vertex. Its remote endpoint is the only target.
    counts = 0
    for length in range(1, 6):
        i = 0 if length == 1 else len(q) - 1
        for j, row in enumerate(q):
            row.append(int(i == j))
        q[i][i] += 1
        q.append([int(i == j) for j in range(len(q))] + [3])
        w = [0] * (len(q) - 1) + [1]
        assert covariance(q, [(i, 256) for i in range(len(q))])[-1][2] == 0
        for h in (F(1), F(2, 3)):
            base, j, k = witness(q, (0, 1, 2, 3), w, h)
            check_rectangle(q, w, base, j, k,
                            product((h, F(7, 4), None), (h, F(5, 9), None)))
            counts += 1
    return counts


if __name__ == "__main__":
    print(json.dumps({"patterns": patterns(), "cancellation_cases": cancellation()},
                     sort_keys=True, indent=2))
