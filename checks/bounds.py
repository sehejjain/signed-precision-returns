"""Direct rational stress tests of the finite-dimensional bound. No floating point."""

from fractions import Fraction as F
from itertools import combinations, product
import json
from pathlib import Path
from random import Random
from runpy import run_path

core = run_path(str(Path(__file__).with_name("arithmetic.py")))
covariance, loss, ratio, row_fraction = (core[key] for key in
                                         ("covariance", "loss", "ratio", "row_fraction"))


def compare(value, n, alpha):
    """Sign of value - gamma_n(alpha). Square only two nonnegative sides."""
    assert n >= 2 and 0 <= alpha <= 1 and value >= 0
    m = F(n - 2, 4) * alpha**2
    if m * (1 - alpha)**2 >= 2 * alpha:
        gap = value * (1 + m * (1 - alpha)) - (1 + alpha**2 + m * (1 - alpha)**2)
    elif value >= 2:
        return 1
    else:
        gap = value**2 * (1 + m)**2 - (2 - value)**2 * (1 + 2 * m)
    return (gap > 0) - (gap < 0)


def extremizer(m, alpha, r):
    """Realize endpoint correlation -r by a strictly finite matrix."""
    assert m > 0 and 0 < r < alpha <= 1
    c = 2 / alpha
    q = m * ((1 - r) / c + r / alpha) / (1 - r / alpha)
    a = (q + m) / alpha
    matrix = [[a, q] + [1] * m, [q, a] + [1] * m]
    matrix += [[1, 1] + [c if i == j else 0 for j in range(m)] for i in range(m)]
    assert row_fraction(matrix) == alpha
    return matrix


def check_sharpness():
    pair = [(0, None), (1, None)]
    exact_examples = []
    for m, alpha, r in [(6, F(1), F(1, 3)), (10, F(1, 2), F(1, 5)),
                        (16, F(3, 4), F(1, 4)), (1, F(2, 3), F(1, 20)),
                        (3, F(1), F(1, 10)), (5, F(2, 5), F(1, 5))]:
        q = extremizer(m, alpha, r)
        c = covariance(q)
        assert c[0][1] == -r * c[0][0] and c[0][0] == c[1][1]
        actual = ratio(q, [], pair)
        b = F(m, 4) * alpha**2
        assert actual == (1 + r**2 + b * (1 - r)**2) / (1 + b * (1 - r))
        assert ratio(q, [], pair, [0, 0, 1] + [0] * (m - 1)) == 1 - r
        assert compare(actual, m + 2, alpha) >= 0
        if compare(actual, m + 2, alpha) == 0:
            assert actual == 1 - r**2
            exact_examples.append([m + 2, str(alpha), str(actual)])
        previous = F(10)
        for scale in (1, 100, 10_000, 1_000_000):
            # The same positive action size at both endpoints.
            trial = ratio([[F(x, scale) for x in row] for row in q],
                          [], [(0, F(2, 3)), (1, F(2, 3))])
            assert compare(trial, m + 2, alpha) >= 0
            if actual < 1:
                assert actual < trial < previous
                previous = trial
    assert exact_examples == [[8, "1", "8/9"], [12, "1/2", "24/25"]]

    # Exactly at the transition: alpha = t_0 = 1/3, b = 3/2.
    m0, a0 = 54, F(1, 3)
    assert F(m0, 4) * a0**2 * (1 - a0)**2 == 2 * a0
    assert compare(F(8, 9), m0 + 2, a0) == 0
    transition = ratio(extremizer(m0, a0, a0 - F(1, 100)), [], pair)
    assert F(8, 9) < transition < F(89, 100)

    # Strict dominance approaches the weak equality case for order eight.
    q8 = extremizer(6, F(1), F(1, 3))
    previous = F(10)
    for eps in (F(1), F(1, 10), F(1, 100), F(1, 10000)):
        a = [[x + (i == j)*eps for j, x in enumerate(row)] for i, row in enumerate(q8)]
        v = ratio(a, [], pair)
        assert row_fraction(a) < 1 and F(8, 9) < v < previous
        assert compare(v, 8, row_fraction(a)) >= 0
        previous = v
    near_strict = str(previous)

    # Boundary minimizer r=alpha for n=62, alpha=1/4. Approach it from below.
    m, alpha = 60, F(1, 4)
    b = F(m, 4) * alpha**2
    assert b * (1 - alpha)**2 > 2 * alpha
    limiting = (1 + alpha**2 + b * (1 - alpha)**2) / (1 + b * (1 - alpha))
    assert compare(limiting, m + 2, alpha) == 0
    previous = F(10)
    for denom in (10, 100, 10_000):
        r = alpha - F(1, denom)
        q = extremizer(m, alpha, r)
        actual = ratio(q, [], pair)
        assert limiting < actual < previous
        previous = actual
    return {"equality": exact_examples, "transition": [56, "1/3", "8/9", str(transition)],
            "strict_order_eight": near_strict,
            "boundary": [m + 2, str(alpha), str(limiting), str(previous)]}


def exact_bundles():
    # All ternary signed off-diagonals on four labelled vertices.
    # Use one positive slack per row, including isolates.
    n = 4
    pairs = list(combinations(range(n), 2))
    count = nontrivial = 0
    for pattern in product((-1, 0, 1), repeat=len(pairs)):
        q = [[0] * n for _ in range(n)]
        for (i, j), sign in zip(pairs, pattern):
            q[i][j] = q[j][i] = (1 + (i + 2 * j) % 3) * sign
        for i in range(n):
            q[i][i] = sum(map(abs, q[i])) + 1
        alpha = row_fraction(q)
        # Direct principal inverses for all sets. 0=unused, 1=baseline, 2=bundle.
        trace = {mask: loss(covariance(q, [(i, None) for i in range(n) if mask >> i & 1]))
                 for mask in range(1 << n)}
        for labels in product(range(3), repeat=n):
            if labels.count(2) < 2:
                continue
            a = sum(1 << i for i, x in enumerate(labels) if x == 1)
            bundle = [1 << i for i, x in enumerate(labels) if x == 2]
            joint = trace[a] - trace[a + sum(bundle)]
            single = sum(trace[a] - trace[a + i] for i in bundle)
            actual = single / joint
            assert compare(actual, n, alpha) >= 0
            assert compare(actual, n, F(1)) >= 0
            # Each deletion test needs only the number of vertices left after it.
            assert compare(actual, 2 + labels.count(0), alpha) >= 0
            count += 1
            nontrivial += int(actual < 1)
    return {"matrices": 729, "contrasts": count, "below_one": nontrivial}


def edge_cases():
    pair = [(0, None), (1, None)]
    for sign in (0, -1, 1):
        q = [[2, sign], [sign, 1]]
        assert ratio(q, [], pair) >= 1
        assert ratio(q, [], pair, [0, 0]) is None
        assert ratio(q, pair, pair) is None
        assert ratio(q, pair[:1], pair) == 1
        assert ratio(q, [], pair + [(0, F(3, 5))]) > 1
        assert compare(F(1), 2, row_fraction(q)) == 0
    return True


def stress():
    rng = Random(748921)
    checks = 0
    for n in range(3, 10):
        for trial in range(28):
            q = [[0] * n for _ in range(n)]
            for i, j in combinations(range(n), 2):
                q[i][j] = q[j][i] = rng.randrange(-6, 7)
            for i in range(n):
                q[i][i] = sum(map(abs, q[i])) + F(rng.randrange(1, 6), 1 + trial)
            alpha = row_fraction(q)
            weights = [rng.randrange(0, 6) for _ in range(n)]
            action = lambda i: (i, rng.choice([None, F(1, 3), F(1), F(8), F(1000)]))
            base = [action(rng.randrange(n)) for _ in range(rng.randrange(4))]
            group = rng.sample(range(n), rng.randrange(2, n + 1))
            for bundle in ([(i, None) for i in group],
                           [action(i) for i in group] + [action(group[0])]):
                actual = ratio(q, base, bundle)
                if actual is not None:
                    assert compare(actual, n, alpha) >= 0
                    checks += 1
                w_ratio = ratio(q, base, bundle, weights)
                assert w_ratio is None or w_ratio >= 1 - alpha
    return checks


if __name__ == "__main__":
    print(json.dumps({"edge_cases": edge_cases(), "sharpness": check_sharpness(),
                      "exhaustive": exact_bundles(),
                      "mixed_and_exact": stress()}, sort_keys=True, indent=2))
