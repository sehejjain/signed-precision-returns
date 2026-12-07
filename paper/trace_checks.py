"""Exact diagonal-load witnesses on signed precisions."""

from fractions import Fraction
import json
from pathlib import Path
from runpy import run_path

routines = run_path(str(Path(__file__).resolve().parents[1] / "artifact" / "verify.py"))
add_diagonal = routines["add_diagonal"]
contrast = routines["contrast"]
cycle_patterns = routines["cycle_patterns"]
inverse = routines["inverse"]
precision = routines["precision"]
principal = routines["principal"]
trace = routines["trace"]


def dot(left, right):
    return sum(a * b for a, b in zip(left, right, strict=True))


def grid_above(bound, h):
    return (max(0, bound) // h + 1) * h


def inverse_trace(matrix):
    return trace(inverse(matrix))


def trace_contrast(matrix, j, k, h):
    return contrast([
        inverse_trace(add_diagonal(matrix, {i: h for i in selected}))
        for selected in ((), (j,), (k,), (j, k))
    ])


def certified_exterior_load(q, cycle, h):
    exterior = sorted(set(range(len(q))) - set(cycle))
    if not exterior:
        return 0
    cycle_matrix = principal(q, cycle)
    both = add_diagonal(cycle_matrix, {0: h, 1: h})
    cross_columns = [[q[i][r] for i in cycle] for r in exterior]
    corner_bound = 2 * len(exterior)
    for g in (cycle_matrix, both):
        corner_bound += sum(dot(row, col) ** 2
                            for row in inverse(g) for col in cross_columns)
    return grid_above(corner_bound / -trace_contrast(cycle_matrix, 0, 1, h), h)


def strictly_dominant(matrix):
    return all(row[i] > sum(abs(x) for j, x in enumerate(row) if i != j)
               for i, row in enumerate(matrix))


def check_witness(q, cycle, h):
    j, k = cycle[:2]
    path = cycle[2:]
    exterior = sorted(set(range(len(q))) - set(cycle))
    vj, vk = ([q[i][endpoint] for i in path] for endpoint in (j, k))
    edge = q[j][k]
    T = grid_above(Fraction(sum(map(abs, vj)) * sum(map(abs, vk)), abs(edge)), h)
    H = add_diagonal(principal(q, path), dict.fromkeys(range(len(path)), T))
    Hinv = inverse(H)
    hj, hk = ([dot(row, col) for row in Hinv] for col in (vj, vk))
    p = edge - dot(vj, hk)
    z = dot(hj, hk)
    u, v = 1 + dot(hj, hj), 1 + dot(hk, hk)
    assert p * edge > 0 and z * edge > 0

    Pjj, Pkk = q[j][j] - dot(vj, hj), q[k][k] - dot(vk, hk)
    t = grid_above(max(2 * abs(p) * u / abs(z) - Pjj,
                       2 * abs(p) * v / abs(z) - Pkk), h)
    shifted = add_diagonal(q, {j: t, k: t, **dict.fromkeys(path, T)})
    G = principal(shifted, cycle)
    a, b = Pjj + t, Pkk + t
    assert inverse_trace(G) == trace(Hinv) + (u * b + v * a - 2 * p * z) / (a * b - p * p)
    cycle_delta = trace_contrast(G, 0, 1, h)
    a1, b1 = a + h, b + h
    r0, r1 = p * p / (a * b), p * p / (a1 * b1)
    s0, s1 = (p / z * (u / x + v / y) for x, y in ((a, b), (a1, b1)))
    scale = 2 * p * z * h * h / (a * b * a1 * b1)
    lower = scale * (1 + r1 - s0) / (1 - r1) ** 3
    upper = scale * (1 + r0 - s1) / (1 - r0) ** 3
    assert 0 < lower <= -cycle_delta <= upper

    L = certified_exterior_load(shifted, cycle, h)
    loaded = add_diagonal(shifted, dict.fromkeys(exterior, L))
    assert trace_contrast(loaded, j, k, h) < 0

    noiseless = contrast([
        inverse_trace(principal(shifted, [i for i in cycle if i not in selected]))
        for selected in ((), (j,), (k,), (j, k))
    ])
    numerator = p * p * (u / a + v / b) - 2 * p * z
    assert noiseless == numerator / (a * b - p * p) < 0
    if strictly_dominant(q):
        assert strictly_dominant(shifted)


def check_finite_design_examples(triangle):
    for h in (Fraction(1), Fraction(2, 3)):
        r, s = Fraction(1, 2), 1 / (2 + h)
        losses = []
        for m in range(4):
            x = (3 - m) * r + m * s
            expected = x - r - s + (r + s + 3 * r * s) / (1 + x)
            actual = inverse_trace(add_diagonal(triangle, dict.fromkeys(range(m), h)))
            assert actual == expected
            losses.append(actual)
        assert all(a - 2 * b + c > 0 for a, b, c in zip(losses, losses[1:], losses[2:]))

    rho, a, coupling = Fraction(99, 100), 100, 1000
    c = (1 + a) * rho
    covariance = [[a, c, coupling, 0],
                  [c, a, -coupling, 0],
                  [coupling, -coupling, 1 + 2 * coupling ** 2 / (a - c), 0],
                  [0, 0, 0, 20000]]
    q = inverse(covariance)
    baseline = trace(covariance)
    one = baseline - inverse_trace(add_diagonal(q, {0: 1}))
    assert one == baseline - inverse_trace(add_diagonal(q, {1: 1}))
    decoy = baseline - inverse_trace(add_diagonal(q, {3: 1}))
    pair = baseline - inverse_trace(add_diagonal(q, {0: 1, 1: 1}))
    greedy = baseline - inverse_trace(add_diagonal(q, {0: 1, 3: 1}))
    assert one < decoy <= 2 * one and greedy == decoy + one
    assert 97 < pair / (2 * one) <= 1 / (1 - rho)
    assert Fraction(1515, 100000) < greedy / pair < Fraction(1525, 100000)
    relative_excess = (pair - greedy) / (baseline - pair)
    assert Fraction(9845, 1000000) < relative_excess < Fraction(9855, 1000000)
    assert covariance[2][2] == 200_000_001


def check_triangle_threshold():
    def loss(a, b, c):
        inverse_diagonal = [Fraction(1, 2 + d) for d in (a, b, c)]
        total = sum(inverse_diagonal)
        return total - sum(x * x for x in inverse_diagonal) / (1 + total)

    def delta(a, b, c):
        return loss(a, b, c) - loss(a + 1, b, c) - loss(a, b + 1, c) + loss(a + 1, b + 1, c)

    checked = 0
    for a in range(21):
        for b in range(21 - a):
            for c in range(21 - a - b):
                assert delta(a, b, c) >= 0
                checked += 1
    assert checked == 1771 and delta(9, 12, 0) == Fraction(-343, 5780941056)
    return checked


def check_two_exterior_coordinates():
    a = [[3, 1, 1, Fraction(1, 4), Fraction(-1, 8)],
         [1, 3, 1, Fraction(-1, 4), Fraction(1, 3)],
         [1, 1, 3, Fraction(1, 6), Fraction(1, 4)],
         [Fraction(1, 4), Fraction(-1, 4), Fraction(1, 6), 2, Fraction(-1, 2)],
         [Fraction(-1, 8), Fraction(1, 3), Fraction(1, 4), Fraction(-1, 2), 3]]
    scales = (1, 1, 1, 41, 2)
    q = [[value * scales[i] * scales[j] for j, value in enumerate(row)]
         for i, row in enumerate(a)]
    assert strictly_dominant(a) and not strictly_dominant(q)
    h = Fraction(3, 7)
    shifted = add_diagonal(q, {0: 27, 1: 27, 2: 3 * h})
    certified = certified_exterior_load(shifted, (0, 1, 2), h)
    assert certified == Fraction(356518007250, 7)
    for load in (19069 * h, certified):
        loaded = add_diagonal(shifted, {3: load, 4: load})
        assert trace_contrast(loaded, 0, 1, h) < 0
    return 19069


def check_margin_family():
    hidden_count, delta = 32, Fraction(1)
    edge = hidden_count ** 2
    hidden_diagonal = 2 * (1 + delta)
    endpoint_diagonal = (1 + delta) * (edge + hidden_count)
    q = [[endpoint_diagonal, edge] + [1] * hidden_count,
         [edge, endpoint_diagonal] + [1] * hidden_count]
    q += [[1, 1] + [hidden_diagonal if i == j else 0 for j in range(hidden_count)]
          for i in range(hidden_count)]
    losses = [
        inverse_trace(principal(q, [i for i in range(len(q)) if i not in observed]))
        for observed in ((), (0,), (1,), (0, 1))
    ]
    a = endpoint_diagonal - hidden_count / hidden_diagonal
    p = edge - hidden_count / hidden_diagonal
    z = hidden_count / hidden_diagonal ** 2
    s, kappa = a / p, z / (1 + z)
    ratio_excess = -contrast(losses) / (2 * losses[0] - losses[1] - losses[2])
    assert ratio_excess == (kappa * s - 1) / (s * s - 2 * kappa * s + 1)
    assert 0 < ratio_excess < 1 / delta

    small = principal(q, range(5))
    prior = inverse(small)
    weights = (1, 0, 2, 1, 3)

    def gain(additions):
        posterior = inverse(add_diagonal(small, additions))
        return sum(w * (prior[i][i] - posterior[i][i]) for i, w in enumerate(weights))

    grouped = gain({0: 3, 1: 1})
    grouped_singletons = gain({0: 3}) + gain({1: 1})
    original_singletons = gain({0: 1}) + gain({0: 2}) + gain({1: 1})
    assert grouped > 0
    assert original_singletons >= grouped_singletons >= grouped * delta / (1 + delta)
    return ratio_excess


def main():
    triangle = [[3, 1, 1], [1, 3, 1], [1, 1, 3]]
    check_finite_design_examples(triangle)
    for m, expected in [(2, Fraction(1, 12)), (3, Fraction(1, 30))]:
        assert contrast([inverse_trace(principal(triangle, list(range(m - num))))
                         for num in (0, 1, 1, 2)]) == expected
    noisy = trace_contrast(add_diagonal(triangle, {0: 11, 1: 11}), 0, 1, 1)
    assert noisy == Fraction(-1, 4499950)
    four_cycle = [[3, -1, 0, 1], [-1, 3, -1, 0],
                  [0, -1, 3, -1], [1, 0, -1, 3]]
    cases = [(triangle, range(3)), (four_cycle, range(4))]
    for label, graph in cycle_patterns():
        n, negative, outside = map(int, label.split(":"))
        if negative:
            q = precision(graph)
            if outside:
                # Positive congruence retains the signed support and definiteness.
                q = [[x * (1 + 4 * (i == 0)) * (1 + 4 * (j == 0))
                      for j, x in enumerate(row)] for i, row in enumerate(q)]
                assert not strictly_dominant(q)
            cases.append((q, range(n)))

    assert len(cases) == 18
    for q, cycle in cases:
        for h in (Fraction(1), Fraction(2, 3)):
            check_witness(q, cycle, h)

    print(json.dumps({
        "matrices": len(cases),
        "strictly_diagonally_dominant_matrices": sum(strictly_dominant(q) for q, _ in cases),
        "trace_witnesses": 2 * len(cases),
        "triangle_noisy_contrast": str(noisy),
        "triangle_baselines_excluded": check_triangle_threshold(),
        "two_exterior_successful_multiple": check_two_exterior_coordinates(),
        "margin_family_noiseless_excess": str(check_margin_family()),
    }, sort_keys=True))


if __name__ == "__main__":
    main()
