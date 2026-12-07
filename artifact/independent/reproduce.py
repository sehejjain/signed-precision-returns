"""Independent exact controls based on fraction-free determinants."""
import hashlib
import json
import resource
from fractions import Fraction
from functools import cache
from itertools import combinations, combinations_with_replacement, product


def det(a):
    """Bareiss elimination with row pivoting, using integer entries only."""
    if not a:
        return 1
    b = [list(r) for r in a]
    old, sign = 1, 1
    for i in range(len(b) - 1):
        if b[i][i] == 0:
            j = next((j for j in range(i + 1, len(b)) if b[j][i]), None)
            if j is None:
                return 0
            b[i], b[j] = b[j], b[i]
            sign = -sign
        pivot = b[i][i]
        for j in range(i + 1, len(b)):
            scale = b[j][i]
            for k in range(i + 1, len(b)):
                b[j][k] = (b[j][k] * pivot - scale * b[i][k]) // old
        old = pivot
    return sign * b[-1][-1]


def minor(q, rows, cols):
    return det([[q[i][j] for j in cols] for i in rows])


def cofactor(q, i, j):
    n = len(q)
    return (-1) ** (i + j) * minor(q, [a for a in range(n) if a != i],
                                    [a for a in range(n) if a != j])


def loaded(q, d):
    return [[x + (d[i] if j == i else 0) for j, x in enumerate(row)]
            for i, row in enumerate(q)]


def make_precision(n, edges):
    q = [[0] * n for _ in range(n)]
    for i, j, weight in edges:
        q[i][j] = q[j][i] = weight
    for i in range(n):
        q[i][i] = 8 + sum(abs(x) for x in q[i])
    return q


def switchable(q):
    s = {}
    for root in range(len(q)):
        if root in s:
            continue
        s[root] = 1
        stack = [root]
        while stack:
            i = stack.pop()
            for j, v in enumerate(q[i]):
                if i == j or not v:
                    continue
                required = -s[i] * (1 if v > 0 else -1)
                if j not in s:
                    s[j] = required
                    stack.append(j)
                elif s[j] != required:
                    return False
    return True


def exhaustive(q):
    edges = [(i, j, q[i][j]) for i, j in combinations(range(len(q)), 2) if q[i][j]]
    return any(all(s[i] * s[j] * x < 0 for i, j, x in edges)
               for s in product((-1, 1), repeat=len(q)))


def vertices(mask):
    while mask:
        b = mask & -mask
        yield b.bit_length() - 1
        mask ^= b


def conditional(q):
    @cache
    def principal(mask):
        ids = list(vertices(mask))
        return minor(q, ids, ids)

    def diagonal(mask, i):
        return Fraction(principal(mask ^ (1 << i)), principal(mask)) if mask & (1 << i) else 0

    def trace(mask):
        return Fraction(sum(principal(mask ^ (1 << i)) for i in vertices(mask)), principal(mask))
    return diagonal, trace


def mixed(f, mask, i, j):
    b, c = 1 << i, 1 << j
    return f(mask) + f(mask ^ b ^ c) - f(mask ^ b) - f(mask ^ c)


def good(q):
    n = len(q)
    mixed_count, trace_count = 0, 0
    for baseline in ([0] * n, [2] * n, [i % 4 + 1 for i in range(n)]):
        mat = loaded(q, baseline)
        c = [[cofactor(mat, i, j) for j in range(n)] for i in range(n)]
        for t, i, j in product(range(n), repeat=3):
            assert c[t][i] * c[i][j] * c[j][t] >= 0
            mixed_count += 1
    _, trace = conditional(q)
    errors = [trace(mask) for mask in range(1 << n)]
    for mask in range(1 << n):
        for i, j in combinations(vertices(mask), 2):
            assert mixed(errors.__getitem__, mask, i, j) >= 0
            trace_count += 1
    return [mixed_count, trace_count]


def witness(q, cycle):
    n = len(q)
    mask = sum(1 << i for i in cycle)
    diag, trace = conditional(q)
    # Check every pair and target until one is found on the original realization.
    for i, j in combinations(cycle, 2):
        for t in cycle:
            if t in (i, j):
                continue
            target_diff = mixed(lambda m: diag(m, t), mask, i, j)
            if target_diff < 0:
                break
        else:
            continue
        break
    else:
        raise AssertionError(("no target witness", cycle, q))
    # D Q D with D_tt=1, D_kk=s elsewhere. Recompute the scaled trace from minors.
    all_diff = mixed(trace, mask, i, j)
    scale = 1
    while target_diff + (all_diff - target_diff) / scale**2 >= 0:
        scale *= 2
    scales = [1 if k == t else scale for k in range(n)]
    rescaled = [[x * scales[a] * scales[b] for b, x in enumerate(row)] for a, row in enumerate(q)]
    _, new_trace = conditional(rescaled)
    scaled_diff = mixed(new_trace, mask, i, j)
    assert scaled_diff == target_diff + (all_diff - target_diff) / scale**2 < 0

    # A separate finite noisy certificate. Use three anchors spaced around the cycle.
    t0, i0, j0 = [cycle[k] for k in (0, len(cycle) // 3, (2 * len(cycle)) // 3)]
    for power in range(25):
        load = 2**power
        d = [load**2 if k not in cycle else load if k in (t0, i0, j0) else 0
             for k in range(n)]
        a = loaded(q, d)
        volume = det(a)
        trip = Fraction(cofactor(a, t0, i0) * cofactor(a, i0, j0) * cofactor(a, j0, t0), volume**3)
        if trip < 0:
            break
    else:
        raise AssertionError(("no noisy triple", cycle))
    # With a negative covariance triple a unit update makes |C_ti| larger
    # and C_ii smaller. Two independent unit observations give a strict reversal.
    def gain(b):
        return Fraction(cofactor(b, t0, i0)**2, det(b) * (det(b) + cofactor(b, i0, i0)))
    extra = gain(loaded(a, [int(k == j0) for k in range(n)])) - gain(a)
    assert extra > 0
    return {"cycle": cycle, "noisy": [t0, i0, j0, d, str(trip), str(extra)],
            "noiseless": [t, i, j, scale, str(target_diff), str(scaled_diff)]}


def short_negative(q):
    # All short examples have order <=4. Enumerate induced cycles up to reflection.
    for size in range(3, len(q) + 1):
        for group in combinations(range(len(q)), size):
            nbr = {i: [j for j in group if j != i and q[i][j]] for i in group}
            if any(len(x) != 2 for x in nbr.values()):
                continue
            walk = [group[0], nbr[group[0]][0]]
            while True:
                prev, here = walk[-2:]
                nxt = next(k for k in nbr[here] if k != prev)
                if nxt in walk:
                    break
                walk.append(nxt)
            sign = 1
            for i, j in zip(walk, walk[1:] + walk[:1]):
                sign *= -1 if q[i][j] > 0 else 1
            if sign < 0:
                return walk
    raise AssertionError("negative cycle missing")


def evaluate():
    report = {"pattern_counts": {}, "baseline_checks": [0, 0], "extended_checks": [0, 0]}
    certificates = {}
    for n in range(1, 5):
        edges = list(combinations(range(n), 2))
        counts = [0, 0]
        for values in product((-1, 0, 1), repeat=len(edges)):
            q = make_precision(n, [(i, j, v * (1 + (2*i+j) % 3)) for (i, j), v in zip(edges, values)])
            ok = switchable(q)
            assert ok == exhaustive(q)
            counts[int(not ok)] += 1
            if ok:
                checks = good(q)
                report["baseline_checks"] = [a + b for a, b in zip(report["baseline_checks"], checks)]
            else:
                code = str(n) + "/" + "".join("-0+"[v + 1] for v in values)
                certificates[code] = witness(q, short_negative(q))
        report["pattern_counts"][str(n)] = counts
    report["small_certificates"] = len(certificates)
    report["small_certificate_sha256"] = hashlib.sha256(json.dumps(certificates, sort_keys=True).encode()).hexdigest()
    report["first_certificate"] = next(iter(certificates.values()))
    extended = {}
    for n, bad, apex in product(range(5, 13), (False, True), (False, True)):
        edges = [(i, (i + 1) % n, (1 + (i % 3)) * (1 if bad and i == n-1 else -1)) for i in range(n)]
        if apex:
            edges.extend((i, n, -2) for i in (0, n//3, (2*n)//3))
        q = make_precision(n + int(apex), edges)
        assert switchable(q) == exhaustive(q) == (not bad)
        key = f"{n}/{'negative' if bad else 'positive'}/{'apex' if apex else 'bare'}"
        if bad:
            extended[key] = witness(q, list(range(n)))
        else:
            ext = good(q)
            report["extended_checks"] = [a + b for a, b in zip(report["extended_checks"], ext)]
    report["extended_negative_certificates"] = extended
    tree = make_precision(5, [(0, 1, 1), (1, 2, -2), (1, 3, 2), (3, 4, -1)])
    report["tree"] = good(tree)
    report["independent"] = good(make_precision(4, []))
    sharp = [[5, 1, -2], [1, 5, -2], [-2, -2, 6]]
    _, tr = conditional(sharp)
    report["Colbrook"] = str(mixed(tr, 7, 0, 1))
    assert report["Colbrook"] == "-1/1092"
    assert sum(sum(v) for v in report["pattern_counts"].values()) == 760
    return report


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CPU, (120, 120))
    print(json.dumps(evaluate(), indent=2, sort_keys=True))
