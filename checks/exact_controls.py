#!/usr/bin/env python3
"""Independent rational checks of the examples and bounds in the paper."""
from fractions import Fraction as F
from itertools import combinations, product
import json
import math
import random

rng = random.Random(20261204)


# ---------- rational linear algebra ----------

def inv(M):
    n = len(M)
    A = [list(map(F, row)) + [F(int(i == j)) for j in range(n)]
         for i, row in enumerate(M)]
    for c in range(n):
        piv = next(r for r in range(c, n) if A[r][c] != 0)
        A[c], A[piv] = A[piv], A[c]
        d = A[c][c]
        A[c] = [x / d for x in A[c]]
        for r in range(n):
            if r != c and A[r][c] != 0:
                f = A[r][c]
                A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return [row[n:] for row in A]


def is_pd(M):
    """Positive definiteness by exact LDL^T pivots."""
    n = len(M)
    A = [list(map(F, r)) for r in M]
    for c in range(n):
        if A[c][c] <= 0:
            return False
        for r in range(c + 1, n):
            f = A[r][c] / A[c][c]
            A[r] = [x - f * y for x, y in zip(A[r], A[c])]
    return True


def tr(M):
    return sum(M[i][i] for i in range(len(M)))


def sub(M, idx):
    return [[M[i][j] for j in idx] for i in idx]


def loaded(Q, d):
    return [[Q[i][j] + (d[i] if i == j else 0) for j in range(len(Q))]
            for i in range(len(Q))]


def post_trace(Q, d):
    return tr(inv(loaded(Q, d)))


def E(Q, A):
    """Noiseless loss: trace of the inverse of the unobserved block."""
    rest = [i for i in range(len(Q)) if i not in A]
    return tr(inv(sub(Q, rest))) if rest else F(0)


def ceil_to_grid(x, h):
    """Smallest nonnegative multiple of h that is >= x."""
    k = max(0, -((-F(x)) // h))
    return k * h


def above_on_grid(x, h):
    """Smallest nonnegative multiple of h that is > x."""
    k = max(0, F(x) // h + 1)
    return k * h


# ---------- signed graphs ----------

def edge_sign(Q, i, j):
    return 1 if Q[i][j] < 0 else -1      # s_ij = sgn(-Q_ij)


def balanced(Q):
    n = len(Q)
    for bits in product((1, -1), repeat=n - 1):
        S = (1,) + bits
        if all(Q[i][j] * S[i] * S[j] <= 0
               for i in range(n) for j in range(i + 1, n)):
            return True
    return False


def shortest_negative_cycle(Q):
    n = len(Q)
    adj = [[j for j in range(n) if j != i and Q[i][j] != 0] for i in range(n)]
    best = None

    def dfs(start, path, sign):
        nonlocal best
        if best is not None and len(path) >= len(best):
            return
        last = path[-1]
        for nxt in adj[last]:
            if nxt == start and len(path) >= 3:
                if sign * edge_sign(Q, last, start) < 0:
                    best = list(path)
            elif nxt > start and nxt not in path:
                dfs(start, path + [nxt], sign * edge_sign(Q, last, nxt))

    for s0 in range(n):
        dfs(s0, [s0], 1)
    return best


# ---------- Theorems 2.1 and 2.2: the two-endpoint construction ----------

def witness(Q, h):
    """Follow the manuscript's recipe literally and verify both reversals."""
    n = len(Q)
    cyc = shortest_negative_cycle(Q)
    assert cyc is not None
    # chordless
    L = len(cyc)
    for a in range(L):
        for b in range(a + 2, L):
            if (a, b) != (0, L - 1):
                assert Q[cyc[a]][cyc[b]] == 0
    j, k = cyc[0], cyc[1]
    U = cyc[2:]
    W = [i for i in range(n) if i not in cyc]
    q = Q[j][k]

    def blocks(T):
        QU = [[Q[a][b] + (T if a == b else 0) for b in U] for a in U]
        QUi = inv(QU)
        QUi2 = [[sum(QUi[a][c] * QUi[c][b] for c in range(len(U)))
                 for b in range(len(U))] for a in range(len(U))]
        Vj = [Q[a][j] for a in U]
        Vk = [Q[a][k] for a in U]

        def form(M, x, y):
            return sum(x[a] * M[a][b] * y[b]
                       for a in range(len(U)) for b in range(len(U)))
        P = {('j', 'j'): Q[j][j] - form(QUi, Vj, Vj),
             ('k', 'k'): Q[k][k] - form(QUi, Vk, Vk),
             ('j', 'k'): q - form(QUi, Vj, Vk)}
        u = 1 + form(QUi2, Vj, Vj)
        v = 1 + form(QUi2, Vk, Vk)
        z = form(QUi2, Vj, Vk)
        return P, u, v, z, tr(QUi), Vj, Vk

    # path load (3.4); rational upper bound on the product of 2-norms
    _, _, _, _, _, Vj, Vk = blocks(F(0))
    nj2 = sum(x * x for x in Vj)
    nk2 = sum(x * x for x in Vk)
    bound = (nj2 + nk2) / (2 * abs(q))          # AM-GM >= ||Vj|| ||Vk|| / |q|
    T = ceil_to_grid(bound, h)
    P, u, v, z, trU, _, _ = blocks(T)
    p = P[('j', 'k')]
    assert (z > 0) == (q > 0) and z != 0          # sgn z = sgn q
    assert p * z > 0
    t = max(above_on_grid(2 * abs(p) * u / abs(z) - P[('j', 'j')], h),
            above_on_grid(2 * abs(p) * v / abs(z) - P[('k', 'k')], h))
    a = P[('j', 'j')] + t
    b = P[('k', 'k')] + t

    def formula(x, y):
        aa, bb = a + x, b + y
        return trU + (u * bb + v * aa - 2 * p * z) / (aa * bb - p * p)

    base = [F(0)] * n
    for i in U:
        base[i] = T
    base[j] = base[k] = t

    def cyc_trace(x, y):
        d = list(base)
        d[j] += x
        d[k] += y
        return tr(inv(sub(loaded(Q, d), cyc)))

    for x, y in ((0, 0), (h, 0), (0, h), (h, h)):
        assert cyc_trace(F(x), F(y)) == formula(F(x), F(y))   # (3.3)
    d_cyc = formula(0, 0) - formula(h, 0) - formula(0, h) + formula(h, h)
    assert d_cyc < 0

    # exterior load (3.6)
    Lload = F(0)
    if W:
        def gn(x, y):
            d = list(base)
            d[j] += x
            d[k] += y
            Gi = inv(sub(loaded(Q, d), cyc))
            return sum(sum(Gi[r][c] * Q[cyc[c]][w] for c in range(L)) ** 2
                       for r in range(L) for w in W)
        Lload = above_on_grid((2 * len(W) + gn(0, 0) + gn(h, h)) / (-d_cyc), h)
        for w in W:
            base[w] = Lload

    def full(x, y):
        d = list(base)
        d[j] += x
        d[k] += y
        return post_trace(Q, d)

    d_full = full(0, 0) - full(h, 0) - full(0, h) + full(h, h)
    assert d_full < 0
    assert all(val / h == (val / h).numerator for val in base)

    # single-target reversal on the same actions
    def diag(x, y):
        d = list(base)
        d[j] += x
        d[k] += y
        C = inv(loaded(Q, d))
        return [C[i][i] for i in range(n)]
    c00, ch0, c0h, chh = diag(0, 0), diag(h, 0), diag(0, h), diag(h, h)
    assert min(c00[i] - ch0[i] - c0h[i] + chh[i] for i in range(n)) < 0

    # noiseless: Q + D with D = diag(T on U, t on j,k, 0 on W), base set W
    D = [F(0)] * n
    for i in U:
        D[i] = T
    D[j] = D[k] = t
    Qt = loaded(Q, D)
    assert is_pd(Qt)
    Ws = set(W)
    d_exact = (E(Qt, Ws) - E(Qt, Ws | {j}) - E(Qt, Ws | {k})
               + E(Qt, Ws | {j, k}))
    assert d_exact == (p * p * (u / a + v / b) - 2 * p * z) / (a * b - p * p)
    assert d_exact < 0
    return len(cyc), bool(W)


def random_sym(n, density, dominant=True):
    Q = [[F(0)] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if rng.random() < density:
                val = F(rng.randint(1, 9), rng.randint(1, 5))
                Q[i][j] = Q[j][i] = val * rng.choice((1, -1))
    for i in range(n):
        Q[i][i] = sum(abs(x) for x in Q[i]) + F(rng.randint(1, 8), 4)
    if not dominant:
        s = [F(rng.randint(1, 6)) for _ in range(n)]
        Q = [[s[i] * Q[i][j] * s[j] for j in range(n)] for i in range(n)]
    return Q


def check_construction():
    lengths = {}
    tested = exterior = balanced_cases = 0
    while tested < 150:
        n = rng.randint(3, 7)
        Q = random_sym(n, rng.choice((0.35, 0.6, 0.9)),
                       dominant=rng.random() < 0.5)
        assert is_pd(Q)
        h = F(rng.randint(1, 7), rng.randint(1, 7))
        if balanced(Q):
            assert shortest_negative_cycle(Q) is None
            # Theorem 2.1 (1)=>(4): every triple product is nonnegative
            for _ in range(3):
                d = [F(rng.randint(0, 5), rng.randint(1, 3)) for _ in range(n)]
                C = inv(loaded(Q, d))
                assert all(C[i][a] * C[i][b] * C[a][b] >= 0 for i in range(n)
                           for a in range(n) for b in range(n))
            # noiseless supermodularity
            for r in range(n - 1):
                for A in combinations(range(n), r):
                    rest = [i for i in range(n) if i not in A]
                    for a, b in combinations(rest, 2):
                        S = set(A)
                        assert (E(Q, S) - E(Q, S | {a}) - E(Q, S | {b})
                                + E(Q, S | {a, b})) >= 0
            balanced_cases += 1
            continue
        length, ext = witness(Q, h)
        lengths[length] = lengths.get(length, 0) + 1
        exterior += ext
        tested += 1
    # long chordless negative cycles, with and without a pendant exterior
    for length in range(5, 10):
        for ext in (False, True):
            n = length + ext
            Q = [[F(0)] * n for _ in range(n)]
            signs = [rng.choice((1, -1)) for _ in range(length)]
            if (-1) ** length * signs[0] * math.prod(signs[1:]) > 0:
                signs[0] = -signs[0]            # make prod sgn(-Q_ij) negative
            for i in range(length):
                j = (i + 1) % length
                Q[i][j] = Q[j][i] = signs[i] * F(rng.randint(1, 9), rng.randint(1, 4))
            if ext:
                Q[2][n - 1] = Q[n - 1][2] = F(-3, 2)
            for i in range(n):
                Q[i][i] = sum(abs(x) for x in Q[i]) + F(1, 3)
            assert not balanced(Q)
            got, had_ext = witness(Q, F(rng.randint(1, 5), rng.randint(1, 5)))
            assert got == length and had_ext == ext
            lengths[length] = lengths.get(length, 0) + 1
            exterior += ext
            tested += 1
    return {"nonbalanced_witnesses": tested, "with_exterior": exterior,
            "cycle_lengths": dict(sorted(lengths.items())),
            "balanced_controls": balanced_cases}


# ---------- Theorem 2.3: relative margin ----------

def gain(C, w, acts):
    """Weighted variance reduction from actions [(coord, variance)], distinct
    coordinates, at posterior covariance C.  Variance 0 means exact."""
    if not acts:
        return F(0)
    idx = [c for c, _ in acts]
    V = [[C[a][b] + (nu if a == b else 0) for b in idx]
         for a, nu in acts]
    Vi = inv(V)
    n = len(C)
    return sum(w[i] * C[i][idx[a]] * Vi[a][b] * C[i][idx[b]]
               for i in range(n) for a in range(len(idx))
               for b in range(len(idx)))


def group(acts):
    """Merge repeated coordinates by adding precisions."""
    prec = {}
    for c, nu in acts:
        if prec.get(c) is None and c in prec:
            continue
        prec[c] = None if nu == 0 else prec.get(c, F(0)) + 1 / nu
    return [(c, F(0) if pr is None else 1 / pr) for c, pr in prec.items()]


def check_margin():
    worst = None
    cases = 0
    for _ in range(400):
        n = rng.randint(2, 6)
        delta = F(rng.randint(1, 30), 10)
        Q = [[F(0)] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if rng.random() < 0.8:
                    val = F(rng.randint(1, 9), rng.randint(1, 4))
                    Q[i][j] = Q[j][i] = val * rng.choice((1, -1))
        for i in range(n):
            # some rows tight, some slack
            slack = rng.choice((F(0), F(0), F(1, 3)))
            Q[i][i] = (1 + delta) * sum(abs(x) for x in Q[i]) + slack
            if Q[i][i] == 0:
                Q[i][i] = F(1)
        w = [F(rng.choice((0, 0, 1, 1, 2, 5))) for _ in range(n)]
        if rng.random() < 0.5:
            w = [F(1)] * n
        unweighted = all(x == 1 for x in w)
        # baseline: exact on a random subset, noisy loads elsewhere
        exact = {i for i in range(n) if rng.random() < 0.15}
        rest = [i for i in range(n) if i not in exact]
        if not rest:
            continue
        d = [F(rng.choice((0, 0, 1, 3)), rng.randint(1, 3)) for _ in rest]
        C = inv(loaded(sub(Q, rest), d))
        wr = [w[i] for i in rest]
        m = len(rest)
        # bundle with repeats and exact actions
        acts = [(rng.randrange(m), rng.choice((F(0), F(1, 4), F(1), F(7, 2))))
                for _ in range(rng.randint(1, 5))]
        joint = gain(C, wr, group(acts))
        if joint <= 0:
            continue
        singles = sum(gain(C, wr, [a]) for a in acts)
        ratio = singles / joint
        gam = delta / (1 + delta)
        assert ratio >= gam
        if unweighted:
            assert ratio > gam
        if len(acts) == 2 and singles > 0:
            excess = max(joint - singles, 0) / singles
            assert excess <= 1 / delta
        rel = ratio / gam
        worst = rel if worst is None else min(worst, rel)
        cases += 1
    return {"instances": cases, "least_ratio_over_bound": float(worst)}


def check_sharp_family():
    """Direct inversion of the sharpness family against the closed form."""
    out = {}
    for delta in (F(1, 4), F(1), F(3)):
        row = []
        for m in (1, 2, 5, 12):
            n = m + 2
            c = 2 * (1 + delta)
            qm = F(m * m)
            Q = [[F(0)] * n for _ in range(n)]
            Q[0][1] = Q[1][0] = qm
            Q[0][0] = Q[1][1] = (1 + delta) * (qm + m)
            for i in range(2, n):
                Q[i][i] = c
                Q[0][i] = Q[i][0] = Q[1][i] = Q[i][1] = F(1)
            for i in range(n):
                assert Q[i][i] == (1 + delta) * sum(
                    abs(Q[i][j]) for j in range(n) if j != i)
            assert is_pd(Q)
            e0, e1, e12 = E(Q, set()), E(Q, {0}), E(Q, {0, 1})
            assert e1 == E(Q, {1})
            g1, g12 = e0 - e1, e0 - e12
            p = qm - F(m) / c
            a = (1 + delta) * (qm + m) - F(m) / c
            z = F(m) / (c * c)
            s, kap = a / p, z / (1 + z)
            closed = (kap * s - 1) / (s * s - 2 * kap * s + 1)
            assert (g12 - 2 * g1) / (2 * g1) == closed
            assert closed < 1 / delta
            row.append(float(closed * delta))
        out[str(delta)] = row
    # closed form at large m approaches 1/delta
    delta = F(1)
    m = 10 ** 6
    c = 2 * (1 + delta)
    p = F(m * m) - F(m) / c
    a = (1 + delta) * (m * m + m) - F(m) / c
    z = F(m) / (c * c)
    s, kap = a / p, z / (1 + z)
    closed = (kap * s - 1) / (s * s - 2 * kap * s + 1)
    assert F(999, 1000) < closed * delta < 1
    # The approach is slow and not monotone for small m (manuscript remark).
    def excess_times_delta(mm):
        pp = F(mm * mm) - F(mm) / c
        aa = (1 + delta) * (mm * mm + mm) - F(mm) / c
        zz = F(mm) / (c * c)
        ss, kk = aa / pp, zz / (1 + zz)
        return (kk * ss - 1) / (ss * ss - 2 * kk * ss + 1) * delta
    vals = [excess_times_delta(mm) for mm in range(1, 901)]
    assert all(x < 0 for x in vals[:13]) and vals[13] > 0
    assert max(vals[:113]) < F(1, 2) <= vals[113]
    assert max(vals[:899]) < F(9, 10) <= vals[899]
    return {"excess_times_delta_for_m_1_2_5_12": out,
            "excess_times_delta_at_m_1e6_delta_1": float(closed * delta)}


# ---------- Section 4 and supplement numbers ----------

def check_triangle():
    Q = [[F(3), F(1), F(1)], [F(1), F(3), F(1)], [F(1), F(1), F(3)]]
    assert not balanced(Q)

    def contrast(d):
        e = lambda x, y: post_trace(Q, [d[0] + x, d[1] + y, d[2]])
        return e(0, 0) - e(1, 0) - e(0, 1) + e(1, 1)

    d11 = [F(11), F(11), F(0)]
    assert post_trace(Q, d11) == F(277, 559)
    assert post_trace(Q, [F(12), F(11), F(0)]) == F(49, 100)
    assert post_trace(Q, [F(12), F(12), F(0)]) == F(78, 161)
    assert contrast(d11) == F(-1, 4499950)
    count = 0
    for a in range(21):
        for b in range(21 - a):
            for c in range(21 - a - b):
                assert contrast([F(a), F(b), F(c)]) >= 0
                count += 1
    assert count == 1771
    assert contrast([F(9), F(12), F(0)]) == F(-343, 5780941056)
    negatives_at_21 = sum(
        contrast([F(a), F(b), F(21 - a - b)]) < 0
        for a in range(22) for b in range(22 - a))
    # noiseless contrasts of the unloaded matrix are positive
    assert E(Q, set()) - 2 * E(Q, {0}) + E(Q, {0, 1}) == F(1, 30)
    assert E(Q, {2}) - 2 * E(Q, {0, 2}) + E(Q, {0, 1, 2}) == F(1, 12)
    # one observation per coordinate: closed form and supermodularity
    for n, lam, mu, h in ((3, F(2), F(1), F(1)), (5, F(1, 3), F(7, 2), F(2, 5)),
                          (6, F(4), F(1, 9), F(10))):
        Qn = [[mu + (lam if i == j else 0) for j in range(n)] for i in range(n)]
        q0, qh = 1 / lam, 1 / (lam + h)
        vals = []
        for m in range(n + 1):
            x = (n - m) * q0 + m * qh
            closed = x - q0 - qh + (q0 + qh + mu * n * q0 * qh) / (1 + mu * x)
            assert post_trace(Qn, [h] * m + [F(0)] * (n - m)) == closed
            vals.append(closed)
        assert all(vals[i] - 2 * vals[i + 1] + vals[i + 2] > 0
                   for i in range(n - 1))
    # supremum of the pair excess, checked on a rational grid of baselines
    # with exact added actions (the limit that maximizes the excess)
    cap = (10 / 99 ** 0.5 - 1) / 2
    best = 0.0
    for d1 in range(0, 40):
        for d2 in range(d1, 40):
            for d3 in (F(0), F(1, 10), F(1), F(5)):
                d = [F(d1, 2), F(d2, 2), d3]
                Qd = loaded(Q, d)
                e0, e1, e2, e12 = (E(Qd, set()), E(Qd, {0}), E(Qd, {1}),
                                   E(Qd, {0, 1}))
                g1, g2, g12 = e0 - e1, e0 - e2, e0 - e12
                r = float((g12 - g1 - g2) / (g1 + g2))
                assert r < cap
                best = max(best, r)
    assert best > 0.999 * cap
    return {"baselines_checked": count, "reversals_with_21": negatives_at_21,
            "pair_excess_cap": cap, "grid_max": best}


def check_colbrook_and_four_cycle():
    Q = [[F(5), F(1), F(-2)], [F(1), F(5), F(-2)], [F(-2), F(-2), F(6)]]
    vals = [E(Q, set()), E(Q, {0}), E(Q, {1}), E(Q, {0, 1})]
    assert vals == [F(19, 28), F(11, 26), F(11, 26), F(1, 6)]
    assert vals[0] - vals[1] - vals[2] + vals[3] == F(-1, 1092)

    # edge subdivision keeps the old losses up to an O(1/tau) term
    def subdivide(Qm, r, s, tau2):
        n = len(Qm)
        vr = F(1)
        vs = -Qm[r][s] / vr
        v = [F(0)] * n
        v[r], v[s] = vr, vs
        out = [[Qm[i][j] + v[i] * v[j] for j in range(n)] + [tau2 * v[i]]
               for i in range(n)]
        out.append([tau2 * v[i] for i in range(n)] + [tau2 * tau2])
        return out, v

    tau_root = F(40)
    Q4, v = subdivide(Q, 0, 1, tau_root)
    assert is_pd(Q4) and Q4[0][1] == 0 and not balanced(Q4)
    for A in (set(), {0}, {1}, {0, 1}):
        keep = [i for i in range(3) if i not in A]
        extra = F(1)
        if keep:
            Qi = inv(sub(Q, keep))
            extra += sum(v[keep[a]] * Qi[a][b] * v[keep[b]]
                         for a in range(len(keep)) for b in range(len(keep)))
        assert E(Q4, A) == E(Q, A) + extra / tau_root ** 2
    d4 = E(Q4, set()) - E(Q4, {0}) - E(Q4, {1}) + E(Q4, {0, 1})
    assert d4 < 0
    Q5, _ = subdivide(Q4, 1, 2, F(400))
    assert is_pd(Q5) and not balanced(Q5)
    d5 = E(Q5, set()) - E(Q5, {0}) - E(Q5, {1}) + E(Q5, {0, 1})
    assert d5 < 0

    # signed four-cycle of Section 5
    B = [[0, 1, 0, -1], [1, 0, 1, 0], [0, 1, 0, 1], [-1, 0, 1, 0]]
    Qc = [[F(3 * (i == j) - B[i][j]) for j in range(4)] for i in range(4)]
    assert is_pd(Qc) and not balanced(Qc)
    for alpha in (F(0), F(1, 3), F(2), F(50)):
        G = inv(loaded(Qc, [alpha] * 4))
        den = (3 + alpha) ** 2 - 2
        assert all(G[i][j] == ((3 + alpha) * (i == j) + B[i][j]) / den
                   for i in range(4) for j in range(4))
        G2 = [[sum(G[i][k] * G[k][j] for k in range(4)) for j in range(4)]
              for i in range(4)]
        assert all(G[i][j] * G2[i][j] >= 0 for i in range(4) for j in range(4))
        assert all(G[i][j] * G[i][k] * G[j][k] >= 0 for i in range(4)
                   for j in range(4) for k in range(4))
    for T in (F(1, 5), F(1), F(9)):
        G = inv(loaded(Qc, [T, T, T, F(0)]))
        assert G[0][1] * G[1][2] * G[0][2] < 0
    C = inv(Qc)
    assert C[0][2] == 0
    C1 = inv(loaded(Qc, [0, 1, 0, 0]))
    assert (C1[0][2], C1[2][2]) == (F(-1, 70), F(29, 70))
    C2 = inv(loaded(Qc, [0, 1, 1, 0]))
    assert C1[0][0] - C2[0][0] == F(1, 6930)
    return {"colbrook_contrast": "-1/1092",
            "subdivided_contrasts": [float(d4), float(d5)]}


def check_greedy_and_pair_bound():
    rho, sigma, ell, nu = F(99, 100), F(100), F(1000), F(20000)
    chi = (1 + sigma) * rho
    third = 1 + 2 * ell ** 2 / (sigma - chi)
    assert third == 200000001
    C = [[sigma, chi, ell, 0], [chi, sigma, -ell, 0],
         [ell, -ell, third, 0], [0, 0, 0, nu]]
    C = [[F(x) for x in r] for r in C]
    assert is_pd(C)
    w = [F(1)] * 4
    g1 = gain(C, w, [(0, F(1))])
    g2 = gain(C, w, [(1, F(1))])
    g4 = gain(C, w, [(3, F(1))])
    g12 = gain(C, w, [(0, F(1)), (1, F(1))])
    g14 = gain(C, w, [(0, F(1)), (3, F(1))])
    assert g1 == g2 and g1 < g4 <= 2 * g1 and g14 == g1 + g4
    assert g12 > 97 * (g1 + g2) and g12 > g14
    assert (g12 - 2 * g1) / (2 * g1) < rho / (1 - rho)      # pair bound
    prior = tr(C)
    frac = g14 / g12
    remaining = (prior - g14) / (prior - g12) - 1
    assert 0.0151 < frac < 0.0153 and 0.00984 < remaining < 0.00986
    # finite-noise ratio bound (1+eta)^{-1} on random covariances
    for _ in range(100):
        n = rng.randint(2, 5)
        Qr = random_sym(n, 0.8, dominant=False)
        h = F(rng.randint(1, 9), rng.randint(1, 4))
        Cr = inv(Qr)
        acts = [(i, 1 / h) for i in range(n) if rng.random() < 0.7]
        if not acts:
            continue
        eta = h * max(Cr[i][i] for i, _ in acts)
        joint = gain(Cr, [F(1)] * n, acts)
        singles = sum(gain(Cr, [F(1)] * n, [a]) for a in acts)
        assert singles / joint >= 1 / (1 + eta)
    return {"g4_over_g": float(g4 / g1), "pair_over_singles": float(g12 / (2 * g1)),
            "greedy_fraction": float(frac), "excess_remaining": float(remaining)}


def check_exterior_example():
    """Supplement SM1: the five-coordinate exterior-load example."""
    S = [1, 1, 1, 41, 2]
    A = [[3, 1, 1, F(1, 4), F(-1, 8)], [1, 3, 1, F(-1, 4), F(1, 3)],
         [1, 1, 3, F(1, 6), F(1, 4)], [F(1, 4), F(-1, 4), F(1, 6), 2, F(-1, 2)],
         [F(-1, 8), F(1, 3), F(1, 4), F(-1, 2), 3]]
    assert all(A[i][i] > sum(abs(A[i][j]) for j in range(5) if j != i)
               for i in range(5))
    Q = [[F(S[i] * A[i][j] * S[j]) for j in range(5)] for i in range(5)]
    assert is_pd(Q)
    assert any(Q[i][i] < sum(abs(Q[i][j]) for j in range(5) if j != i)
               for i in range(5))
    h, T, t = F(3, 7), F(9, 7), F(27)
    cyc = [0, 1, 2]

    def con(L, idx=None):
        vals = []
        for x, y in ((0, 0), (h, 0), (0, h), (h, h)):
            M = loaded(Q, [t + x, t + y, T, L, L])
            vals.append(tr(inv(sub(M, idx) if idx else M)))
        return vals[0] - vals[1] - vals[2] + vals[3]

    d_cyc = con(F(0), cyc)

    def gn(x, y):
        Gi = inv(sub(loaded(Q, [t + x, t + y, T, 0, 0]), cyc))
        return sum(sum(Gi[r][c] * Q[c][w] for c in range(3)) ** 2
                   for r in range(3) for w in (3, 4))
    L = above_on_grid((4 + gn(0, 0) + gn(h, h)) / (-d_cyc), h)
    assert L == F(356518007250, 7) and con(L) < 0
    assert con(19069 * h) < 0 and con(19068 * h) >= 0
    # least successful grid load: sampled below the threshold here; the
    # Full enumeration of the smaller loads is in exterior_grid.py.
    assert all(con(k * h) >= 0 for k in range(0, 19069, 97))
    return {"sufficient_over_successful": float(L / (19069 * h)),
            "contrast_at_19069h": float(con(19069 * h))}


def check_certificate_interval():
    p, z, u = F(2, 3), F(1, 9), F(10, 9)
    a0 = F(8, 3) + 11
    a1 = a0 + 1
    th0, th1 = p * p / a0 ** 2, p * p / a1 ** 2
    k0, k1 = (p / z) * 2 * u / a0, (p / z) * 2 * u / a1
    omega = 1 / (a0 * a1) ** 2
    lo = 2 * p * z * omega * (1 + th1 - k0) / (1 - th1) ** 3
    hi = 2 * p * z * omega * (1 + th0 - k1) / (1 - th0) ** 3
    exact = F(1, 4499950)
    assert F(98, 10 ** 9) <= lo <= exact <= hi <= F(35, 10 ** 8)
    lead = 2 * p * z / F(11) ** 4
    assert 45 < lead / exact < 46
    return {"interval": [float(lo), float(hi)], "leading_over_exact": float(lead / exact)}


def main():
    result = {
        "construction": check_construction(),
        "margin": check_margin(),
        "sharp_family": check_sharp_family(),
        "triangle": check_triangle(),
        "colbrook_four_cycle": check_colbrook_and_four_cycle(),
        "greedy_pair_bound": check_greedy_and_pair_bound(),
        "certificate": check_certificate_interval(),
        "exterior_example": check_exterior_example(),
    }
    print(json.dumps(result, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
