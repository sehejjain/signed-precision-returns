#!/usr/bin/env python3
"""Exact checks of the sharpness thresholds, exterior grid, and resolvents."""
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
from runpy import run_path

lib = run_path(str(Path(__file__).resolve().parent / "exact_controls.py"))
inv, is_pd, loaded, post_trace = (lib[k] for k in ("inv", "is_pd", "loaded", "post_trace"))


def sharp_family_thresholds():
    """Manuscript, after the proof of Theorem 2.3 (delta = 1)."""
    def excess(m, delta=F(1)):
        c = 2 * (1 + delta)
        p = F(m * m) - F(m) / c
        a = (1 + delta) * (m * m + m) - F(m) / c
        z = F(m) / (c * c)
        r, kap = a / p, z / (1 + z)
        return (kap * r - 1) / (r * r - 2 * kap * r + 1) * delta
    vals = [excess(m) for m in range(1, 901)]
    first = lambda level: next(i + 1 for i, v in enumerate(vals) if v > level)
    out = {"first_positive": first(0), "first_above_half": first(F(1, 2)),
           "first_above_nine_tenths": first(F(9, 10))}
    assert out == {"first_positive": 14, "first_above_half": 114,
                   "first_above_nine_tenths": 900}
    return out


def exterior_grid_cross_check():
    """Cross-check the exterior-grid certificate by direct inversion."""
    S = [1, 1, 1, 41, 2]
    A = [[3, 1, 1, F(1, 4), F(-1, 8)], [1, 3, 1, F(-1, 4), F(1, 3)],
         [1, 1, 3, F(1, 6), F(1, 4)], [F(1, 4), F(-1, 4), F(1, 6), 2, F(-1, 2)],
         [F(-1, 8), F(1, 3), F(1, 4), F(-1, 2), 3]]
    Q = [[F(S[i] * A[i][j] * S[j]) for j in range(5)] for i in range(5)]
    h, T, t = F(3, 7), F(9, 7), F(27)

    def con(k):
        e = lambda x, y: post_trace(Q, [t + x, t + y, T, k * h, k * h])
        return e(0, 0) - e(h, 0) - e(0, h) + e(h, h)
    recorded = json.loads((Path(__file__).resolve().parents[1]
                           / "output" / "replay" / "exterior-grid.json").read_text())
    assert str(con(19069)) == recorded["contrast_exact"]
    assert con(19068) >= 0
    assert all(con(k) >= 0 for k in range(0, 19069, 53))
    return {"contrast_at_19069h_matches_record": True}


def full_row_sign_choice():
    """Section 5: nonnegative distinct-index triple products and one row
    without off-diagonal zeros force a signature making every entry
    nonnegative.  Exhaustive over ternary sign patterns of orders 3 to 5."""
    counts = {}
    for n in (3, 4, 5):
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        hit = 0
        for signs in product((-1, 0, 1), repeat=len(pairs)):
            C = [[0] * n for _ in range(n)]
            for (i, j), s in zip(pairs, signs):
                C[i][j] = C[j][i] = s
            if any(C[i][j] * C[i][k] * C[j][k] < 0 for i in range(n)
                   for j in range(i + 1, n) for k in range(j + 1, n)):
                continue
            switchable = any(
                all(C[i][j] * S[i] * S[j] >= 0 for i, j in pairs)
                for S in product((1, -1), repeat=n))
            full = [r for r in range(n) if all(C[r][j] for j in range(n) if j != r)]
            if full:
                r = full[0]
                S = [1 if i == r or C[r][i] > 0 else -1 for i in range(n)]
                assert all(C[i][j] * S[i] * S[j] >= 0 for i, j in pairs)
                hit += 1
            elif not switchable:
                # a separating pattern has a zero in every row
                assert all(any(C[r][j] == 0 for j in range(n) if j != r)
                           for r in range(n))
        counts[n] = hit
    # the manuscript's four-cycle is such a separating pattern
    B = [[0, 1, 0, -1], [1, 0, 1, 0], [0, 1, 0, 1], [-1, 0, 1, 0]]
    assert all(B[i][j] * B[i][k] * B[j][k] == 0 for i in range(4)
               for j in range(4) for k in range(4) if len({i, j, k}) == 3)
    assert not any(all(B[i][j] * S[i] * S[j] >= 0 for i in range(4) for j in range(4))
                   for S in product((1, -1), repeat=4))
    return {"patterns_with_full_row_checked": counts}


def finner_roters_resolvent():
    """Evaluate Eisenbaum's (2.11) on the Finner–Roters example."""
    G = [[F(1), F(2, 5), F(7, 10)], [F(2, 5), F(1), F(7, 10)],
         [F(7, 10), F(7, 10), F(1)]]
    assert is_pd(G)
    G5 = inv(loaded(inv(G), [F(5)] * 3))
    sq = sum(G5[0][k] * G5[k][1] for k in range(3))
    assert (G5[0][1], sq) == (F(-1, 1880), F(1287, 1767200))
    return {"G5_12": str(G5[0][1]), "G5_squared_12": str(sq)}


if __name__ == "__main__":
    print(json.dumps({
        "sharp_family_thresholds": sharp_family_thresholds(),
        "exterior_grid": exterior_grid_cross_check(),
        "full_row_sign_choice": full_row_sign_choice(),
        "finner_roters_resolvent": finner_roters_resolvent(),
    }, indent=1, sort_keys=True))
