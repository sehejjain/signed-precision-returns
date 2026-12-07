"""Exact direct-inverse checks for the Gaussian measurement classifications."""
from fractions import Fraction as F
from itertools import combinations, product
import json


def inverse(matrix):
    n = len(matrix)
    rows = [[F(x) for x in row] + [F(i == j) for j in range(n)]
            for i, row in enumerate(matrix)]
    for pivot in range(n):
        diagonal = rows[pivot][pivot]
        assert diagonal > 0
        rows[pivot] = [x / diagonal for x in rows[pivot]]
        for i, row in enumerate(rows):
            if i != pivot and row[pivot]:
                factor = row[pivot]
                rows[i] = [x-factor*y for x, y in zip(row, rows[pivot])]
    return [row[n:] for row in rows]


def principal(matrix, indices):
    return [[matrix[i][j] for j in indices] for i in indices]


def add_diagonal(matrix, additions):
    return [[x + additions.get(i, 0) if i == j else x
             for j, x in enumerate(row)] for i, row in enumerate(matrix)]


def precision(graph):
    matrix = [[-(1+(i+j)%3)*edge for j, edge in enumerate(row)]
              for i, row in enumerate(graph)]
    for i, row in enumerate(matrix):
        row[i] = sum(map(abs, row))+2+i%2
    return matrix


def switchable(graph):
    signs = {}
    for root in range(len(graph)):
        if root in signs:
            continue
        signs[root] = 1
        stack = [root]
        while stack:
            i = stack.pop()
            for j, edge in enumerate(graph[i]):
                if not edge:
                    continue
                required = signs[i]*edge
                if j not in signs:
                    signs[j] = required
                    stack.append(j)
                elif signs[j] != required:
                    return False
    return True


def exhaustive_switchable(graph):
    n = len(graph)
    edges = [(i,j,graph[i][j]) for i,j in combinations(range(n),2) if graph[i][j]]
    return any(all(signs[i]*signs[j] == edge for i,j,edge in edges)
               for signs in product((-1,1), repeat=n))


def negative_cycle(graph):
    def search(path, sign):
        if len(path) == width:
            if sign*graph[path[-1]][path[0]] == -1:
                return path
            return None
        for nxt in range(path[0]+1, len(graph)):
            edge = graph[path[-1]][nxt]
            if edge and nxt not in path:
                found = search(path+(nxt,), sign*edge)
                if found:
                    return found
        return None

    for width in range(3,len(graph)+1):
        for start in range(len(graph)):
            found = search((start,), 1)
            if found:
                assert all(not graph[i][j] or b-a in (1,width-1)
                           for (a,i),(b,j) in combinations(enumerate(found),2))
                return found
    raise AssertionError("nonswitchable graph without a negative cycle")


def trace(matrix):
    return sum(row[i] for i, row in enumerate(matrix))


def contrast(losses):
    base, first, second, both = losses
    return base-first-second+both


def positive_checks(matrix):
    n = len(matrix)
    signs_checked = 0
    for d in ({}, dict.fromkeys(range(n),1), {i:i+2 for i in range(n)}):
        cov = inverse(add_diagonal(matrix,d))
        for i,j,k in product(range(n),repeat=3):
            assert cov[i][j]*cov[i][k]*cov[j][k] >= 0
            signs_checked += 1
    errors = [
        trace(inverse(principal(matrix, [i for i in range(n) if mask & (1 << i)])))
        for mask in range(1 << n)
    ]
    trace_checks = 0
    for mask, base in enumerate(errors):
        for i,j in combinations([1 << k for k in range(n) if mask & (1 << k)],2):
            assert contrast([base, errors[mask-i],errors[mask-j],errors[mask-i-j]]) >= 0
            trace_checks += 1
    return signs_checked,trace_checks


def triangle(cov, i,j,k):
    return cov[i][j]*cov[i][k]*cov[j][k]


def observed_losses(matrix, remaining, target):
    rows = [inverse(principal(matrix, vertices)) for vertices in remaining]
    return [row[vertices.index(target)][vertices.index(target)]
            for row,vertices in zip(rows,remaining)], [trace(row) for row in rows]


def strict_checks(matrix, cycle):
    i,j,k = cycle[:3]
    n = len(matrix)
    outside = [v for v in range(n) if v not in cycle]
    shift = 1
    while True:
        shifted = add_diagonal(matrix,dict.fromkeys((i,j,k),shift))
        if triangle(inverse(principal(shifted,cycle)),0,1,2) < 0:
            break
        shift *= 2
        assert shift < 2**36
    outside_shift = int(bool(outside))
    while True:
        base = add_diagonal(shifted,dict.fromkeys(outside,outside_shift))
        triplet = triangle(inverse(base),i,j,k)
        if triplet < 0:
            break
        outside_shift *= 2
        assert 0 < outside_shift < 2**36
    additions = ({},{j:1},{k:1},{j:1,k:1})
    noisy = contrast([inverse(add_diagonal(base,d))[i][i] for d in additions])
    assert noisy < 0

    observed = ((),(j,),(k,),(j,k))
    remaining = [[v for v in cycle if v not in group] for group in observed]
    target_losses, trace_losses = observed_losses(shifted,remaining,i)
    target_delta = contrast(target_losses)
    assert target_delta < 0
    scale = 1
    while contrast(trace_losses)+(scale**2-1)*target_delta >= 0:
        scale *= 2
    weights = [F(1,scale) if v == i else F(1) for v in range(n)]
    rescaled = [[value*weights[r]*weights[c] for c,value in enumerate(row)]
                for r,row in enumerate(shifted)]
    _, new_trace = observed_losses(rescaled,remaining,i)
    noiseless = contrast(new_trace)
    assert noiseless == contrast(trace_losses)+(scale**2-1)*target_delta < 0
    return {"cycle":list(cycle), "anchor_shift":shift,"outside_shift":outside_shift,
            "precision_rescaling":scale,"triangle":str(triplet),
            "noisy_contrast":str(noisy),"noiseless_contrast":str(noiseless)}


def graph_from(n, edges):
    graph = [[0]*n for _ in range(n)]
    for i,j,edge in edges:
        graph[i][j] = graph[j][i] = edge
    return graph


def small_patterns():
    for n in range(1,5):
        edges = list(combinations(range(n),2))
        for signs in product((-1,0,1),repeat=len(edges)):
            yield str(n)+":"+"".join("mzp"[x+1] for x in signs), graph_from(
                n,[(i,j,v) for (i,j),v in zip(edges,signs)])


def cycle_patterns():
    for n in range(5,13):
        for bad in (False,True):
            for extra in (False,True):
                edges = [(i,i+1,(-1 if i%2 else 1)) for i in range(n-1)]
                sign_product = (-1)**sum(edge<0 for i,j,edge in edges)
                edges.append((n-1,0,sign_product*(-1 if bad else 1)))
                if extra:
                    cycle_signs = [1]
                    for _,_,edge in edges[:n-1]:
                        cycle_signs.append(cycle_signs[-1]*edge)
                    edges.extend((i,n,cycle_signs[i]) for i in (0,1,2))
                yield f"{n}:{int(bad)}:{int(extra)}",graph_from(n+extra,edges)


def run(cases, small):
    signs = trace_count = balanced = 0
    violations = {}
    for label, graph in cases:
        matrix = precision(graph)
        qualifies = switchable(graph)
        assert qualifies == exhaustive_switchable(graph)
        if not small:
            assert qualifies == (label.split(":")[1] == "0")
        if qualifies:
            balanced += 1
            product_count, noiseless_count = positive_checks(matrix)
            signs += product_count
            trace_count += noiseless_count
        else:
            violations[label] = strict_checks(matrix,negative_cycle(graph))
    assert (balanced,len(violations)) == ((420,340) if small else (16,16))
    return {"positive":balanced,"triple_checks":signs,"trace_checks":trace_count,
            "negative":len(violations),"witnesses":violations}


def main():
    small = run(small_patterns(), True)
    cycles = run(cycle_patterns(), False)
    controls = [
        positive_checks(precision(graph_from(5,[(0,1,1),(1,2,-1),(1,3,1),(3,4,-1)]))),
        positive_checks(precision(graph_from(3,[]))),
    ]
    example = [[5,1,-2],[1,5,-2],[-2,-2,6]]
    losses = [trace(inverse(principal(example,indices)))
              for indices in ((0,1,2),(1,2),(0,2),(2,))]
    assert contrast(losses) == F(-1,1092)
    print(json.dumps({"small":small,"cycles":cycles,"controls":controls,
                      "colbrook_strict":str(contrast(losses))},indent=2,sort_keys=True))


if __name__ == "__main__":
    main()
