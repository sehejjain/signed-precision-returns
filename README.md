# Supermodularity of inverse traces under diagonal perturbations

Reproducibility code for the revised paper by Sehej Jain, Agastya Seth
and Yash Tomar.

How much does the trace of a matrix inverse decrease when several diagonal
entries increase together? These scripts compare that decrease with the sum
of the decreases from increasing each entry separately. They cover repeated
measurements and coordinate deletions. All inputs are generated locally.

## Run all nine checks

From the root of a fresh checkout, run either command with Python 3.11 or
later, Bash or Zsh, and `shasum`. Only the Python standard library is used.

```sh
bash replay.sh
```

```sh
zsh replay.sh
```

No network access is needed. The launcher uses `python3` by default. To
select another interpreter, set `PYTHON` to its absolute path. The reference
run used CPython 3.11.16 on arm64 macOS. The checks run one at a time
with assertions enabled and a 120-second CPU limit per process.

The launcher verifies [source checksums](SOURCES.sha256), writes nine
JSON reports to `output/replay/` and checks their SHA-256 digests against
the [original six](paper/REPORTS.sha256) and [three additional reports](checks/REPORTS.sha256).
A successful run ends with `All nine reports match.` and the output path.
The launcher stops if `output/replay/` already exists. Use a fresh copy to
repeat the checks without overwriting earlier reports.

## Checks for the revised paper

| Script | What it checks |
| --- | --- |
| [signs.py](checks/signs.py) | For each of 2,000 active matrix and weight combinations, one baseline and one coordinate pair give a strict reversal for four choices of increments (8,000 contrasts). Other examples test cancellation and targets outside the cycle. |
| [bounds.py](checks/bounds.py) | The finite-dimensional bound for the unweighted trace, including 24,057 deletion ratios on 729 four-vertex matrices, seeded bundles, equality cases and limits. |
| [cofactors.py](checks/cofactors.py) | Independent determinant calculations recover the contrast −1/1092 in [Colbrook’s example](https://arxiv.org/abs/2607.19282v1) and the equality ratios 20√99 − 198, 8/9 and 24/25. |

The first two scripts use [arithmetic.py](checks/arithmetic.py) for rational
matrix inversion. The third uses principal cofactors. The four-vertex tests
cover all signed patterns with specified edge magnitudes. The proofs in the
paper establish the results for arbitrary dimensions and magnitudes.

## Earlier preprint

[Signed precision graphs and diminishing returns of Gaussian measurements](https://arxiv.org/abs/2612.10331v1)
is the original preprint. Its [six-check snapshot](https://github.com/sehejjain/signed-precision-returns/tree/e636b14f0074d604f8f218174c9e2a86a7767832)
covers signed supports, trace reversals, finite-noise examples and margin
bounds. The [original replay guide](paper/REPRODUCE.md) runs those six
checks alone. The three scripts above extend that set for the revised paper.
