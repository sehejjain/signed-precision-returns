# Reproduce the exact checks

Run from the repository root with the Python 3.10 or later standard library
on macOS or Linux. Use Python with assertions enabled. The scripts require
no packages or data downloads. One checker sets a 120-second CPU limit.

```sh
(
  set -eu
  mkdir -p output/replay
  python3 -IB artifact/verify.py > output/replay/signed-support.json
  python3 -IB artifact/independent/reproduce.py > output/replay/independent.json
  python3 -IB paper/trace_checks.py > output/replay/trace.json
  python3 -IB checks/exact_controls.py > output/replay/exact-controls.json
  python3 -IB checks/exterior_grid.py > output/replay/exterior-grid.json
  python3 -IB checks/margin_and_resolvent.py > output/replay/margin-and-resolvent.json
  shasum -a 256 -c paper/REPORTS.sha256
)
```

The first two scripts independently enumerate signed supports and reproduce
the Colbrook triangle. The trace checker verifies the two-endpoint
construction on 18 matrices at two observation precisions, the 1,771
triangle baselines below 21 measurements, the finite greedy example, and
relative-margin comparisons. The remaining scripts check the bounds and
examples with rational arithmetic, enumerate the 19,069 smaller exterior
grid loads, and cross-check the exterior certificate, sharpness thresholds,
and resolvents. Run the exterior-grid checker before the final script so
that the final script can read its generated certificate.
