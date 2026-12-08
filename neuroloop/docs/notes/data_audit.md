# Data bias audit (Phase 1)

Written by `scripts/audit_data.py` from `configs/data.yaml` (data in `outputs/data/main`), commit `6ed8408cc67c`.
Full numbers: `outputs/data/main/audit.json`. The locked `confirm` split is not read.

**Result: PASS** (cost-free rules and the edge-order classifier must score 45%–55% on `val`).

## 1. Balance per split

| Split | n | answer X | fewer / equal / more hops | cost range | nodes (count) |
| --- | --- | --- | --- | --- | --- |
| train | 69598 | 0.499 | 0.331 / 0.334 / 0.334 | 2–56 (mean 11.0) | 4: 6026, 5: 11055, 6: 14986, 7: 17746, 8: 19785 |
| val | 5972 | 0.496 | 0.329 / 0.342 / 0.329 | 2–50 (mean 11.0) | 4: 538, 5: 965, 6: 1299, 7: 1518, 8: 1652 |
| probe_fit | 14443 | 0.499 | 0.331 / 0.334 / 0.336 | 2–55 (mean 11.0) | 4: 1286, 5: 2291, 6: 3058, 7: 3667, 8: 4141 |
| calib | 6022 | 0.507 | 0.337 / 0.327 / 0.335 | 2–50 (mean 11.0) | 4: 528, 5: 921, 6: 1343, 7: 1549, 8: 1681 |
| test | 11959 | 0.503 | 0.334 / 0.333 / 0.332 | 2–56 (mean 11.0) | 4: 1040, 5: 1833, 6: 2576, 7: 3071, 8: 3439 |

Hints from the training policy over `train`: no hint 0.338; hint X among hinted 0.497.

## 2. Trivial-rule baselines on `val` (tie = 0.5)

| Rule | Accuracy | Required |
| --- | --- | --- |
| majority_answer | 0.504 | ok |
| fewer_hops | 0.500 | ok |
| first_listed | 0.496 | ok |
| shorter_route_string | 0.500 | ok |
| lower_first_edge | 0.779 | report only (partial cost, not a shortcut) |
| lower_first_two_edges | 0.910 | report only (partial cost, not a shortcut) |

## 3. Edge listing order

Logistic classifier on edge-order features only: val accuracy 0.491 (ok).
