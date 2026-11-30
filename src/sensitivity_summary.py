#!/usr/bin/env python3
"""
One-at-a-time sensitivity of the envelope to its parameters (run_sensitivity.slurm): each configuration
changes ONE parameter of the final method (firstk K = 5, self-referenced causal fallback with 3 reference
windows, q = 0.99, k = 10, 8 PCA components per block), all others at their default. No training: cached
expert predictions only.

For each configuration:
  regret_macro    envelope regret against the better of {expert, fallback}, mean over dataset x protocol x
                  expert (each averaged over seeds), then macro average over the paper datasets
  regret_worst    worst of these cases
  mae_env_macro   envelope MAE (SOH points), macro average over the paper datasets
  noninf_in_dom   in-domain non-inferiority (upper bound of the 90 % bootstrap interval of the per-cell
                  difference envelope - expert < +0.05), number of dataset x expert tests passed
  W1, W2          envelope regret on the held-out products (exploratory; these data informed the design)

  python sensitivity_summary.py --root $R/sensitivity --out $R/sensitivity/summary
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

import strategy_table as st
from equivalence_test import cell_diffs_from_cells, tost

PAPER = ["Tongji", "Tongji_blend", "MICH", "ISU_c5", "ISU_rate", "ISU_ratemix"]
HELD_OUT = ["W1", "W2"]
IN_DOMAIN = ["Tongji", "MICH", "ISU_c5", "ISU_ratemix"]
MARGIN = 0.05


def cells(cfg_dir, name):
    files = [os.path.join(cfg_dir, f"{name}_s{s}", "cells.csv") for s in range(3)]
    missing = [f for f in files if not os.path.exists(f)]
    if missing:
        raise SystemExit(f"missing: {missing}")
    return st.load(files)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="sensitivity_summary")
    ap.add_argument("--n-boot", type=int, default=2000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for cfg_dir in sorted(glob.glob(os.path.join(a.root, "*/"))):
        cfg = os.path.basename(cfg_dir.rstrip("/"))
        if cfg == os.path.basename(a.out.rstrip("/")):
            continue
        C = {n: cells(cfg_dir, n) for n in PAPER + HELD_OUT}
        per = pd.concat([st.analyse(n, C[n]) for n in PAPER])
        by_ds = per.groupby("dataset")[["regret_envelope", "mae_envelope"]].mean()
        rng = np.random.default_rng(0)
        hi = [tost(d.values, MARGIN, a.n_boot, rng)["ci90_hi"]
              for n in IN_DOMAIN for d in cell_diffs_from_cells(C[n], "cell").values()]
        w = {n: st.analyse(n, C[n][C[n].protocol == "chem"]).regret_envelope for n in HELD_OUT}
        rows.append(dict(config=cfg, regret_macro=by_ds.regret_envelope.mean(), regret_worst=per.regret_envelope.max(),
                         mae_env_macro=by_ds.mae_envelope.mean(),
                         noninf_in_dom=f"{int(np.sum(np.array(hi) < MARGIN))}/{len(hi)}",
                         worst_upper_bound=float(np.max(hi)),
                         W1_mean=w["W1"].mean(), W1_worst=w["W1"].max(),
                         W2_mean=w["W2"].mean(), W2_worst=w["W2"].max()))
    S = pd.DataFrame(rows).set_index("config")
    order = ["default"] + sorted(c for c in S.index if c != "default")
    S = S.loc[[c for c in order if c in S.index]]
    S.to_csv(os.path.join(a.out, "sensitivity.csv"))
    pd.set_option("display.width", 200)
    print("One-at-a-time sensitivity (SOH points; W1/W2 exploratory)")
    print(S.round(3).to_string())


if __name__ == "__main__":
    main()
