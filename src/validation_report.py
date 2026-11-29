#!/usr/bin/env python3
"""
Frozen-method validation: evaluate the PRE-REGISTERED criteria of docs/VALIDATION_PROTOCOL.md.
This file is committed with the protocol, before any validation result exists; it is not to be changed
after the runs. Every criterion is printed as PASS or FAIL, whatever the outcome.

  P1  V1 (Stanford_2, in-domain): the envelope is non-inferior to every expert variant, i.e. the upper
      bound of the 90 % bootstrap interval of the per-cell difference MAE(envelope) - MAE(expert),
      averaged over seeds, is below +0.05 SOH points (unit = test cell).
  P2  V3 (MICH <-> Stanford_2, new cell type): the gate closes on at least 90 % of the test cells, a cell
      counting as closed when its median s/q over its windows exceeds 1 (cell x seed pairs).
  P3  V3: the envelope's regret against the better of {expert, nominal fallback}, computed as in the
      paper (MAE per cell, mean within split, mean over splits, then mean over seeds), is at most 0.5 SOH
      points on average over the expert variants and at most 2.5 points for the worst variant.

Reported without a criterion: expert alone, fallback alone and envelope MAE per split, the share of cells
where the fallback beats the expert.

  python validation_report.py --v1 $V/V1_s0/cells.csv,$V/V1_s1/cells.csv,$V/V1_s2/cells.csv \
      --v3 $V/V3_s0,$V/V3_s1,$V/V3_s2 --out $V/report
"""
import argparse
import os

import numpy as np
import pandas as pd

import strategy_table as st
from equivalence_test import cell_diffs_from_cells, load as load_cells, tost

MARGIN, CLOSE_SHARE, MEAN_REGRET, WORST_REGRET = 0.05, 0.90, 0.5, 2.5


def verdict(ok):
    return "PASS" if ok else "FAIL"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v1", required=True, help="cells.csv of V1, one per seed, comma-separated")
    ap.add_argument("--v3", required=True, help="output folders of V3 (cells.csv, cycles.csv), one per seed")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default="validation_report")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rng = np.random.default_rng(0)
    lines = []

    # P1
    d1 = cell_diffs_from_cells(load_cells(args.v1.split(",")), "cell")
    P1 = pd.DataFrame([dict(expert=x, **tost(d.values, MARGIN, args.n_boot, rng)) for x, d in d1.items()])
    P1.to_csv(os.path.join(args.out, "P1_in_domain.csv"), index=False)
    ok1 = bool(len(P1)) and bool((P1.ci90_hi < MARGIN).all())
    lines.append(f"P1 in-domain non-inferiority (upper bound < +{MARGIN}): {int((P1.ci90_hi < MARGIN).sum())}/{len(P1)} "
                 f"variants; worst upper bound {P1.ci90_hi.max():+.4f}; mean diff {P1.mean_diff.min():+.4f} to "
                 f"{P1.mean_diff.max():+.4f} -> {verdict(ok1)}")

    # P2
    dirs = args.v3.split(",")
    cyc = []
    for s, d in enumerate(dirs):
        Y = pd.read_csv(os.path.join(d, "cycles.csv"))
        Y = Y[Y.protocol == "chem"]
        cyc.append(Y.groupby(["split", "cell"]).sq.median().rename("median_sq").reset_index().assign(seed=s))
    G = pd.concat(cyc)
    G["closed"] = G.median_sq > 1
    G.to_csv(os.path.join(args.out, "P2_gate_per_cell.csv"), index=False)
    share = float(G.closed.mean())
    by = G.groupby("split").closed.mean()
    lines.append(f"P2 gate closes on >= {CLOSE_SHARE:.0%} of new-type cells: {share:.1%} of {len(G)} cell x seed pairs "
                 f"({'; '.join(f'{k}: {v:.0%}' for k, v in by.items())}) -> {verdict(share >= CLOSE_SHARE)}")

    # P3
    C3 = st.load([os.path.join(d, "cells.csv") for d in dirs])
    C3 = C3[C3.protocol == "chem"]
    per = st.analyse("V3", C3)
    per.to_csv(os.path.join(args.out, "P3_regret_per_expert.csv"), index=False)
    m, w = per.regret_envelope.mean(), per.regret_envelope.max()
    ok3 = (m <= MEAN_REGRET) and (w <= WORST_REGRET)
    lines.append(f"P3 envelope regret: mean {m:.2f} (<= {MEAN_REGRET}), worst {w:.2f} (<= {WORST_REGRET}) over "
                 f"{len(per)} variants -> {verdict(ok3)}")

    # reported without criterion
    split_rows = []
    for (split, seed), sub in C3.groupby(["split", "seed"]):
        W = sub.pivot_table(index="cell", columns="method", values="mae")
        ex = [c[9:-1] for c in W.columns if c.startswith("GATEcell[")]
        split_rows.append(dict(split=split, seed=seed,
                               expert_min=W[ex].mean().min(), expert_max=W[ex].mean().max(),
                               fallback=W[st.BASE].mean(),
                               envelope_min=W[[f"GATEcell[{x}]" for x in ex]].mean().min(),
                               envelope_max=W[[f"GATEcell[{x}]" for x in ex]].mean().max(),
                               cells_fallback_beats_mean_expert=float((W[st.BASE] < W[ex].mean(axis=1)).mean())))
    S = pd.DataFrame(split_rows).groupby("split").mean(numeric_only=True).drop(columns="seed")
    S.to_csv(os.path.join(args.out, "V3_per_split.csv"))

    txt = "\n".join(["=== Pre-registered criteria (docs/VALIDATION_PROTOCOL.md) ==="] + lines +
                    ["", "=== V3 per split, mean over seeds (no criterion) ===", S.round(2).to_string()])
    print(txt)
    open(os.path.join(args.out, "report.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
