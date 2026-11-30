#!/usr/bin/env python3
"""
Frozen-method validation W1/W2: evaluate the PRE-REGISTERED criteria of docs/VALIDATION_PROTOCOL_W.md.
Committed with the protocol, before any W1/W2 data are extracted; not to be changed after the runs.
Every criterion is printed as PASS or FAIL, whatever the outcome.

For each test (W1: Tongji -> CALCE, W2: Tongji -> UL_PUR), method = envelope with --calib firstk --calib-k 5:
  G  the gate closes on at least 90 % of the test cells, a cell counting as closed when its median s/q over
     its windows exceeds 1 (cell x seed pairs).
  R  the envelope's regret against the better of {expert, nominal fallback}, computed as in the paper (MAE
     per cell, mean within split, mean over splits, mean over seeds), is at most 0.5 SOH points on average
     over the expert variants and at most 2.5 points for the worst variant.
The validation passes if G and R pass for both W1 and W2.

Reported without a criterion: expert, fallback and envelope MAE, share of cells where the fallback beats
the expert.

  python validation_report_w.py --test W1=$V/W1_s0/wrap,$V/W1_s1/wrap,$V/W1_s2/wrap \
      --test W2=$V/W2_s0/wrap,$V/W2_s1/wrap,$V/W2_s2/wrap \
      --out $V/report_W
"""
import argparse
import os

import pandas as pd

import strategy_table as st

CLOSE_SHARE, MEAN_REGRET, WORST_REGRET, N_SEEDS = 0.90, 0.5, 2.5, 3


def verdict(ok):
    return "PASS" if ok else "FAIL"


def evaluate(name, dirs, out):
    if len(dirs) != N_SEEDS:
        raise SystemExit(f"{name}: {len(dirs)} seed folders given, {N_SEEDS} pre-registered")
    for d in dirs:
        for f in ("cells.csv", "cycles.csv"):
            if not os.path.exists(os.path.join(d, f)):
                raise SystemExit(f"{name}: missing {os.path.join(d, f)} (no partial report)")
    lines = []
    # G
    cyc = []
    for s, d in enumerate(dirs):
        Y = pd.read_csv(os.path.join(d, "cycles.csv"))
        Y = Y[Y.protocol == "chem"]
        cyc.append(Y.groupby(["split", "cell"]).sq.median().rename("median_sq").reset_index().assign(seed=s))
    G = pd.concat(cyc)
    G["closed"] = G.median_sq > 1
    G.to_csv(os.path.join(out, f"{name}_G_gate_per_cell.csv"), index=False)
    share = float(G.closed.mean())
    okG = share >= CLOSE_SHARE
    lines.append(f"{name} G  gate closes on >= {CLOSE_SHARE:.0%} of test cells: {share:.1%} of {len(G)} cell x seed "
                 f"pairs (median s/q {G.median_sq.median():.2f}) -> {verdict(okG)}")
    # R
    C = st.load([os.path.join(d, "cells.csv") for d in dirs])
    C = C[C.protocol == "chem"]
    per = st.analyse(name, C)
    per.to_csv(os.path.join(out, f"{name}_R_regret_per_expert.csv"), index=False)
    m, w = per.regret_envelope.mean(), per.regret_envelope.max()
    okR = bool(len(per)) and (m <= MEAN_REGRET) and (w <= WORST_REGRET)
    lines.append(f"{name} R  envelope regret: mean {m:.2f} (<= {MEAN_REGRET}), worst {w:.2f} (<= {WORST_REGRET}) "
                 f"over {len(per)} variants -> {verdict(okR)}")
    # no criterion
    lines.append(f"{name}    (no criterion) MAE expert {per.mae_expert.min():.2f}-{per.mae_expert.max():.2f}, "
                 f"fallback {per.mae_fallback.mean():.2f}, envelope {per.mae_envelope.min():.2f}-"
                 f"{per.mae_envelope.max():.2f}; splits: {', '.join(sorted(C.split.unique()))}")
    return okG and okR, lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", action="append", required=True, help="NAME=dir_s0,dir_s1,dir_s2 (W1 and W2)")
    ap.add_argument("--out", default="validation_report_W")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tests = dict(t.split("=", 1) for t in args.test)
    if sorted(tests) != ["W1", "W2"]:
        raise SystemExit("pre-registered tests: W1 and W2")
    ok, lines = True, ["=== Pre-registered criteria (docs/VALIDATION_PROTOCOL_W.md) ==="]
    for name in ("W1", "W2"):
        o, l = evaluate(name, tests[name].split(","), args.out)
        ok &= o
        lines += l
    lines.append(f"Validation W (G and R on W1 and W2) -> {verdict(ok)}")
    txt = "\n".join(lines)
    print(txt)
    open(os.path.join(args.out, "report.txt"), "w").write(txt + "\n")


if __name__ == "__main__":
    main()
