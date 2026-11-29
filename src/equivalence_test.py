#!/usr/bin/env python3
"""
In-domain equivalence test: is the envelope's error the same as the expert's, within a margin fixed in
advance? Absence of a significant difference is not equivalence, so we use two one-sided tests (TOST).

Statistical unit = the test cell. For each expert X and each test cell, the paired difference
    d = MAE_cell(GATEcell[X]) - MAE_cell(X)
is computed per seed and averaged over seeds (cells are the independent units, seeds are not).
For each dataset x expert, and for each dataset pooled over experts (d averaged over the experts of a cell):
  - mean d, 90 % percentile bootstrap interval over cells (the TOST interval at alpha = 0.05),
  - TOST p-value from paired one-sample t-tests against -margin and +margin,
  - Holm correction over all dataset x expert tests (and separately over the pooled tests),
  - largest per-cell degradation and share of cells with d > margin.
Equivalent = Holm-adjusted TOST p < 0.05 (the 90 % interval then also lies inside [-margin, +margin]).

Inputs, as for strategy_table.py: one cells.csv per seed (gated_wrapper.py), grouped by dataset:

  python equivalence_test.py \
     Tongji=$R/wrap/cells.csv,$R/seeds/Tongji_s1/wrap/cells.csv,$R/seeds/Tongji_s2/wrap/cells.csv \
     MICH=...  ISU=...  --protocol cell --margin 0.05 --out $R/equivalence

Optional early-window analysis from cycles.csv (gated_wrapper.py --dump-cycles X ...), restricted to each
test cell's first --first-windows windows, where start-up false alarms occur:

  python equivalence_test.py Tongji=... --cycles Tongji=$R/wrap/cycles.csv,... --first-windows 3

Outputs in --out: equivalence_per_expert.csv, equivalence_pooled.csv (and *_first_windows.csv).
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats


def parse_groups(items):
    out = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"expected Name=file1,file2,... ; got {it}")
        name, files = it.split("=", 1)
        out[name] = [f for f in files.split(",") if f]
    return out


def load(files):
    out = []
    for s, f in enumerate(files):
        if not os.path.exists(f):
            raise SystemExit(f"missing: {f}")
        C = pd.read_csv(f)
        C["seed"] = s
        out.append(C)
    return pd.concat(out, ignore_index=True)


def tost(d, margin, n_boot, rng):
    d = np.asarray(d, float)
    n, m = len(d), float(np.mean(d))
    se = float(np.std(d, ddof=1) / np.sqrt(n)) if n > 1 else 0.0
    if se == 0.0:
        p = 0.0 if abs(m) < margin else 1.0
    else:
        p_low = 1 - stats.t.cdf((m + margin) / se, n - 1)   # H0: mean <= -margin
        p_up = stats.t.cdf((m - margin) / se, n - 1)        # H0: mean >= +margin
        p = float(max(p_low, p_up))
    b = rng.choice(d, size=(n_boot, n), replace=True).mean(1)
    lo, hi = np.percentile(b, [5, 95])
    return dict(n_cells=n, mean_diff=m, ci90_lo=lo, ci90_hi=hi, p_tost=p, max_cell_diff=float(d.max()),
                share_cells_above_margin=float(np.mean(d > margin)))


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def cell_diffs_from_cells(C, protocol):
    """{expert: Series of d indexed by (split, cell)}, d averaged over seeds."""
    C = C[C.protocol == protocol]
    experts = sorted({m[9:-1] for m in C.method.unique() if m.startswith("GATEcell[")})
    out = {}
    for x in experts:
        env = f"GATEcell[{x}]"
        per_seed = []
        for s, sub in C.groupby("seed"):
            W = sub[sub.method.isin([x, env])].pivot_table(index=["split", "cell"], columns="method", values="mae")
            if x in W and env in W:
                per_seed.append((W[env] - W[x]).dropna().rename(s))
        if per_seed:
            out[x] = pd.concat(per_seed, axis=1).mean(axis=1)  # mean over the seeds available for that cell
    return out


def cell_diffs_from_cycles(Y, protocol, first):
    """Same, on the first `first` windows of each test cell, from cycles.csv (rank = window order)."""
    Y = Y[(Y.protocol == protocol) & (Y["rank"] <= first)]
    experts = [c[5:-1] for c in Y.columns if c.startswith("pred[")]
    out = {}
    for x in experts:
        p = Y[f"pred[{x}]"]
        env = Y["base"] + Y["wc"] * (p - Y["base"])
        e = pd.DataFrame(dict(seed=Y.seed, split=Y.split, cell=Y.cell,
                              d=(env - Y.y).abs() - (p - Y.y).abs()))
        e = e.dropna()
        if len(e):
            per_cell = e.groupby(["seed", "split", "cell"]).d.mean()
            out[x] = per_cell.groupby(level=["split", "cell"]).mean()
    return out


def analyse(diffs_by_ds, margin, n_boot, seed, label):
    rng = np.random.default_rng(seed)
    per, pooled = [], []
    for ds, diffs in diffs_by_ds.items():
        for x, d in diffs.items():
            per.append(dict(dataset=ds, expert=x, **tost(d.values, margin, n_boot, rng)))
        if diffs:
            M = pd.concat(diffs, axis=1).mean(axis=1)  # one value per cell: mean over experts
            pooled.append(dict(dataset=ds, n_experts=len(diffs), **tost(M.values, margin, n_boot, rng)))
    P, Q = pd.DataFrame(per), pd.DataFrame(pooled)
    for T in (P, Q):
        if len(T):
            T["p_holm"] = holm(T.p_tost.values)
            T["equivalent"] = T.p_holm < 0.05
    print(f"\n=== {label}: TOST, margin ±{margin:g} SOH points, unit = test cell ===")
    if len(Q):
        print(Q.round(4).to_string(index=False))
    if len(P):
        print(f"\nPer expert: {int(P.equivalent.sum())} of {len(P)} dataset x expert tests equivalent after Holm;"
              f" largest |mean diff| {P.mean_diff.abs().max():.4f}; largest per-cell degradation"
              f" {P.max_cell_diff.max():.3f} points")
        print(P.sort_values("p_holm", ascending=False).head(10).round(4).to_string(index=False))
    return P, Q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="+", help="Name=cells_seed0.csv,cells_seed1.csv,...")
    ap.add_argument("--protocol", default="cell")
    ap.add_argument("--margin", type=float, default=0.05, help="equivalence margin, SOH points (fixed in advance)")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cycles", nargs="*", default=None, help="Name=cycles_seed0.csv,... for the early-window test")
    ap.add_argument("--first-windows", type=int, default=3)
    ap.add_argument("--out", default="equivalence_out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    diffs = {ds: cell_diffs_from_cells(load(f), args.protocol) for ds, f in parse_groups(args.groups).items()}
    P, Q = analyse(diffs, args.margin, args.n_boot, args.seed, f"protocol '{args.protocol}', all windows")
    P.to_csv(os.path.join(args.out, "equivalence_per_expert.csv"), index=False)
    Q.to_csv(os.path.join(args.out, "equivalence_pooled.csv"), index=False)

    if args.cycles:
        dc = {ds: cell_diffs_from_cycles(load(f), args.protocol, args.first_windows)
              for ds, f in parse_groups(args.cycles).items()}
        P2, Q2 = analyse(dc, args.margin, args.n_boot, args.seed,
                         f"protocol '{args.protocol}', first {args.first_windows} windows of each cell")
        P2.to_csv(os.path.join(args.out, "equivalence_per_expert_first_windows.csv"), index=False)
        Q2.to_csv(os.path.join(args.out, "equivalence_pooled_first_windows.csv"), index=False)
    print(f"\nFiles in {args.out}/")


if __name__ == "__main__":
    main()
