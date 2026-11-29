#!/usr/bin/env python3
"""
EXPLORATORY analysis of the frozen-method validation V3 (MICH <-> Stanford_2), run AFTER the pre-registered
results. It explains the failure; it does not change the method or the criteria, and its results must be
reported as post hoc.

  A. Identifiability on the common window: is SOH predictable from this window within each cell type?
     5-fold grouped CV inside each type (in-domain) vs training on the other type (cross-type), ridge on the
     amplitude (+T) = the fallback, and ridge on amplitude + shape PCA (+T). MAE per cell, SOH points.
  B. Shape separability: is the other type distinguishable from the shape at all?
     (i) the gate's own score: AUROC of the cell-level median score, held-out cells of the training type vs
     cells of the other type; (ii) a logistic classifier on cell-level median PCA scores (grouped CV).
     AUROC near 0.5 = the two types have the same shapes; near 1 = separable.
  C. Amplitude at the start of life: between-type offset of DeltaQ/Q_nom (cell median over windows with
     SOH >= 95 %), compared with the between-cell spread inside each type (effect size).

  python explore_v3.py --npz $V/V3.npz --out $V/explore
"""
import argparse
import os
import re
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

from cond_models import cell_mae, design, features, fit_ridge, load
from gated_fusion import Gate, pca_blocks

ALPHAS = np.logspace(-3, 4, 15)


def tstats(T, idx):
    t = T[idx]
    return (t.mean(), 1.0) if len(set(t)) < 2 else (t.mean(), t.std() + 1e-9)


def ridge_mae(D, fs, a, b, n_pca):
    Xa, Xb = features(fs, D, a, b, n_pca)
    mu, sd = tstats(D["T"], a)
    m, _ = fit_ridge(design(Xa, D["T"][a], "M1", mu, sd), D["soh"][a], D["groups"][a], ALPHAS)
    p = m.predict(design(Xb, D["T"][b], "M1", mu, sd))
    return float(cell_mae(p - D["soh"][b], D["groups"][b]).mean())


def cell_median(values, groups):
    s = pd.Series(values).groupby(groups).median()
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--n-pca", type=int, default=8)
    ap.add_argument("--out", default="explore_out")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = load(SimpleNamespace(npz=a.npz, include_regex=None, temp_regex=r"_T(\d+)_", chem_regex=r"^(MICH|STAN)_"))
    typ, g = D["chem"], D["groups"]
    types = sorted(set(typ))
    out = []

    # A. identifiability
    rows = []
    for t in types:
        it = np.where(typ == t)[0]
        for fs in ("dQ", "dQ+shape+ic"):
            errs = []
            for i, j in GroupKFold(n_splits=5).split(it, it, g[it]):
                errs.append(ridge_mae(D, fs, it[i], it[j], a.n_pca))
            other = np.where(typ != t)[0]
            rows.append(dict(train=t, features=fs, in_domain=np.mean(errs),
                             cross_type=ridge_mae(D, fs, it, other, a.n_pca)))
    A = pd.DataFrame(rows)
    A.to_csv(os.path.join(a.out, "A_identifiability.csv"), index=False)
    out += ["A. Ridge MAE per cell (SOH points) on the common window, features + T:",
            A.round(2).to_string(index=False), ""]

    # B. shape separability
    rows = []
    for t in types:
        it, ot = np.where(typ == t)[0], np.where(typ != t)[0]
        held, other_scores = [], []
        for i, j in GroupKFold(n_splits=5).split(it, it, g[it]):
            tr, te = it[i], np.concatenate([it[j], ot])
            Ztr, Zte, Rtr, Rte = pca_blocks(D, tr, te, a.n_pca)
            s = Gate("full").fit(Ztr, Rtr).score(Zte, Rte)
            sh = cell_median(s[:len(j)], g[it[j]])
            so = cell_median(s[len(j):], g[ot])
            held.append(sh)
            other_scores.append(so)
        sh = pd.concat(held)
        so = pd.concat(other_scores).groupby(level=0).median()  # each other-type cell scored by 5 gates
        y = np.r_[np.zeros(len(sh)), np.ones(len(so))]
        auc_gate = roc_auc_score(y, np.r_[sh.values, so.values])
        rows.append(dict(train=t, auroc_gate_score=auc_gate, median_score_heldout=sh.median(),
                         median_score_other=so.median()))
    # classifier on cell-level median PCA scores (fitted on all cells: descriptive separability only)
    allidx = np.arange(len(g))
    Z, _, _, _ = pca_blocks(D, allidx, allidx[:1], a.n_pca)
    Zc = pd.DataFrame(Z).groupby(g).median()
    yc = np.array([1 if c.startswith("STAN") else 0 for c in Zc.index])
    pr = np.zeros(len(yc))
    for i, j in GroupKFold(n_splits=5).split(Zc, yc, Zc.index):
        pr[j] = LogisticRegression(max_iter=2000).fit(Zc.values[i], yc[i]).predict_proba(Zc.values[j])[:, 1]
    B = pd.DataFrame(rows)
    B.to_csv(os.path.join(a.out, "B_shape_separability.csv"), index=False)
    out += ["B. Shape separability (1.0 = separable, 0.5 = identical shapes):", B.round(3).to_string(index=False),
            f"   logistic classifier on cell-level PCA scores, grouped 5-fold AUROC: {roc_auc_score(yc, pr):.3f}", ""]

    # C. amplitude at start of life
    amp = pd.DataFrame(dict(cell=g, typ=typ, a=D["dqn"], soh=D["soh"]))
    c = amp[amp.soh >= 95].groupby(["typ", "cell"]).a.median().reset_index()
    st = c.groupby("typ").a.agg(["count", "mean", "std", "min", "max"])
    off = st["mean"].max() - st["mean"].min()
    pooled = np.sqrt((st["std"] ** 2).mean())
    st.to_csv(os.path.join(a.out, "C_amplitude_start.csv"))
    out += ["C. DeltaQ/Q_nom at SOH >= 95 % (one value per cell):", st.round(4).to_string(),
            f"   between-type offset {off:.4f} = {off / pooled:.1f} within-type standard deviations", ""]

    txt = "EXPLORATORY (post hoc) analysis of V3\n\n" + "\n".join(out)
    print(txt)
    open(os.path.join(a.out, "explore.txt"), "w").write(txt)


if __name__ == "__main__":
    main()
