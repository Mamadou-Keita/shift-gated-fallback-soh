#!/usr/bin/env python3
"""
EXPLORATORY (post hoc), V3: why does the gate stay open on MICH cells when the Stanford-trained score
separates them (cell-level AUROC 0.999)? Hypothesis: the threshold q, the 0.99 quantile of held-out
training scores pooled over windows, is inflated by a few outlying Stanford cells.

For each V3 split: q exactly as in the method, quantiles of the pooled held-out scores, how many cells
own the top 1 % of held-out windows, and the median score of the test cells.

  python explore_v3_threshold.py --npz $V/V3.npz
"""
import argparse
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from cond_models import load, splits
from gated_fusion import Gate, calibrate_gate, pca_blocks


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--n-pca", type=int, default=8)
    a = ap.parse_args()
    D = load(SimpleNamespace(npz=a.npz, include_regex=None, temp_regex=r"_T(\d+)_", chem_regex=r"^(MICH|STAN)_"))
    g = D["groups"]
    for name, tr, te in splits(D, "chem"):
        q = calibrate_gate(D, tr, a.n_pca, 0.99)
        s_all, c_all = [], []
        gk = GroupKFold(n_splits=min(5, len(np.unique(g[tr]))))
        for i, j in gk.split(tr, tr, g[tr]):
            Ztr, Zte, Rtr, Rte = pca_blocks(D, tr[i], tr[j], a.n_pca)
            s_all.append(Gate("full").fit(Ztr, Rtr).score(Zte, Rte))
            c_all.append(g[tr[j]])
        s, c = np.concatenate(s_all), np.concatenate(c_all)
        top = s >= np.quantile(s, 0.99)
        own = pd.Series(c[top]).value_counts()
        Ztr, Zte, Rtr, Rte = pca_blocks(D, tr, te, a.n_pca)
        ste = pd.Series(Gate("full").fit(Ztr, Rtr).score(Zte, Rte)).groupby(g[te]).median()
        cell_med = pd.Series(s).groupby(c).median()
        print(f"\n=== {name}: {len(np.unique(g[tr]))} training cells, {len(s)} held-out windows")
        print(f"  q (method) = {q:.1f} | held-out scores: median {np.median(s):.1f}, 90 % {np.quantile(s, .9):.1f}, "
              f"95 % {np.quantile(s, .95):.1f}, 99 % {np.quantile(s, .99):.1f}, max {s.max():.1f}")
        print(f"  top 1 % of held-out windows ({top.sum()}) come from {len(own)} cells; the 3 largest own "
              f"{own.head(3).sum() / top.sum():.0%}: {', '.join(f'{k} ({v})' for k, v in own.head(3).items())}")
        print(f"  held-out cells, median score per cell: 99th percentile over cells {cell_med.quantile(.99):.1f}")
        print(f"  test cells: median score {ste.median():.1f} (min {ste.min():.1f}, max {ste.max():.1f}); "
              f"share with median score > q: {(ste > q).mean():.0%}")


if __name__ == "__main__":
    main()
