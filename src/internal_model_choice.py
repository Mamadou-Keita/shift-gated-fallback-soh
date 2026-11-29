#!/usr/bin/env python3
"""
Additive temperature term or amplitude x temperature interactions? The choice redone WITHOUT any test cell.

The paper's fallback is ridge(SOH ~ dQ/Q_nom + T) (model M1, additive). Ordinary grouped cross-validation
on the training cells prefers interactions (M2p: SOH ~ X + T + X*T, interaction block penalised separately),
which then extrapolate badly in temperature. This script asks whether a validation that SIMULATES
temperature extrapolation, run on the training cells of each outer split only, would have chosen the
additive form by itself:

  inner leave-one-temperature-out (LOTO): for every training temperature t, fit on the training cells at the
  other temperatures, evaluate on the training cells at t (MAE per cell, then mean over cells); the LOTO
  score of a model is the mean over the held-out temperatures (the worst one is also reported).

This needs >= 3 temperatures among the training cells (with 2, the held-out fold leaves one temperature
and T is not identifiable). On Tongji this is the case for the in-domain ('cell') and unseen-chemistry
('chem') protocols; outer splits with fewer training temperatures are reported as not testable.

For comparison only, the script also reports (i) the model chosen by plain grouped 4-fold CV on the
training cells and (ii) each model's error on the outer test cells. The test error is NOT used for any
choice; it only shows whether the inner choice would have been the right one.

  python internal_model_choice.py --npz $R/benchT_Tongji/samples.npz --include-regex '^Tongji[12]' \
      --temp-regex 'CY(\\d+)-' --chem-regex '^(Tongji\\d)' --protocols cell chem temp chemtemp \
      --out $R/internal_choice

Outputs: internal_choice_splits.csv (one row per outer split x feature set), printed summary.
"""
import argparse
import os

import numpy as np
import pandas as pd

from cond_models import cell_mae, design, features, fit_ridge, fit_ridge_m2p, load, splits

ALPHAS = np.logspace(-3, 4, 15)


def tstats(T, idx):
    t = T[idx]
    return (t.mean(), 1.0) if len(set(t)) < 2 else (t.mean(), t.std() + 1e-9)


def fit_predict(model, D, fs, a, b, args):
    """Fit `model` on rows a, predict rows b; features, T scaling and penalties fitted on a only."""
    y, g, T = D["soh"], D["groups"], D["T"]
    Xa, Xb = features(fs, D, a, b, args.n_pca)
    mu, sd = tstats(T, a)
    if model == "M1":
        m, _ = fit_ridge(design(Xa, T[a], "M1", mu, sd), y[a], g[a], ALPHAS)
        return m.predict(design(Xb, T[b], "M1", mu, sd))
    m, _, mult = fit_ridge_m2p(Xa, T[a], y[a], g[a], ALPHAS, args.inter_mults, mu, sd)
    return m.predict(design(Xb, T[b], "M2", mu, sd, 1 / np.sqrt(mult)))


def grouped_cv_error(model, D, fs, tr, args):
    """Plain grouped 4-fold CV on the training cells (what ordinary model selection would use)."""
    from sklearn.model_selection import GroupKFold
    g = D["groups"][tr]
    errs = []
    for i, j in GroupKFold(n_splits=min(4, len(np.unique(g)))).split(tr, tr, g):
        p = fit_predict(model, D, fs, tr[i], tr[j], args)
        errs.append(cell_mae(p - D["soh"][tr[j]], g[j]).mean())
    return float(np.mean(errs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--include-regex", default=None)
    ap.add_argument("--temp-regex", required=True)
    ap.add_argument("--chem-regex", default=None)
    ap.add_argument("--protocols", nargs="+", default=["cell", "chem", "temp", "chemtemp"])
    ap.add_argument("--feature-sets", nargs="+", default=["dQ", "dQ+shape+ic"],
                    help="dQ = the paper's fallback; dQ+shape+ic = amplitude and shape")
    ap.add_argument("--n-pca", type=int, default=8)
    ap.add_argument("--inter-mults", type=float, nargs="+", default=[1, 10, 100, 1e3, 1e4, 1e6])
    ap.add_argument("--out", default="internal_choice_out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    D = load(args)
    y, g, T = D["soh"], D["groups"], D["T"]
    rows = []
    for proto in args.protocols:
        for name, tr, te in splits(D, proto):
            temps = sorted(set(T[tr]))
            for fs in args.feature_sets:
                r = dict(protocol=proto, split=name, features=fs, train_temps=" ".join(f"{t:g}" for t in temps))
                for model in ("M1", "M2p"):
                    p = fit_predict(model, D, fs, tr, te, args)
                    r[f"test_{model}"] = cell_mae(p - y[te], g[te]).mean()  # reported, never used to choose
                    r[f"gcv_{model}"] = grouped_cv_error(model, D, fs, tr, args)
                    if len(temps) >= 3:
                        loto = []
                        for t in temps:
                            a, b = tr[T[tr] != t], tr[T[tr] == t]
                            pb = fit_predict(model, D, fs, a, b, args)
                            loto.append(cell_mae(pb - y[b], g[b]).mean())
                        r[f"loto_{model}"], r[f"loto_worst_{model}"] = float(np.mean(loto)), float(np.max(loto))
                r["choice_gcv"] = "M1" if r["gcv_M1"] <= r["gcv_M2p"] else "M2p"
                r["choice_loto"] = ("M1" if r["loto_M1"] <= r["loto_M2p"] else "M2p") if "loto_M1" in r else "not testable"
                r["better_on_test"] = "M1" if r["test_M1"] <= r["test_M2p"] else "M2p"
                rows.append(r)
                print(f"  {proto:8s} {name:32s} {fs}: grouped-CV -> {r['choice_gcv']}, LOTO -> {r['choice_loto']}, "
                      f"test: M1 {r['test_M1']:.2f} / M2p {r['test_M2p']:.2f}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(args.out, "internal_choice_splits.csv"), index=False)
    print("\n=== Summary (choices use training cells only; test columns are for information) ===")
    for (proto, fs), sub in R.groupby(["protocol", "features"]):
        tst = sub[sub.choice_loto != "not testable"]
        print(f"{proto:8s} {fs:12s} splits {len(sub):2d} | grouped CV picks M1 in {int((sub.choice_gcv == 'M1').sum())}"
              f" | LOTO testable {len(tst)}, picks M1 in {int((tst.choice_loto == 'M1').sum())}"
              f" | M1 better on test in {int((sub.better_on_test == 'M1').sum())}"
              f" | mean test MAE M1 {sub.test_M1.mean():.2f}, M2p {sub.test_M2p.mean():.2f}")
    print(f"\nFiles in {args.out}/")


if __name__ == "__main__":
    main()
