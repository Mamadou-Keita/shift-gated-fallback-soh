#!/usr/bin/env python3
"""
Reproducibility check: compare two results.csv written by gated_wrapper.py (an original run and a re-run
into another folder) and report the largest difference in MAE per method, protocol and split.

  python compare_results.py $R/dr/Tongji_s0 $R/verify/Tongji_s0 [--tol 1e-6]

Exit code 0 if every MAE matches within --tol, 1 otherwise (listing the rows that differ).
Methods present in only one of the two files are listed but do not count as a mismatch.
"""
import argparse
import os
import sys

import pandas as pd


def read(d):
    f = d if d.endswith(".csv") else os.path.join(d, "results.csv")
    if not os.path.exists(f):
        sys.exit(f"missing: {f}")
    return pd.read_csv(f).set_index(["protocol", "split", "method"]).MAE_cell


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("old")
    ap.add_argument("new")
    ap.add_argument("--tol", type=float, default=1e-6, help="SOH points")
    args = ap.parse_args()
    a, b = read(args.old), read(args.new)
    common = a.index.intersection(b.index)
    only_a, only_b = a.index.difference(b.index), b.index.difference(a.index)
    d = (a[common] - b[common]).abs()
    bad = d[d > args.tol]
    print(f"{args.old}  vs  {args.new}")
    print(f"  rows compared: {len(common)} | max |diff| = {d.max():.3g} points | rows above tol {args.tol:g}: {len(bad)}")
    if len(only_a) or len(only_b):
        print(f"  rows only in old: {len(only_a)} | only in new: {len(only_b)}")
        for m in sorted({i[2] for i in only_a})[:10]:
            print(f"    old only: {m}")
        for m in sorted({i[2] for i in only_b})[:10]:
            print(f"    new only: {m}")
    if len(bad):
        print(bad.sort_values(ascending=False).head(20).to_string())
        sys.exit(1)
    print("  OK: identical within tolerance")


if __name__ == "__main__":
    main()
