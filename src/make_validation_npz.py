#!/usr/bin/env python3
"""
Frozen-method validation (docs/VALIDATION_PROTOCOL.md): build the samples.npz files of the validation
from windows extracted by identifiability_test.py, WITHOUT changing any value. Only the cell names change:
each name gets a dataset prefix and the chamber temperature, so that the unchanged pipeline can read them
with --temp-regex '_T(\\d+)_' and --chem-regex '^(MICH|STAN)_'.

  STAN_T30_<cell>   Stanford_2 cells (all cycled at 30 °C, BatteryLife README)
  MICH_T<T>_<cell>  MICH cells, T read from the original name ('_25C_' or '_45C_')

  python make_validation_npz.py --out V1.npz STAN=stan_own/samples.npz
  python make_validation_npz.py --out V3.npz MICH=mich_common/samples.npz STAN=stan_common/samples.npz

All inputs must share the same voltage grid (same --v-low, --v-high, --n-points); the script stops otherwise.
"""
import argparse
import re
import sys

import numpy as np

STAN_T = 30.0
MICH_RX = re.compile(r"_(\d+)C_0")


def rename(prefix, groups):
    out = []
    for g in groups:
        if prefix == "STAN":
            t = STAN_T
        elif prefix == "MICH":
            m = MICH_RX.search(g)
            if not m:
                sys.exit(f"no temperature in MICH cell name: {g}")
            t = float(m.group(1))
        else:
            sys.exit(f"unknown prefix {prefix} (STAN or MICH)")
        out.append(f"{prefix}_T{t:g}_{g}")
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="PREFIX=path/samples.npz")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    parts, grid = [], None
    for it in args.inputs:
        prefix, path = it.split("=", 1)
        D = {k: v for k, v in np.load(path, allow_pickle=False).items()}
        n = len(D["groups"])
        if grid is None:
            grid = D["v_grid"]
        elif D["v_grid"].shape != grid.shape or not np.allclose(D["v_grid"], grid, atol=1e-9):
            sys.exit(f"{path}: voltage grid differs from the first input ({D['v_grid'][[0, -1]]} vs {grid[[0, -1]]})")
        D["groups"] = rename(prefix, D["groups"].astype(str))
        print(f"  {prefix}: {n} windows, {len(set(D['groups']))} cells, grid {grid[0]:.3f}-{grid[-1]:.3f} V, "
              f"Q_nom {sorted(set(np.round(D['qnom'], 3)))} Ah")
        parts.append(D)
    keys = [k for k in parts[0] if k != "v_grid"]
    for D in parts[1:]:
        if set(k for k in D if k != "v_grid") != set(keys):
            sys.exit("inputs do not have the same fields")
    out = {k: np.concatenate([D[k] for D in parts]) for k in keys}
    width = max(len(s) for s in out["groups"])
    out["groups"] = out["groups"].astype(f"<U{width}")
    for k in ("protocol",):
        if k in out:
            out[k] = out[k].astype(str)
    out["v_grid"] = grid
    if len(set(out["groups"])) != sum(len(set(D["groups"])) for D in parts):
        sys.exit("duplicate cell names after renaming")
    np.savez_compressed(args.out, **out)
    print(f"-> {args.out}: {len(out['groups'])} windows, {len(set(out['groups']))} cells")


if __name__ == "__main__":
    main()
