#!/usr/bin/env python3
"""
Frozen-method validation (docs/VALIDATION_PROTOCOL.md): build the samples.npz files of the validation
from windows extracted by identifiability_test.py, WITHOUT changing any value. Only the cell names change:
each name gets a dataset prefix and the chamber temperature, so that the unchanged pipeline can read them
with --temp-regex '_T(\\d+)_' and --chem-regex '^(MICH|STAN)_'.

  STAN_T30_<cell>   Stanford_2 cells (all cycled at 30 °C, BatteryLife README)
  MICH_T<T>_<cell>  MICH cells, T read from the original name ('_25C_' or '_45C_')
  TJ_T<T>_<cell>    Tongji cells, T read from the original name ('CY25-', 'CY35-', 'CY45-')
  CALCE_T25_<cell>  CALCE cells (all cycled at 25 °C, BatteryLife README)
  ULPUR_T23_<cell>  UL_PUR cells (all cycled at 23 °C, BatteryLife README)

Validation W1/W2 (docs/VALIDATION_PROTOCOL_W.md), Tongji NCA + NCM only, as in the paper:
  python make_validation_npz.py --out W1.npz --keep TJ=^Tongji[12] TJ=tj_w1/samples.npz CALCE=calce/samples.npz

  python make_validation_npz.py --out V1.npz STAN=stan_own/samples.npz
  python make_validation_npz.py --out V3.npz MICH=mich_common/samples.npz STAN=stan_common/samples.npz

All inputs must share the same voltage grid (same --v-low, --v-high, --n-points); the script stops otherwise.
"""
import argparse
import re
import sys

import numpy as np

FIXED_T = {"STAN": 30.0, "CALCE": 25.0, "ULPUR": 23.0}
NAME_RX = {"MICH": re.compile(r"_(\d+)C_0"), "TJ": re.compile(r"CY(\d+)-")}


def rename(prefix, groups):
    out = []
    for g in groups:
        if prefix in FIXED_T:
            t = FIXED_T[prefix]
        elif prefix in NAME_RX:
            m = NAME_RX[prefix].search(g)
            if not m:
                sys.exit(f"no temperature in {prefix} cell name: {g}")
            t = float(m.group(1))
        else:
            sys.exit(f"unknown prefix {prefix} ({', '.join(list(FIXED_T) + list(NAME_RX))})")
        out.append(f"{prefix}_T{t:g}_{g}")
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="PREFIX=path/samples.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep", action="append", default=[], metavar="PREFIX=REGEX",
                    help="keep only the cells of PREFIX whose ORIGINAL name matches REGEX (e.g. TJ=^Tongji[12])")
    args = ap.parse_args()
    keep = dict(k.split("=", 1) for k in args.keep)
    parts, grid = [], None
    for it in args.inputs:
        prefix, path = it.split("=", 1)
        D = {k: v for k, v in np.load(path, allow_pickle=False).items()}
        if prefix in keep:
            rx = re.compile(keep[prefix])
            m = np.array([bool(rx.search(c)) for c in D["groups"].astype(str)])
            if not m.any():
                sys.exit(f"--keep {prefix}={keep[prefix]}: no cell matches")
            n0 = len(m)
            D = {k: (v[m] if k != "v_grid" and np.ndim(v) and len(v) == n0 else v) for k, v in D.items()}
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
