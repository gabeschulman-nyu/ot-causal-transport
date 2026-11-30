"""Compare a fresh run with committed results, row by row.

Rows are matched on their label columns (every column that is not floating point, plus any named with --keys), and
every other floating-point column except run times (`sec` and `*_sec`) is compared. Committed rows with no fresh
counterpart are ignored, so one task of an array can be checked against the full committed table. Exits 1 if a fresh
row has no committed match or a value differs beyond the tolerance.

    uv run python scripts/check_reproduction.py /tmp/check/rows_base_000.csv results/acs_cic/runs.csv.gz \\
        --rows "method != 'entropic map within cells'"
"""
import argparse
import sys

import numpy as np
import pandas as pd


def compare(fresh, committed, keys=(), rtol=1e-6, atol=1e-8):
    """One row per compared column: rows matched, rows beyond tolerance, largest absolute difference."""
    shared = [c for c in fresh.columns if c in committed.columns and not (c == "sec" or c.endswith("_sec"))]
    floats = [c for c in shared if pd.api.types.is_float_dtype(fresh[c]) and c not in keys]
    on = [c for c in shared if c not in floats]
    if committed.duplicated(on).any():
        raise ValueError(f"label columns {on} do not identify committed rows; name more with --keys")
    m = fresh[shared].merge(committed[shared], on=on, how="left", suffixes=("", "_ref"), indicator=True)
    unmatched = int((m._merge != "both").sum())
    m = m[m._merge == "both"]
    rows = []
    for c in floats:
        a, b = m[c].to_numpy(float), m[c + "_ref"].to_numpy(float)
        same = np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
        diff = np.abs(a - b)
        rows.append(dict(column=c, matched=len(m), beyond_tolerance=int((~same).sum()),
                         max_abs_diff=float(np.nanmax(diff)) if np.isfinite(diff).any() else 0.0))
    return pd.DataFrame(rows), unmatched


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fresh")
    ap.add_argument("committed")
    ap.add_argument("--keys", nargs="*", default=[], help="floating-point columns that label rows")
    ap.add_argument("--rows", help="pandas query selecting the fresh rows to compare")
    ap.add_argument("--rtol", type=float, default=1e-6)
    ap.add_argument("--atol", type=float, default=1e-8)
    args = ap.parse_args()
    fresh, committed = pd.read_csv(args.fresh), pd.read_csv(args.committed)
    if args.rows:
        fresh = fresh.query(args.rows)
    table, unmatched = compare(fresh, committed, args.keys, args.rtol, args.atol)
    print(table.to_string(index=False))
    ok = unmatched == 0 and table.beyond_tolerance.sum() == 0
    print(f"{len(fresh)} fresh rows, {unmatched} without a committed match: {'reproduced' if ok else 'DIFFERS'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
