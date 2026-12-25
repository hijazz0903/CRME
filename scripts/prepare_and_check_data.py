"""Check primary dataset basics and optionally prepare the separate GDELT_500 dataset.

The five primary benchmarks are verified with scripts/check_cloud_readiness.py.
This utility's conversion path creates optional GDELT_500 files under data/GDELT/.
Existing output files are never replaced unless --overwrite is explicitly supplied.
"""
import os
import sys
import argparse
from pathlib import Path
from collections import Counter
from datetime import datetime

REPO_ROOT = Path(__file__).resolve().parents[1]

def check_standard(ds):
    stat = open(f"data/{ds}/stat.txt").read().strip().split()
    num_e, num_r = int(stat[0]), int(stat[1])
    splits = {}
    all_ts = set()
    for sp in ["train", "valid", "test"]:
        rows = []
        with open(f"data/{ds}/{sp}.txt") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                s, r, o, t = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
                rows.append((s, r, o, t))
                all_ts.add(t)
        ts_list = sorted({x[3] for x in rows})
        splits[sp] = (len(rows), ts_list[0], ts_list[-1], len(ts_list))
    sorted_ts = sorted(all_ts)
    diffs = sorted(set(sorted_ts[i+1] - sorted_ts[i] for i in range(len(sorted_ts)-1)))
    print(f"=== {ds} ===")
    print(f"  stat.txt: E={num_e}, R={num_r}, total_unique_ts={len(all_ts)}, ts_diffs={diffs[:10]}")
    for sp, (cnt, tmin, tmax, nts) in splits.items():
        print(f"  {sp:5s}: count={cnt:,}, ts=[{tmin}..{tmax}] ({nts} unique)")

def check_and_prepare_gdelt(overwrite=False):
    print("=== GDELT (raw from de-simple) ===")
    all_rows = []
    dates = set()
    ents = set()
    rels = set()
    for sp in ["raw_train", "raw_valid", "raw_test"]:
        cnt = 0
        with open(f"data/GDELT/{sp}.txt") as f:
            for line in f:
                parts = line.strip().split()
                if not parts:
                    continue
                s, r, o, d = int(parts[0]), int(parts[1]), int(parts[2]), parts[3]
                all_rows.append((s, r, o, d))
                dates.add(d)
                ents.add(s); ents.add(o)
                rels.add(r)
                cnt += 1
        print(f"  {sp}: {cnt:,}")
    sorted_dates = sorted(dates)
    date2id = {d: i for i, d in enumerate(sorted_dates)}
    print(f"  Total: {len(all_rows):,}, E={len(ents)} (max {max(ents)}), R={len(rels)} (max {max(rels)}), dates={len(sorted_dates)} ({sorted_dates[0]} to {sorted_dates[-1]})")

    # Sort chronologically for extrapolation (80% / 10% / 10%)
    all_rows_int = [(s, r, o, date2id[d]) for (s, r, o, d) in all_rows]
    all_rows_int.sort(key=lambda x: x[3])
    n = len(all_rows_int)
    n_test = 341961
    n_valid = 341961
    n_train = n - n_valid - n_test
    train_rows = all_rows_int[:n_train]
    valid_rows = all_rows_int[n_train:n_train+n_valid]
    test_rows = all_rows_int[n_train+n_valid:]
    print(f"  Chronological 80/10/10 split:")
    print(f"    train: {len(train_rows):,}, ts=[{train_rows[0][3]}..{train_rows[-1][3]}]")
    print(f"    valid: {len(valid_rows):,}, ts=[{valid_rows[0][3]}..{valid_rows[-1][3]}]")
    print(f"    test : {len(test_rows):,}, ts=[{test_rows[0][3]}..{test_rows[-1][3]}]")

    # Also check deduplication per timestamp
    unique_all = set(all_rows_int)
    print(f"  Unique (s,r,o,t) quadruples: {len(unique_all):,} (duplicates: {len(all_rows_int) - len(unique_all):,})")

    # This is the optional GDELT_500 conversion target, separate from the primary GDELT_REGCN.
    output_paths = [REPO_ROOT / "data/GDELT" / name for name in ("train.txt", "valid.txt", "test.txt", "stat.txt")]
    existing = [str(path) for path in output_paths if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Refusing to overwrite existing optional GDELT_500 outputs. Re-run with --overwrite "
            "only if replacing data/GDELT is intended. Existing files: " + ", ".join(existing)
        )

    # Save chronological train/valid/test and stat.txt
    with open(REPO_ROOT / "data/GDELT/stat.txt", "w", encoding="utf-8") as f:
        f.write(f"{max(ents)+1}\t{max(rels)+1}\t{len(sorted_dates)}\n")
    for sp, rows in [("train", train_rows), ("valid", valid_rows), ("test", test_rows)]:
        with open(REPO_ROOT / "data/GDELT" / f"{sp}.txt", "w", encoding="utf-8") as f:
            for s, r, o, t in rows:
                f.write(f"{s}\t{r}\t{o}\t{t}\n")
    print("  Saved chronological GDELT splits to data/GDELT/{train,valid,test}.txt and stat.txt")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing existing optional data/GDELT GDELT_500 files")
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    for ds in ["ICEWS14", "ICEWS18", "YAGO", "WIKI"]:
        check_standard(ds)
    print("For exact hashes and all five primary benchmark checks, run scripts/check_cloud_readiness.py.")
    check_and_prepare_gdelt(overwrite=args.overwrite)
