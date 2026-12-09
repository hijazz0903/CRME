import argparse
import os
import json
import subprocess
import sys


def run_cmd(cmd):
    print(f"\n>>> Running: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main():
    p = argparse.ArgumentParser(description="Reproduce CRME benchmarks across all 4 TKG datasets")
    p.add_argument("--out_dir", type=str, default="runs/repro", help="Output directory for JSON metrics (preserves tracked results/ by default)")
    p.add_argument("--ckpt_dir", type=str, default="checkpoints/repro", help="Output directory for trained checkpoints")
    p.add_argument("--data_dir", type=str, default="", help="Optional dataset root directory")
    p.add_argument("--cache_dir", type=str, default="cache", help="Cache directory")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.ckpt_dir, exist_ok=True)
    py = sys.executable
    common_io = ["--cache_dir", args.cache_dir] + (["--data_dir", args.data_dir] if args.data_dir else [])

    runs = [
        (
            "ICEWS14",
            os.path.join(args.out_dir, "crme_icews14.json"),
            [
                py, "-B", "train.py", "--dataset", "ICEWS14", "--query_dir", "forward",
                "--rel_path_cap", "0", "--epochs", "35", "--patience", "8", "--eval_filtered",
                "--save_json", os.path.join(args.out_dir, "crme_icews14.json"),
                "--save_ckpt", os.path.join(args.ckpt_dir, "crme_icews14.pt"),
            ] + common_io,
        ),
        (
            "YAGO",
            os.path.join(args.out_dir, "crme_yago.json"),
            [
                py, "-B", "train.py", "--dataset", "YAGO", "--query_dir", "forward",
                "--rel_path_cap", "40000", "--epochs", "25", "--patience", "7", "--eval_filtered",
                "--save_json", os.path.join(args.out_dir, "crme_yago.json"),
                "--save_ckpt", os.path.join(args.ckpt_dir, "crme_yago.pt"),
            ] + common_io,
        ),
        (
            "WIKI",
            os.path.join(args.out_dir, "crme_wiki.json"),
            [
                py, "-B", "train.py", "--dataset", "WIKI", "--query_dir", "forward",
                "--rel_path_cap", "80000", "--epochs", "20", "--patience", "6", "--num_workers", "12",
                "--eval_filtered",
                "--save_json", os.path.join(args.out_dir, "crme_wiki.json"),
                "--save_ckpt", os.path.join(args.ckpt_dir, "crme_wiki.pt"),
            ] + common_io,
        ),
        (
            "GDELT",
            os.path.join(args.out_dir, "crme_gdelt.json"),
            [
                py, "-B", "train.py", "--dataset", "GDELT", "--query_dir", "forward",
                "--rel_path_cap", "0", "--num_walks", "10", "--num_workers", "12",
                "--lr", "0.002", "--dropout", "0.0", "--neg_weight", "0.2",
                "--epochs", "12", "--patience", "4", "--eval_filtered",
                "--save_json", os.path.join(args.out_dir, "crme_gdelt.json"),
                "--save_ckpt", os.path.join(args.ckpt_dir, "crme_gdelt.pt"),
            ] + common_io,
        ),
    ]

    for _, _, cmd in runs:
        run_cmd(cmd)

    print("\n" + "=" * 100)
    print(f"CRME REPRODUCTION SUMMARY (saved to {args.out_dir}, seed=42, strict t' < t_q)")
    print("=" * 100)
    for ds, path, _ in runs:
        j = json.load(open(path))
        v, t = j["valid"], j["test"]
        fm = t.get("filtered_mrr", float("nan"))
        print(
            f"  {ds:7s} (ep={j['best_epoch']:2d}) | VAL={v['mrr']:.4f} | "
            f"RAW MRR={t['mrr']:.4f} H@1={t['hits1']:.4f} H@3={t['hits3']:.4f} H@10={t['hits10']:.4f} | "
            f"FILT MRR={fm:.4f}"
        )


if __name__ == "__main__":
    main()
