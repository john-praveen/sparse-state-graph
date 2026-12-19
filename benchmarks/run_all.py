"""Runs every C++ benchmark variant (each in its own process) and writes the results.

    python benchmarks/run_all.py --build-dir build

Steps:
  1. tune the order and discount on a validation split (never on the test text)
  2. run each engine variant and the plain n-gram baseline on train -> test
  3. save everything to benchmarks/results/cpp_results.json and print a markdown table

The PyTorch baseline is run separately (benchmarks/transformer_baseline.py) because it takes minutes.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, ".."))


def run(exe, *args):
    args = (*args, "--queries", "5000")
    process = subprocess.run([exe, *args], capture_output=True, text=True, cwd=ROOT)
    if process.returncode != 0:
        sys.exit(f"failed: {exe} {' '.join(args)}\n{process.stderr}")
    return json.loads(process.stdout.strip().splitlines()[-1])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", default="build")
    parser.add_argument("--data", default="data/tinyshakespeare.txt")
    parser.add_argument("--repeats", type=int, default=3, help="runs per variant; the median is reported")
    args = parser.parse_args()

    suffix = ".exe" if os.name == "nt" else ""
    exe = os.path.join(ROOT, args.build_dir, "ssg_report" + suffix)
    data = ["--data", args.data]
    snapshot = os.path.join(ROOT, args.build_dir, "report_snapshot.graph")

    results = {}

    for tokenizer in ("char", "word"):
        tune = run(exe, "--variant", "tune", "--tokenizer", tokenizer, *data)
        order, discount = str(tune["best_order"]), str(tune["best_discount"])
        naive_order = str(tune["naive_best_order"])
        print(f"[{tokenizer}] tuned on validation: engine order {order} discount {discount}, naive order {naive_order}")
        results[f"{tokenizer}_tuning"] = tune
        common = ["--tokenizer", tokenizer, *data]

        rows = {}

        def repeat(name, *extra):
            runs = [run(exe, *extra, *common) for _ in range(args.repeats)]
            # the median run by training speed; perplexity and memory do not vary
            runs.sort(key=lambda r: r["tokens_per_s"])
            rows[name] = runs[len(runs) // 2]
            rows[name]["all_tokens_per_s"] = [r["tokens_per_s"] for r in runs]
            print(f"  {name}: {rows[name]['tokens_per_s']:.0f} tokens/s, perplexity {rows[name]['perplexity']}")

        repeat("hashmap", "--variant", "hashmap", "--order", order, "--discount", discount, "--save-graph", snapshot)
        repeat("hybrid", "--variant", "hybrid", "--order", order, "--discount", discount)
        repeat("compact", "--variant", "compact", "--graph", snapshot, "--discount", discount)
        repeat("compact_no_index", "--variant", "compact", "--graph", snapshot, "--discount", discount, "--no-bucket-index")
        repeat("naive_best", "--variant", "naive", "--order", naive_order)
        if naive_order != order:
            repeat("naive_same_order", "--variant", "naive", "--order", order)
        results[tokenizer] = rows

    out = os.path.join(HERE, "results", "cpp_results.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print("wrote", out)

    for tokenizer in ("char", "word"):
        print(f"\n### {tokenizer}-level\n")
        print("| variant | order | train tok/s | query p50 (us) | query p99 (us) | RSS bytes/edge | formula bytes/edge | edges | perplexity |")
        print("|---|---|---|---|---|---|---|---|---|")
        for name, r in results[tokenizer].items():
            print(f"| {name} | {r['order']} | {r['tokens_per_s']:,.0f} | {r['p50_us']:.1f} | {r['p99_us']:.1f} | "
                  f"{r['rss_bytes_per_edge']:.1f} | {r['formula_bytes_per_edge']:.1f} | {r['edges']:,} | {r['perplexity']:.3f} |")


if __name__ == "__main__":
    main()
