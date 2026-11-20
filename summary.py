"""Print a results table for run_experiment.sh:  python summary.py --out out/exp --a english --b code"""

import argparse
import glob
import json
import os

p = argparse.ArgumentParser()
p.add_argument("--out", default="out/exp")
p.add_argument("--a", default="english")
p.add_argument("--b", default="code")
args = p.parse_args()

rows = []
for path in sorted(glob.glob(os.path.join(args.out, "*", "final.json"))):
    name = os.path.basename(os.path.dirname(path))
    r = json.load(open(path))
    # mean old-neuron gradient share over the run, averaged over layers
    shares = []
    log = os.path.join(os.path.dirname(path), "log.jsonl")
    for line in open(log):
        s = json.loads(line).get("old_grad_share")
        if s:
            shares.append(sum(s) / len(s))
    rows.append((name, r, sum(shares) / len(shares) if shares else None))

print(f"\n{'run':<24} {'trained on':<10} {'steps':>6} {'hit L*':>6} "
      f"{args.a + ' ppl':>16} {'change':>8} {args.b + ' ppl':>16} {'old-neuron grad':>16}")
print(f"{'':<24} {'':<10} {'':>6} {'':>6} {'before -> after':>16} {'':>8} {'before -> after':>16} {'share':>16}")
for name, r, share in rows:
    a0, a1 = r["start"][args.a]["ppl"], r["final"][args.a]["ppl"]
    b0, b1 = r["start"][args.b]["ppl"], r["final"][args.b]["ppl"]
    hit = "-" if r["stop_at_loss"] is None else ("yes" if r["reached_target"] else "NO")
    print(f"{name:<24} {r['train_data']:<10} {r['iters']:>6} {hit:>6} "
          f"{a0:>7.2f} -> {a1:<6.2f} {100 * (a1 / a0 - 1):>+7.1f}% {b0:>7.2f} -> {b1:<6.2f} "
          f"{'' if share is None else f'{share:.2f}':>16}")
print("\n'change' = how much the first task's perplexity rose (lower is better). "
      "'old-neuron grad share' = fraction of the gradient that went into neurons used by earlier phases.")
