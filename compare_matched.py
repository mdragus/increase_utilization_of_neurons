"""
Compare runs at EQUAL performance on the new task: how much of the old task does each run keep?

For every run it reads log.jsonl, finds the first point where the new task's perplexity reaches
the target (interpolating between evals), and reports the old task's perplexity at that point.
The default target is the worst final new-task perplexity among the runs, so every run reaches it.

  python compare_matched.py out/exp3_protection/*/ --old english_wiki --new spanish
  python compare_matched.py out/exp3_protection/*/ --target 15
"""

import argparse
import json
import math
import os

p = argparse.ArgumentParser()
p.add_argument("runs", nargs="+", help="run directories (each with a log.jsonl)")
p.add_argument("--old", default="english_wiki", help="task that should not be forgotten")
p.add_argument("--new", default="spanish", help="task being learned")
p.add_argument("--target", type=float, default=None, help="new-task perplexity to compare at")
args = p.parse_args()

curves = {}
for d in args.runs:
    path = os.path.join(d, "log.jsonl")
    if not os.path.exists(path):
        continue
    pts = []
    for line in open(path):
        r = json.loads(line)
        e = r["eval"]
        if args.old in e and args.new in e:
            pts.append((r["iter"], e[args.new]["ppl"], e[args.old]["ppl"]))
    if pts:
        curves[os.path.normpath(d)] = pts

# label runs by their folder name, plus the parent folder when two runs share a name
base = {k: os.path.basename(k) for k in curves}
dupes = {v for v in base.values() if list(base.values()).count(v) > 1}
curves = {(os.path.join(os.path.basename(os.path.dirname(k)), base[k]) if base[k] in dupes else base[k]): v
          for k, v in curves.items()}

if not curves:
    raise SystemExit("no runs with logs found")
target = args.target or max(pts[-1][1] for pts in curves.values())
print(f"target {args.new} perplexity: {target:.2f}\n")
width = max(40, max(map(len, curves)))
print(f"{'run':<{width}} {'step':>7} {args.old + ' ppl':>18} {'final ' + args.new:>14} {'final ' + args.old:>18}")
rows = []
for name, pts in curves.items():
    if pts[0][1] <= target:
        rows.append((name, (pts[0][0], pts[0][2]), pts[-1]))
        continue
    hit = None
    for (i0, n0, o0), (i1, n1, o1) in zip(pts, pts[1:]):
        if n1 <= target <= n0:
            # interpolate in log-perplexity between the two evals around the crossing
            t = 0.0 if n0 == n1 else (math.log(n0) - math.log(target)) / (math.log(n0) - math.log(n1))
            hit = (i0 + t * (i1 - i0), math.exp(math.log(o0) + t * (math.log(o1) - math.log(o0))))
            break
    rows.append((name, hit, pts[-1]))
rows.sort(key=lambda r: r[1][1] if r[1] else float("inf"))
for name, hit, last in rows:
    step, old = (f"{hit[0]:.0f}", f"{hit[1]:.1f}") if hit else ("never", "-")
    print(f"{name:<{width}} {step:>7} {old:>18} {last[1]:>14.2f} {last[2]:>18.1f}")
if any(hit and hit[0] == 0 for _, hit, _ in rows):
    print("At least one run already met the target before training. Use a lower --target to measure learning.")
print(f"\nlower '{args.old} ppl' = less forgetting for the same amount of {args.new} learned")
