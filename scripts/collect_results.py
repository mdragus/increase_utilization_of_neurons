"""Gather the 130M English-to-Spanish series without loading models or training data.

Collect existing exp1, exp3 and exp5 baselines, covariance runs, original block
schedules and the reruns with continuous moments. Keep raw logs and diagnostics
separate from matched results. Pass --home and --mounted to override RunPod paths.
"""
import argparse
import csv
import json
import math
from pathlib import Path
import zipfile

TARGETS = (12, 12.5, 17)


def crossing(points, target):
    """First crossing, interpolated in log perplexity as in compare_matched.py."""
    if points[0][1] <= target:
        return "already met", points[0][0], points[0][2]
    for (i, s, e), (j, t, f) in zip(points, points[1:]):
        if t <= target < s:
            a = math.log(target / s) / math.log(t / s)
            return "reached", i + a * (j - i), math.exp(math.log(e) + a * math.log(f / e))
    return "never", None, None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--home", type=Path, default=Path.home())
    p.add_argument("--mounted", type=Path, default=Path("/workspace/out"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--diagnostics", type=Path)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    roots = [a.mounted / f"m130_exp{i}" for i in (1, 3, 5)]
    roots += [a.home / f"{k}-runs" for k in ("cov", "block", "moments")]
    expected = dict(zip((r.name for r in roots), (3, 4, 12, 9, 4, 3)))
    summary, curves, matches, files, issues = [], [], [], [], []
    for root in roots:
        complete = 0
        for path in sorted(root.rglob("log.jsonl")):
            d = path.parent
            key = f"{root.name}/{d.name}"
            raw = Path("raw") / root.name / d.relative_to(root)
            final = d / "final.json"
            files.append((path, raw / path.name))
            if final.exists():
                files.append((final, raw / final.name))
            try:
                meta = json.loads(final.read_text()) if final.exists() else {}
                args = meta.get("args", {})
                data = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                if not data:
                    raise ValueError("empty log")
                points = []
                for r in data:
                    ev = r["eval"]
                    en, es = (ev.get(lang, {}).get("ppl") for lang in ("english_wiki", "spanish"))
                    curves.append([key, r["iter"], en, es, json.dumps(r.get("block_updates")),
                                   json.dumps(r.get("block_moment_updates"))])
                    if en is not None and es is not None:
                        points.append((r["iter"], es, en))
                status = "complete"
                if ".interrupted-" in d.name or not meta or (root in roots[3:] and not (d / "complete").exists()):
                    status = "incomplete"
                elif not points or not all(math.isfinite(v) and v > 0 for _, s, e in points for v in (s, e)):
                    status = "invalid or missing metrics"
                elif any(b[0] <= c[0] for c, b in zip(points, points[1:])):
                    status = "nonmonotone steps"
                elif meta.get("iters", points[-1][0]) != points[-1][0]:
                    status = "log and final step differ"
                if status != "complete":
                    issues.append(f"{key} — {status}")
                else:
                    complete += 1
                task = meta.get("train_data", data[0].get("train_data", args.get("data")))
                if status == "complete" and task == "spanish":
                    for target in TARGETS:
                        matches.append([key, target, *crossing(points, target)])
                batch = args.get("batch_size")
                replay = max(1, round(batch * args["replay_frac"])) / batch if args.get("replay_data") and batch else 0
                first, last = (points[0], points[-1]) if points else ((None,)*3, (None,)*3)
                summary.append([key, status, task, first[2], first[1], last[0], last[2], last[1],
                                min((x[1] for x in points), default=None), replay, args.get("seed"),
                                args.get("lr"), batch, args.get("grad_accum"), str(raw)])
            except (ValueError, KeyError, TypeError, IndexError) as exc:
                issues.append(f"{key} — {exc}")
        print(f"{root.name}: {complete}/{expected[root.name]} completed")
        if complete != expected[root.name]:
            issues.append(f"{root.name} — expected {expected[root.name]} completed runs, found {complete}")
        if root in roots[3:]:
            for pattern in ("*.log", "*.sh", "*.txt", "**/probe.json"):
                for path in root.glob(pattern):
                    files.append((path, Path("support") / root.name / path.relative_to(root)))
    if a.diagnostics:
        for name in ("reference.log", "fresh.log", "test.py", "moments.py"):
            path = a.diagnostics / name
            if path.is_file():
                files.append((path, Path("diagnostics") / name))
            else:
                issues.append(f"Missing diagnostic {name}")
    def table(name, fields, rows):
        with (a.out / name).open("w", newline="") as out:
            writer = csv.writer(out)
            writer.writerow(fields.split())
            writer.writerows(rows)
    table("runs.csv", "run status training_data initial_en initial_es last_step last_en last_es best_es replay_share seed peak_lr batch_size grad_accum raw_folder", summary)
    table("curves.csv", "run step english_ppl spanish_ppl block_updates block_moment_updates", curves)
    table("matched.csv", "run spanish_target status estimated_step english_ppl", sorted(matches, key=lambda x: (x[1], x[-1] or math.inf)))
    (a.out / "checks.txt").write_text("\n".join(issues or ["All expected run counts and metric checks passed."]) + "\n")
    (a.out / "README.md").write_text("""# English retention during Spanish fine-tuning

Start with checks.txt for missing or incomplete results. runs.csv gives endpoint scores,
curves.csv contains validation checkpoints, and matched.csv compares English at the
first crossing of Spanish perplexity 12, 12.5 or 17. Lower is better. The crossing
uses linear interpolation in log perplexity between evaluations. A missed target is
reported as never. Compare steps and final Spanish ability alongside retention.

The English pretraining run is excluded from matched results. exp1, exp3 and exp5
are historical baselines. Check raw final.json settings before pooling them.
The replay share reflects rounding to whole batch rows. Raw logs include per-layer
selectivity and gradient shares. The block schedules keep embeddings, head and
final norm fixed. Original runs pause inactive AdamW state. The moments reruns
keep state current but set the inactive learning rate to zero. Their gradient
importance includes inactive gradients. The short diagnostic probes report
training loss only. They do not establish retention. Single-seed differences
should be treated as exploratory.

Covariance revision 91d01b7, original blocks c976dcc, continuous moments 46ae16c.
The bundle excludes model weights and corpus files.
""")
    archive = a.out / "forgetting-results.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name in ("runs.csv", "curves.csv", "matched.csv", "checks.txt", "README.md"):
            z.write(a.out / name, name)
        for file, name in files:
            z.write(file, str(name))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise RuntimeError("archive integrity check failed")
    print(archive, len(summary), "runs,", len(issues), "checks to review")


if __name__ == "__main__":
    main()
