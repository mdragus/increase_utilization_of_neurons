"""English to Spanish on one GPU. Inputs may all be read-only.

probe measures how much of plain AdamW survives each filter, without training a checkpoint.
baseline is plain AdamW. step filters individual updates, cumulative filters drift from English.
hard keeps only low-energy directions. attention applies the step filter to attention alone.
replay mixes English rows into training. ewc anchors each weight using English squared gradients.
Experiment 7 fixes the embeddings, output head and final norm. alternate updates even then odd
blocks, random_half samples half each step, reverse cycles from last to first, half_lr updates
every block with half the learning rate. By default every block updates its AdamW
moments each step, even when its weights stay fixed.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from activation_cov import fingerprint

BLOCK_RUNS = {
    "alternate": ("alternate", "update-even-then-odd-blocks"),
    "random_half": ("random_half", "update-random50pct-blocks"),
    "reverse": ("reverse", "update-one-block-last-to-first"),
    "half_lr": ("all_blocks", "update-all-blocks"),
}


def run(*cmd):
    subprocess.run([sys.executable, "-B", "-u", *map(str, cmd)], cwd=ROOT, check=True)


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True, help="English ckpt.pt")
    p.add_argument("--data_dir", type=Path, default=Path("/workspace/data"))
    p.add_argument("--out", type=Path, default=Path.home() / "cov-runs")
    p.add_argument("--device", default="cuda")
    p.add_argument("--runs", nargs="+", default=["probe"],
                   choices="probe baseline step cumulative hard attention replay ewc".split() + list(BLOCK_RUNS))
    p.add_argument("--skip_inactive_moments", action="store_true",
                   help="reproduce the original block schedules with paused AdamW moments")
    p.add_argument("--step", nargs="+", type=float, default=[.1, 1, 10, 100, 1000])
    p.add_argument("--cumulative", nargs="+", type=float, default=[1e-5, 1e-4, .001, .01])
    p.add_argument("--threshold", type=float, default=1e-5)
    p.add_argument("--raw", action="store_true")
    p.add_argument("--ewc", type=float, default=10)
    p.add_argument("--memory_batches", type=int, default=200)
    p.add_argument("--memory_batch_size", type=int, default=8)
    p.add_argument("--probe_steps", type=int, default=8)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum", type=int, default=2)
    p.add_argument("--n_layer", type=int, help="check checkpoint layer count")
    p.add_argument("--n_head", type=int, help="check checkpoint head count")
    p.add_argument("--n_embd", type=int, help="check checkpoint width")
    p.add_argument("--n", type=int, help="check checkpoint MLP size is 2*N, as in exp1")
    p.add_argument("--epochs", type=float, default=1)
    p.add_argument("--eval_iters", type=int, default=50)
    p.add_argument("--final_eval_iters", type=int, help="defaults to --eval_iters")
    p.add_argument("--eval_interval", type=int, default=250)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--metrics_only", action="store_true", help="skip Spanish checkpoints to save disk space")
    p.add_argument("--target", type=float, help="matched Spanish perplexity (default worst final)")
    a = p.parse_args()
    if a.skip_inactive_moments and not set(a.runs).issubset(BLOCK_RUNS):
        p.error("--skip_inactive_moments applies only to block runs")
    if a.final_eval_iters is None:
        a.final_eval_iters = a.eval_iters
    a.base, a.data_dir, a.out = a.base.resolve(), a.data_dir.resolve(), a.out.resolve()
    for path in [a.base] + [a.data_dir / corpus / file for corpus in ("english_wiki", "spanish")
                            for file in ("train.bin", "val.bin", "meta.json")]:
        if not path.is_file():
            p.error(f"missing input {path}. Set --base and --data_dir to the mounted paths.")
    if a.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable. Use a GPU PyTorch environment or specify --device cpu for testing.")
    if min(a.memory_batches, a.memory_batch_size, a.probe_steps, a.batch_size, a.grad_accum,
           a.epochs, a.eval_iters, a.final_eval_iters, a.eval_interval) <= 0:
        p.error("batch sizes, steps, epochs and eval settings must be positive")
    if "replay" in a.runs and a.batch_size < 2:
        p.error("replay needs at least two batch rows")
    if any(v < 0 or not math.isfinite(v) for v in [*a.step, *a.cumulative, a.threshold, a.ewc]):
        p.error("strengths and threshold must be finite and nonnegative")
    return a


def checkpoint_name(ckpt):
    config, first = ckpt["config"], ckpt.get("args") or {}
    width = config["n_embd"]
    model = f"{config['n_layer']}l-{width}d-{config.get('mlp_hidden') or 4*width}n"
    phase = f"en{first['epochs']:g}ep" if first.get("epochs") else f"en{first.get('max_iters', 0)}steps"
    frozen = []
    for key, part in (("freeze_neurons", "mlp"), ("freeze_heads", "heads")):
        if first.get(key):
            lo, hi = map(float, first[key].split(":"))
            frozen.append(f"{part}{100*(hi-lo):g}pct")
    if frozen:
        phase += "-freeze-" + "+".join(frozen)
    return Path(model) / phase


def main():
    a = arguments()
    ckpt = torch.load(a.base, map_location="cpu", weights_only=False)
    config = ckpt["config"]
    if config["n_layer"] % 2 and set(a.runs) & {"alternate", "random_half"}:
        raise SystemExit("half-block schedules need an even number of layers")
    for key in ("n_layer", "n_head", "n_embd"):
        expected = getattr(a, key)
        if expected is not None and expected != config[key]:
            raise SystemExit(f"{key.upper()}={expected} conflicts with checkpoint {key}={config[key]}")
    hidden = config.get("mlp_hidden") or 4 * config["n_embd"]
    if a.n is not None and 2 * a.n != hidden:
        raise SystemExit(f"2*N={2*a.n} conflicts with checkpoint mlp_hidden={hidden}")
    print(f"{config['n_layer']} layers, {config['n_head']} heads, width {config['n_embd']}, "
          f"{hidden} MLP neurons, {a.batch_size*a.grad_accum*config['block_size']:,} tokens per update")
    if ckpt.get("history") and ckpt["history"][-1].get("data") != "english_wiki":
        raise SystemExit("Expected an English Wikipedia checkpoint. Check --base.")
    tags = ["--domain_tags"] if ckpt.get("domain_tags") else []
    sha = fingerprint(a.base)
    folder = a.out / checkpoint_name(ckpt) / f"ckpt-{sha[:12]}"
    del ckpt
    folder.mkdir(parents=True, exist_ok=True)
    print("Results:", folder, flush=True)
    # Distinguish corpora without reading gigabytes over the mounted drive on each launch.
    data_id = hashlib.sha256()
    for language in ("english_wiki", "spanish"):
        data_id.update((a.data_dir / language / "meta.json").read_bytes())
        for split in ("train.bin", "val.bin"):
            stat = (a.data_dir / language / split).stat()
            data_id.update(f"{stat.st_size}-{stat.st_mtime_ns}".encode())
    cache = folder / f"data-{data_id.hexdigest()[:12]}" / f"memory-{a.memory_batches}batches-{a.memory_batch_size}rows"
    cache.mkdir(parents=True, exist_ok=True)
    common = ["--data_dir", a.data_dir, "--device", a.device]
    train = [*common, "--data", "spanish", "--init_from", a.base, "--batch_size", a.batch_size,
             "--grad_accum", a.grad_accum, *tags]
    normal_lr = ("6e-4", "6e-5")
    if a.compile:
        train.append("--compile")

    def memory(kind):
        path = cache / (kind + ".pt")
        if not path.exists():
            tmp = path.with_suffix(".part")
            flags = ["--act_cov"] if kind == "cov" else ["--no_stats", "--fisher"]
            run("compute_memory.py", *common, "--ckpt", a.base, "--data", "english_wiki",
                "--batch_size", a.memory_batch_size, "--batches", a.memory_batches, *flags, "--out", tmp)
            tmp.replace(path)
        return path

    scale = "raw" if a.raw else "normalized"
    cov = []
    if set(a.runs) & {"step", "cumulative", "hard", "attention", "probe"}:
        cov = ["--importance_from", memory("cov")]
        if a.raw:
            cov.append("--cov_raw")
    settings = f"batch{a.batch_size}-accum{a.grad_accum}" + ("-compiled" if a.compile else "")
    if "probe" in a.runs:
        grid = sorted(set(a.step + a.cumulative))
        grid_id = hashlib.sha256(str(grid).encode()).hexdigest()[:10]
        dest = cache / f"es-probe-{scale}-{settings}-{a.probe_steps}steps-cutoff{a.threshold:g}-grid{grid_id}"
        run("train.py", *train, "--lr", normal_lr[0], "--min_lr", normal_lr[1],
            "--out_dir", dest, "--protect", "cov_probe", *cov,
            "--max_iters", a.probe_steps, "--cov_threshold", a.threshold,
            "--cov_probe_lambdas", *grid)
        print("Per-matrix diagnostic:", dest / "probe.json", flush=True)

    final = f"-final{a.final_eval_iters}" if a.final_eval_iters != a.eval_iters else ""
    out = cache / f"{settings}-eval{a.eval_iters}every{a.eval_interval}{final}"
    if a.metrics_only:
        out = out / "metrics-only"
        train.append("--metrics_only")
    finished = []

    def fit(name, *opts, rates=normal_lr):
        dest = out / f"es{a.epochs:g}ep__{name}"
        print(dest.name, flush=True)
        if not (dest / "complete").exists():
            if dest.exists():
                # Preserve an interrupted run without appending duplicate evals.
                dest.rename(dest.with_name(dest.name + f".interrupted-{time.time_ns()}"))
            run("train.py", *train, "--lr", rates[0], "--min_lr", rates[1],
                "--out_dir", dest, "--epochs", a.epochs,
                "--eval_data", "english_wiki,spanish", "--eval_interval", a.eval_interval,
                "--eval_iters", a.eval_iters, "--final_eval_iters", a.final_eval_iters, *opts)
            (dest / "complete").touch()
        else:
            print("Already complete, skipping", flush=True)
        finished.append(dest)

    failed = []
    for mode in dict.fromkeys(a.runs):
        if mode == "baseline":
            fit("nothing-protected")
        elif mode in BLOCK_RUNS:
            schedule, label = BLOCK_RUNS[mode]
            rates = ("3e-4", "3e-5") if mode == "half_lr" else normal_lr
            name = f"freeze-emb+head+finalnorm__{label}__lr{rates[0]}-minlr{rates[1]}"
            flags = []
            if a.skip_inactive_moments:
                flags.append("--skip_inactive_moments")
            elif schedule != "all_blocks":
                name += "__adamw-moments-every-step"
            try:
                fit(name, "--block_schedule", schedule, *flags, rates=rates)
            except subprocess.CalledProcessError as error:
                print(f"FAILED {name}: {error}", flush=True)
                failed.append(mode)
        elif mode in ("step", "cumulative", "attention"):
            method = "step" if mode == "attention" else mode
            units = "attn" if mode == "attention" else "mlp+attn+emb"
            for lam in getattr(a, method):
                fit(f"covariance-{method}-{scale}-{units}-lam{lam:g}", *cov,
                    "--protect", "cov_" + method, "--protect_lambda", lam,
                    "--protect_units", units.replace("+", ","))
        elif mode == "hard":
            fit(f"covariance-hard-{scale}-mlp+attn+emb-cutoff{a.threshold:g}", *cov,
                "--protect", "cov_hard", "--cov_threshold", a.threshold)
        elif mode == "ewc":
            fit(f"ewc-perweight-lam{a.ewc:g}", "--protect", "ewc", "--protect_lambda", a.ewc,
                "--importance_from", memory("fisher"))
        elif mode == "replay":
            for rows in sorted({max(1, round(f * a.batch_size)) for f in (.05, .2)}):
                frac = rows / a.batch_size
                fit(f"replay-en{frac*100:g}pct", "--replay_data", "english_wiki", "--replay_frac", frac)

    if finished:
        target = a.target or max(json.loads((d / "final.json").read_text())["final"]["spanish"]["ppl"]
                                 for d in finished)
        run("compare_matched.py", *finished, "--old", "english_wiki", "--new", "spanish", "--target", target)
    if failed:
        raise SystemExit(f"Failed block runs: {', '.join(failed)}")


if __name__ == "__main__":
    main()
