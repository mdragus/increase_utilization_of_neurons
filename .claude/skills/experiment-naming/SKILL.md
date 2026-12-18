---
name: experiment-naming
description: Naming and reporting rules for training runs in this repo (forgetting / neuron-protection experiments). Use whenever you add or change an experiment script in scripts/, choose an --out_dir or OUT folder, give the user a command that starts runs, or explain a results table to the user.
---

# Experiment naming

The user reads run names in result tables (summary.py, compare_matched.py) without the scripts
open. A short name like `usage_anchor1` once hid which lambda the `1` belonged to and that a second
loss term was on. Names must be readable on their own, even if they get long.

## Rules

1. **Spell out every setting that differs from plain fine-tuning.** A reader must be able to
   tell from the name alone what was added to the loss, what was frozen, which optimizer ran,
   and every lambda.
2. **Every number says what it belongs to.** Never a bare number such as `anchor1`. Write
   `anchor-lam1`, `replay-en20pct`, `seed2`.
3. **One name per idea, written out:** `anchor-importance` (per-unit importance from
   compute_memory.py), `anchor-uniform` (same importance for every unit), `ewc-perweight`,
   `usagecost`, `replay`. Don't use internal shorthand such as `all`, `mem`, `u`.
4. **Say which parts of the network a term covers**, joined with `+`: `mlp`, `attn`, `emb`.
   Per-part lambdas go on that part: `anchor-importance-mlp+emb-lam1-attn-lam0.1`.
5. **Combinations list each piece, joined with `__`.** For example,
   `usagecost-mlp-lam1__anchor-importance-mlp+attn+emb-lam1`, not `usage_anchor1`.
6. **Plain fine-tuning is `nothing-protected`**, not `adamw` or `noloss`. Add the optimizer only
   when it isn't AdamW: `nothing-protected__muon`.
7. **The base checkpoint and the model go in the folder path, not the run name:**
   `out/<model>/<first phase>/<second-phase run name>`. For example:
   `out/12L-640d-5120n/en2ep-mlp50pctfrozen/es1ep__anchor-uniform-mlp+attn+emb-lam0.01`.
   The model tag gives layers, width and MLP neurons per layer. Don't use `m130`.
8. **Freezing:** `freeze-mlp50pct`, `freeze-mlp50pct+heads20pct`. Name it by the share, not the
   range syntax.
9. **Seeds:** add `seed<N>` only when it isn't the default seed.
10. **Never reuse a name for a different configuration.** If a setting changes, the name changes.
11. Keep names to `[a-z0-9.+_-]` so they work as folder names and shell words.

## When adding or editing a script

- Build each run's name from the rules above with shell variables, so the name always matches
  the arguments actually passed (e.g. `run $OUT/es1ep__anchor-uniform-mlp+attn+emb-lam$l ...`).
- Write a comment block at the top of the script that explains every run in plain words.
- Don't rename folders of runs that already exist: scripts skip finished runs by folder name,
  and comparisons need the old results. New names apply to new runs.

## When reporting results to the user

- Under every results table, give a legend that says in plain words what each run did: what was
  added to the loss, how strong it was, and what it was meant to test. Do this even when the
  names are long.
- Compare runs at equal new-task performance (compare_matched.py with an explicit `--target`
  that every compared run reaches), not only final numbers. Say when a run never reached the
  target.
- State the λ of every term in a combined run.
