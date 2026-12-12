# CLAUDE.md

Context for Claude Code in this repository. Read it before changing anything.

## Project

MVA course project (Introduction to Probabilistic Graphical Models and Deep Generative Models), poster + runnable notebook, due 2026-12-18. Review: Girin et al. (2021), *Dynamical VAEs*. Proposal: `PROPOSAL.pdf`.

Question: a DSAE has one static latent `v` and one dynamic latent `z_t`. A 2 s Human3.6M window has two static factors, **who** (subject) and **what** (activity). Which one does `v` capture, and which loss knobs decide it? Hypotheses H1 (split), H2 (β selects the factor), H3 (larger dim z leaks static info out of `v`), H4 (swapping `v` transfers the factor the probes attribute to it). Experiments E1 probes, E2 swap, E3 β grid, E4 dim z sweep.

Team: Mihajlo (`mihajlo` branch, owns notebook cleanup, experiment gaps, poster figures), Louis (`louis`, wrote the first notebook with an AI agent), Lucas/TaiZo (`lucas`, poster layout). Teammates write in English; Mihajlo talks to Claude in Serbian.

## Rules for Claude

- **Never `git push` unless the user explicitly says so in that conversation.** Commit only when asked.
- **No Claude or AI attribution** in commit messages or PR descriptions (no `Co-Authored-By`).
- Never push to `main`; work goes to `mihajlo`, then a PR into `main`.
- The dataset (`h36m3d`, licence) never goes into git. Checkpoints, logs and figures in `results/` are versioned on purpose.
- The notebook is committed **with its outputs** (submission version, readable on GitHub); the `nbstripout` filter was removed on 2026-12-12. Do not run `nbstripout --install`. Re-execute the whole notebook before committing it, so outputs match the code. Figures for the poster are saved as files in `results/figures/poster/`.

## Layout

- `notebooks/dsae_h36m.ipynb`: the single, clean notebook (15 sections). Louis's original draft is in git history at commit `8fd8bb2`.
- `results/runs/<name>/best.pt` + `log.csv`: one folder per trained run. `results/runs/judge_cnn.pt`: cached 1D-CNN judge.
- `results/figures/poster/`: figures written by the notebook (probe matrix, swap judge bars, swap skeletons + GIF, β map, dim z curves, collapse, t-SNE).
- `poster/POSTER_BRIEF.md`: layout, texts and figure captions for the poster (for Lucas).
- `notebooks/figures/`: the block diagram (`dsae_architecture.png`, drawn by `make_architecture.py`) and the graphical model, both shown in §3.

## Running

Data: set `H36M_ROOT` to the folder holding `S1 ... S11` (CSV per take, 96 columns, 25 Hz), or put it in `data/h36m3d`.

```powershell
python -m venv .venv; .venv\Scripts\activate; pip install -r requirements.txt
$env:H36M_ROOT = "<path to h36m3d>"
```

On a CUDA machine, install the CUDA build of torch (e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu121`).

Everything is reloaded from checkpoints by default. In section 4, `TRAIN_MISSING = True` (or env `DSAE_TRAIN_MISSING=1`) trains every registered run that has no checkpoint (second seeds of E3/E4/§12, the review default and the recipe at dim z = 10, ~22 runs of 300 epochs; GPU needed). Tables then switch to mean ± sd over seeds automatically. Execute headless with:

```powershell
cd notebooks; python -m jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 dsae_h36m.ipynb
```

## The recipe (`CFG`) and why

Review config on raw millimetres gave 98 mm MPJPE on S5. Changes, in order: decoder 256x2, dim z 16, decoder noise frozen at 10 mm, and the decisive one, inputs divided by the global std (311.7 mm; LSTM gates were saturating). Result 23.4 ± 0.0 mm on S5 (3 seeds), 16.9 mm on S11. Every log-variance has a soft floor at −30 (`CFG["lv_floor"]`); runs trained with it carry the `_sf` suffix. Checkpoints are selected on sampled S5 MPJPE during training; all reported errors use posterior means.

## Key results (two seeds for the grids, three for main model and ablation)

Source of truth for every number is §15 of the notebook; keep this list qualitative so it does not drift.

- E1: `v` carries the subject (ρ ≈ 0.8), not the activity; the pose is in `z_t`.
- E2: the decoder reads `v`, but identity at the output comes more from `z` than from `v`.
- Data: all subjects share one skeleton (bone lengths identical to < 1 mm), so **who** is posture/motion style, never body shape (checked in §9).
- E4: H3 holds for the activity (it leaks from `v` into z̄ as dim z grows), not for the subject (which concentrates in `v`); a narrow `z` overloads `v`.
- E3: the default β grid moves the rates (KL(v), KL(z)) but not which factor `v` carries, because the reconstruction is a sum of 4800 log-likelihoods.
- §12: with a mean-scaled loss, β_v collapses `v` (KL ~50 → ~0 nats), static info moves to z̄, the DSAE reaches its own ablation's error.

## Known limitations / open items

- `enc_v` reads `h[:, -1]` of a bi-LSTM (backward half sees one frame). Kept for checkpoint compatibility; `CFG["v_readout"] = "final_states"` is the fix for new runs.
- Decision rule of the proposal compares ρ(v) with z̄ of the **ablation**; the first draft compared with z̄ of the same model. Section 8 prints both.
- Runs without `_sf` (2026-12-10) used a hard logvar clamp at −10; q(v) sat on it, which froze KL(v) near 50 nats. They are kept for reference only. All 46 `_sf` runs are trained (2026-12-11).
- The review default is reported for its error only, not probed (H2 is tested on the recipe).
- Open: the poster itself, the PR into `main`.

## Branch status (2026-12-12)

- All work is on `mihajlo` (which already contains `louis`); `lucas` has no commits of its own. PR #1 `mihajlo` → `main` is open, a fast-forward; a teammate reviews and merges it.
- All code lives in the notebook; `src/` is empty. Edit cells, not stripped outputs, and keep figure-producing cells writing to `results/figures/poster/`.
