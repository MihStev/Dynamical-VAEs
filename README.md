# Who or what? The static latent of a DSAE on Human3.6M

MVA 2026, *Introduction to Probabilistic Graphical Models and Deep Generative Models*: final project (poster + runnable notebook).
Mihajlo Stevanović, Louis Urbin, Lucas Lacharme.

Based on L. Girin, S. Leglaive, X. Bie, J. Diard, T. Hueber, X. Alameda-Pineda, *Dynamical Variational Autoencoders: A Comprehensive Review*, Foundations and Trends in Machine Learning 15(1-2), 2021 ([arXiv:2008.12595](https://arxiv.org/abs/2008.12595)).

## The question

A Disentangled Sequential Autoencoder (DSAE, Li & Mandt 2018; chapter 11 of the review) has one **static** latent `v` per sequence and one **dynamic** latent `z_t` per frame. A 2 s window of Human3.6M has two static factors:
- **who** moves (the subject);
- **what** they do (the activity).

Without labels, which factor does `v` capture, and which knobs of the loss (β_v, β_z, `dim z`) decide it? The plan is in [`PROPOSAL.pdf`](PROPOSAL.pdf).

## Results

Every number is in §15 of the notebook. Main model and ablation use 3 seeds; each grid point uses 2.

| Hypothesis | Verdict | Evidence |
|---|---|---|
| H1: `v` takes one static factor, z̄ the other | right direction, margin missed | probe ρ of the subject: 0.78 from `v`. The activity is read better from z̄ (0.76 vs 0.52). The margin over the model without `v` is 0.14 < 0.2 |
| H2: β selects the factor | no | β_v from 0.5 to 8 moves KL(v) from 56 to 36 nats, but ρ of the subject stays at 0.76–0.80. On a mean-scaled loss β collapses `v` instead |
| H3: a larger `dim z` empties `v` | for *what*, not for *who* | from dim z 2 to 16, the activity moves from `v` to z̄ (0.85 → 0.52), while the subject concentrates in `v` (0.59 → 0.78) |
| H4: swapping `v` transfers that factor | no | after decoding (v_A, z_B), a CNN judge names the subject of `z` 52 % of the time and that of `v` 30 % |

- **Data finding.** All subjects in these CSV files share one skeleton: bone lengths are identical to < 1 mm. So *who* is a style of posture and motion, not a body shape, and the motion code `z` can carry it too.
- **Reconstruction on the unseen subject S11:**
  - DSAE: 16.9 mm;
  - the same model without `v`: 23.4 mm;
  - the review configuration: 29.9 mm (the review reports 28.6 mm);
  - PCA with 26 components: 18.4 mm.

## Repository

```
notebooks/dsae_h36m.ipynb      the whole project, committed with its outputs (15 sections)
notebooks/figures/             model diagram (drawn by make_architecture.py) and graphical model
results/runs/<name>/           best checkpoint + training log of every run used (46 runs + 7 of the recipe search)
results/runs/judge_cnn.pt      the 1D-CNN judge used as a ceiling and in the swap test
results/figures/poster/        figures written by the notebook, including the swap animation
poster/POSTER_BRIEF.md         poster layout, texts and captions
PROPOSAL.pdf                   project proposal
```

Notebook sections:
1. setup
2. data
3. model and loss
4. training harness and run registry
5. how the training recipe was found
6. main model and ablation
7. judges and ceilings
8. E1: probes
9. E2: swap
10. E4: dim z
11. E3: β grid
12. collapse of `v`
13. test subject S11
14. poster figures
15. conclusions, limitations and further work

## Running

```bash
git clone https://github.com/MihStev/Dynamical-VAEs.git
cd Dynamical-VAEs
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

On a CUDA machine, install the CUDA build of PyTorch (e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu121`).

The Human3.6M 3D data are not redistributed (licence). Put them in `data/h36m3d/` (folders `S1 … S11`, one CSV per take, 32 joints × 3, 25 Hz), or set the environment variable `H36M_ROOT`.

Run the notebook top to bottom. Every model is reloaded from `results/runs/`: about one minute on a GPU, a few minutes on a CPU. To retrain a run, delete its folder and set `TRAIN_MISSING = True` in §4 (about 3 minutes per run on an RTX 3060).

## Team

| Name | GitHub |
|------|--------|
| Mihajlo Stevanović | [@MihStev](https://github.com/MihStev) |
| Louis Urbin | [@louisurbin](https://github.com/louisurbin) |
| Lucas Lacharme | [@TaiZo1](https://github.com/TaiZo1) |

## References

- L. Girin et al. *Dynamical Variational Autoencoders: A Comprehensive Review.* FnTML, 2021. DVAE page of the authors: https://team.inria.fr/robotlearn/dvae/
- Y. Li, S. Mandt. *Disentangled Sequential Autoencoder.* ICML, 2018.
- C. Ionescu, D. Papava, V. Olaru, C. Sminchisescu. *Human3.6M: Large Scale Datasets and Predictive Methods for 3D Human Sensing in Natural Environments.* IEEE TPAMI, 2014.
