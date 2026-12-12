# Dynamical-VAEs

Dynamical Variational Autoencoders: exploring one aspect of the review by Girin et al. (2021).
MVA *Introduction to Probabilistic Graphical Models and Deep Generative Models*, final project.

| | |
|---|---|
| **Topic** | Variational autoencoders – dynamical VAEs |
| **Paper** | L. Girin, S. Leglaive, X. Bie, J. Diard, T. Hueber, X. Alameda-Pineda, *Dynamical Variational Autoencoders: A Comprehensive Review*, Foundations and Trends in Machine Learning, Vol. 15, No. 1-2, pp. 1-175, 2021. [arXiv:2008.12595](https://arxiv.org/abs/2008.12595) |
| **Aspect explored** | *Who or what?* A DSAE has one static latent `v` per sequence. A 2 s Human3.6M window has two static factors, the subject and the activity. Which one does `v` capture, and which knobs (β, `dim z`) decide it? See `PROPOSAL.pdf`. |
| **Deliverables** | Poster (PDF) + runnable Jupyter notebook, due December 18th |

## Team

| Name | GitHub | Branch |
|------|--------|--------|
| Mihajlo Stevanović | [@MihStev](https://github.com/MihStev) | `mihajlo` |
| Louis Urbin | [@louisurbin](https://github.com/louisurbin) | `louis` |
| Lucas Lacharme | [@TaiZo1](https://github.com/TaiZo1) | `lucas` |

## Results

The notebook [`notebooks/dsae_h36m.ipynb`](notebooks/dsae_h36m.ipynb) is committed with its outputs; §15 holds every number.

- `v` carries **who** (probe ρ 0.78), the activity and the pose live in `z`. The pre-registered margin over the model without `v` (0.2) is missed: 0.14.
- Swapping `v` does not swap the identity: the decoded motion takes it more from `z` (52 %) than from `v` (30 %). All subjects share one skeleton in the data, so identity is a style of posture and motion.
- A wider `z` takes the activity out of `v`; `v` keeps the subject (H3 holds for *what*, not for *who*).
- β on the default loss trims the rate of `v`, not its content; on a mean-scaled loss it collapses `v`, and the DSAE reaches the error of its ablation.
- Reconstruction on the unseen subject S11: 16.9 mm (DSAE), 23.4 mm without `v`, 29.9 mm for the review configuration (review: 28.6 mm).

Poster figures: [`results/figures/poster/`](results/figures/poster/). Poster layout and texts: [`poster/POSTER_BRIEF.md`](poster/POSTER_BRIEF.md).

## Repository layout

```
notebooks/dsae_h36m.ipynb   # the whole project: data, model, training, experiments, figures
results/runs/<name>/        # best checkpoint + training log of each of the 46 runs, and the judge CNN
results/figures/poster/     # figures written by the notebook
poster/                     # poster brief, sources and PDF
data/h36m3d/                # Human3.6M 3D CSVs, local only (licence)
```

## Setup

```bash
git clone https://github.com/MihStev/Dynamical-VAEs.git
cd Dynamical-VAEs
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

On a CUDA machine install the CUDA build of PyTorch (e.g. `pip install torch --index-url https://download.pytorch.org/whl/cu121`).

Put the dataset in `data/h36m3d/` (folders `S1 … S11`, one CSV per take) or set `H36M_ROOT`. Then run the notebook top to bottom: every model is reloaded from `results/runs/`, so it takes about a minute on a GPU. Set `TRAIN_MISSING = True` in §4 to retrain a run whose folder is missing.

## Workflow

Each member works on their own branch (`mihajlo`, `louis`, `lucas`).

1. `git checkout <your-branch>`
2. Regularly bring in the latest `main`: `git pull origin main`
3. Commit and `git push`
4. When a piece of work is done, open a Pull Request into `main`; another member reviews and merges it.

Never push directly to `main`. The notebook is committed with its outputs: re-run it top to bottom before committing.

## Useful resources

- DVAE page of the Inria RobotLearn team (authors of the review): https://team.inria.fr/robotlearn/dvae/
