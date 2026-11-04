# Dynamical-VAEs

Dynamical Variational Autoencoders: exploring one aspect of the review by Girin et al. (2021).
MVA *Introduction to Probabilistic Graphical Models and Deep Generative Models*, final project.

| | |
|---|---|
| **Topic** | Variational autoencoders – dynamical VAEs |
| **Paper** | L. Girin, S. Leglaive, X. Bie, J. Diard, T. Hueber, X. Alameda-Pineda, *Dynamical Variational Autoencoders: A Comprehensive Review*, Foundations and Trends in Machine Learning, Vol. 15, No. 1-2, pp. 1-175, 2021. [arXiv:2008.12595](https://arxiv.org/abs/2008.12595) |
| **Aspect explored** | _TBD_ |
| **Deliverables** | Poster (PDF) + runnable Jupyter notebook, due December 18th |

## Team

| Name | GitHub | Branch |
|------|--------|--------|
| Mihajlo Stevanović | [@MihStev](https://github.com/MihStev) | `mihajlo` |
| Louis Urbin | [@louisurbin](https://github.com/louisurbin) | `louis` |
| Lucas Lacharme | [@TaiZo1](https://github.com/TaiZo1) | `lucas` |

## Useful resources

- DVAE page of the Inria RobotLearn team (authors of the review): https://team.inria.fr/robotlearn/dvae/

## Repository layout

```
src/             # Python code
notebooks/       # Jupyter notebooks (one per person + final.ipynb)
poster/          # poster sources and PDF
data/, results/  # local only, ignored by git
```

## Setup

```bash
git clone https://github.com/MihStev/Dynamical-VAEs.git
cd Dynamical-VAEs
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
nbstripout --install   # strips notebook outputs on commit (once per clone)
```

## Workflow

Each member works on their own branch (`mihajlo`, `louis`, `lucas`).

1. `git checkout <your-branch>`
2. Regularly bring in the latest `main`: `git pull origin main`
3. Commit and `git push`
4. When a piece of work is done, open a Pull Request into `main`; another member reviews and merges it.

Never push directly to `main`.

## Results

_Coming soon._
