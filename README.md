# Dynamical-VAEs

Dynamical Variational Autoencoders: exploring one aspect of the review by Girin et al. (2021).
MVA *Introduction to Probabilistic Graphical Models and Deep Generative Models*, final project.

**Topic:** Variational autoencoders – dynamical VAEs
**Paper:** L. Girin, S. Leglaive, X. Bie, J. Diard, T. Hueber, X. Alameda-Pineda,
*Dynamical Variational Autoencoders: A Comprehensive Review*,
Foundations and Trends in Machine Learning, Vol. 15, No. 1-2, pp. 1-175, 2021.
[arXiv:2008.12595](https://arxiv.org/abs/2008.12595)

**Useful resources:**
- DVAE page of the Inria RobotLearn team (authors of the review): https://team.inria.fr/robotlearn/dvae/

**Aspect explored:** _TBD_

**Deliverables (due December 18th):** one zip
`Firstname1_Lastname1_Firstname2_Lastname2_Firstname3_Lastname3.zip` containing
a poster (PDF) and a runnable Jupyter notebook with comments and figures (the notebook is not a report).

## Repository layout

```
src/             # Python code
notebooks/       # Jupyter notebooks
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

1. `git checkout main && git pull`
2. `git checkout -b <name>/<short-description>`
3. Commit, then `git push -u origin <branch>`
4. Open a Pull Request; another team member reviews and merges it.

Never push directly to `main`.
