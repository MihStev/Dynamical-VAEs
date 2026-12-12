# Poster brief: Who or what? The static latent of a DSAE on Human3.6M

For Lucas (layout). Every number below comes from §15 of `notebooks/dsae_h36m.ipynb` (run of 2026-12-11, soft log-variance floor). Figures are in `results/figures/poster/`. If a number here and the notebook ever disagree, the notebook wins.

## The one message

> **`v` contains *who*, but the decoded motion takes identity from *how* the person moves.
> The capacity of `z` decides which static factor stays in `v`; the price β decides whether `v` is used at all.**

## Layout (4 columns + bottom strip)

| Column | Title | Content | Figure |
|---|---|---|---|
| 1 | Question & model | the two static factors, DSAE diagram, H1–H4 as four short questions | diagram (to draw, spec below) |
| 2 | What does `v` contain? | E1 probes | `fig1_probe_matrix.png`, `e1_tsne_v.png` (left panel only, or both if space) |
| 3 | What does the model use? | E2 swap | `fig2_swap_judge.png` (main), `e2_swap_skeletons.png` (small), QR to `e2_swap.gif` |
| 4 | What decides it? | E4, E3, collapse | `fig4_dim_z.png` (main), `fig5_collapse.png` (main), `fig3_beta_grid.png` (small) |
| bottom | Verdicts · Lessons · Limitations | hypothesis table, two lessons, three limitations | — |

## Column 1: Question & model (text)

**Question.** A Disentangled Sequential Autoencoder (DSAE; Li & Mandt 2018, reviewed in Girin et al. 2021) has one static latent `v` per sequence and one dynamic latent `z_t` per frame. A 2 s Human3.6M window has two static factors: **who** (the subject) and **what** (the activity). Every subject performs every activity, so the two are independent. With no labels, which one does `v` capture, and which knobs decide it?

**Model.** Bi-LSTM encoders for `v` (dim 10) and `z_t` (dim 16), LSTM prior on `z_t`, MLP decoder 256×256. Loss = ELBO: reconstruction − β_v·KL(v) − β_z·KL(z). Data: 32 joints × 3D, 25 Hz, windows of 50 frames; train S1, S6–S9, validation S5, test S11. All subjects share one skeleton in these files (bone lengths identical to < 1 mm), so **who** is a style of posture and motion, not a body shape.

**Hypotheses.** H1: `v` takes one factor, z̄ the other. H2: β selects which. H3: a larger `z` leaks static information out of `v`. H4: swapping `v` transfers the factor the probes attribute to it.

**Diagram spec.** x(1:50) → bi-LSTM → q(v|x) → `v` (once). [x_t, v] → bi-LSTM → q(z_t|x,v) → `z_t` (per frame). z_{t-1} → LSTM prior. [z_t, v] → MLP → x̂_t. Mark `v` in one colour (green, "who?") and `z_t` in another (purple, "motion").

## Column 2: What does `v` contain? (E1)

**Method (2 lines).** Linear probes on frozen posterior means. Subject is tested on activities the probe never saw; activity on a subject the model never saw (S11). Score ρ = (acc − chance)/(ceiling − chance), the ceiling measured by a supervised judge on real motion.

**Result.** `v` carries the subject (ρ 0.78), the activity lives in z̄ (0.76 vs 0.52 in `v`), the per-frame pose only in `z_t` (R² 0.75 vs −0.08).
**But:** without `v`, the dynamic code alone already reaches ρ 0.65 for the subject. The margin (0.14) misses the pre-registered 0.2.

Caption fig1: *ρ of each factor from each code; 1 = supervised judge on real motion. Three seeds, sd ≤ 0.08.*
Caption t-SNE: *`v` clusters by subject (left), not by activity (right).*

## Column 3: What does the model use? (E2)

**Method.** Decode `v` from clip A with `z` from clip B (different subjects, 200 pairs, unseen take). A frozen 1D-CNN judge says whose subject and which activity it sees.

**Result.** After the swap the judge names the subject of **z** 52 % of the time and the subject of **v** 30 % (chance 20 %). The activity follows `z` (74 %). With a random `v` the output degrades (activity 46 %): the decoder needs `v`, but identity comes mostly from the motion.

**Take-away.** *Content ≠ use:* a probe shows what a latent contains, not what the generator takes from it. Since every subject has the same skeleton, identity can only be a style of moving, which `z` describes frame by frame.

Caption fig2: *Judge agreement for own, swapped and random `v`; dashed line: chance for the subject.*

## Column 4: What decides it? (E4, E3, collapse)

**E4, dim z 2 → 16 (fig4).** The activity leaks from `v` into z̄ (0.85 → 0.52 in `v`, 0.42 → 0.76 in z̄); the subject concentrates in `v` (0.59 → 0.78). KL(v) falls 61 → 52 nats. **H3 holds for *what*, not for *who*.**

**E3, β_v, β_z ∈ {0.5, 1, 2} (+4, 8) (fig3, small).** KL(v) falls 56 → 36 nats, but ρ of the subject stays 0.76–0.80 and the error 23.3–23.5 mm. β trims the precision of `v`, not its content: the reconstruction is a sum of 4800 log-likelihoods.

**Collapse, β on a mean-scaled loss (fig5).** Pricing `v` 480× higher: KL(v) 52 → 0.1 nats, subject in `v` 0.78 → 0.15, in z̄ 0.55 → 0.65, error 23.4 → 29.3 mm = the model without `v` (29.8).

## Bottom strip

**Verdicts.**

| | Hypothesis | Verdict |
|---|---|---|
| H1 | split between `v` and z̄ | ⚠ right direction (`v` = who), margin 0.14 < 0.2 |
| H2 | β selects the factor | ✗ β sets the rate and whether `v` is used, not which factor |
| H3 | larger `z` empties `v` | ⚠ yes for the activity, no for the subject |
| H4 | swap transfers the factor | ✗ identity follows `z` (52 %) more than `v` (30 %) |

**Lessons (two lines each).**
- The review configuration on raw millimetres gave 98 mm: saturated LSTM gates, not the loss (β = 0 did not help). Normalised inputs: 29.9 mm on S11 (review: 28.6); our recipe: 16.9 mm.
- A hard clamp on log-variances froze KL(v) at the bound; a soft floor freed it without changing any conclusion.

**Limitations.** Five training subjects on one shared skeleton (identity = style only); `enc_v` reads only the last bi-LSTM output; β grid tested on our recipe, not on the review default; 2 seeds per grid point.

**Key numbers (if a results box is wanted).** S11 MPJPE: DSAE 16.9 mm, without `v` 23.4 mm, review default 29.9 mm, PCA-26 18.4 mm.

## Practical

- Poster size and template: to agree in the team (A0 portrait fits 4 columns).
- All figures are 200 dpi PNG; ask Mihajlo for SVG/PDF or a different aspect ratio, they are generated by one notebook cell each.
- GIF: put it on the repo or a drive and link it with a QR code.
- Team: Mihajlo, Louis, Lucas. Course: MVA, Probabilistic Graphical Models and Deep Generative Models, 2026.
