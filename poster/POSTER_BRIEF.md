# Poster brief: Who or what? The static latent of a DSAE on Human3.6M

For Lucas (layout). Every number comes from §15 of `notebooks/dsae_h36m.ipynb` (run of 2026-12-11). If a number here and the notebook disagree, the notebook wins. Everything you need is in two folders:

- `results/figures/poster/`: all result figures (200 dpi PNG, no titles: the caption carries the message)
- `notebooks/figures/dsae_architecture.png`: the model diagram

## Model to follow

Same structure as the Mixture Density Networks poster another group shared:
- dark title band
- numbered sections with dark header bars, in three columns
- every figure numbered with a one-line coloured caption
- small tables instead of long text
- a full-width **Takeaway** strip and the references at the bottom

Text stays short: 2–4 lines per paragraph. Colour code, used in every figure: **green = `v` (static)**, **purple = `z` (motion)**, red = error.

## The one message

> **`v` contains *who*, but the generated motion takes identity from *how* the person moves.
> The capacity of `z` decides which static factor stays in `v`; the price β decides whether `v` is used at all.**

## Layout (A0, 3 columns, 7 sections)

| Column | Section | Figure |
|---|---|---|
| 1 | 1. Who or what? | — |
| 1 | 2. The DSAE | `dsae_architecture.png` (Fig. 1) |
| 1 | 3. Making it train | small table |
| 2 | 4. What does `v` contain? | `fig1_probe_matrix.png` (Fig. 2), `e1_tsne_v.png` (Fig. 3) |
| 2 | 5. Does the decoder use `v`? | `fig2_swap_judge.png` (Fig. 4), `e2_swap_skeletons.png` (Fig. 5) + QR to `e2_swap.gif` |
| 3 | 6. Capacity: dim z | `fig4_dim_z.png` (Fig. 6) |
| 3 | 7. Price: β | `fig5_collapse.png` (Fig. 7); `fig3_beta_grid.png` optional |
| 3 | Verdicts | hypothesis table |
| bottom | Takeaway · Further work · References | — |

## 1. Who or what?

A Disentangled Sequential Autoencoder (DSAE) has one static latent `v` per sequence and one dynamic latent `z_t` per frame [1, 2]. A 2 s window of Human3.6M has two static factors: **who** moves (5 training subjects) and **what** they do (15 activities, 3 groups). Every subject performs every activity. Without labels, which one does `v` capture, and which knobs of the loss decide it?

Hypotheses (one line each):
- **H1** `v` takes one factor, z̄ the other.
- **H2** β selects which factor.
- **H3** a larger `z` empties `v`.
- **H4** swapping `v` transfers that factor.

## 2. The DSAE (Fig. 1)

Show the formula in a box:

L = Σ_t log p(x_t | z_t, v) − β_v KL(q(v|x) ‖ N(0,I)) − β_z Σ_t KL(q(z_t|v,x) ‖ p(z_t|z_<t))

Text: `v` is paid for once per window, `z_t` once per frame, so static information is cheaper in `v`. Data: 32 joints in 3D, 25 Hz, windows of 50 frames. Train S1, S6–S9; validation S5; test S11.

**Data fact (highlight it):** all subjects share one skeleton in these files (bone lengths identical to < 1 mm), so *who* is a style of posture and motion, not a body shape.

Caption Fig. 1: *Green: static path, one `v` per window. Purple: dynamic path, one `z_t` per frame. The ablation removes `v`.*

## 3. Making it train

The review configuration on raw millimetres reached 98 mm. The cause was saturated LSTM gates, not the loss: β = 0 did not help. Dividing the inputs by their std, plus a wider decoder, a frozen 10 mm noise and dim z = 16, fixed it.

| S11 error (mm) | |
|---|---|
| review default | 29.9 (review reports 28.6) |
| DSAE without `v` | 23.4 |
| **our DSAE** | **16.9** |

## 4. What does `v` contain? (Fig. 2, Fig. 3)

Method: linear probes on frozen codes. Subject is tested on activities the probe never saw; activity on S11. Score ρ = (acc − chance)/(ceiling − chance); 1 = a supervised judge on real motion.

Result: `v` carries the subject (ρ 0.78), the activity is in z̄ (0.76 vs 0.52), the pose of each frame only in `z_t` (R² 0.75 vs −0.08). But without `v` the motion code alone reaches 0.65 for the subject.

Caption Fig. 2: *ρ of each factor from each code, three seeds (sd ≤ 0.08).*
Caption Fig. 3: *t-SNE of `v`: clusters by subject (left), not by activity (right).*

## 5. Does the decoder use `v`? (Fig. 4, Fig. 5)

Method: decode `v` of clip A with `z` of clip B (different subjects, 200 pairs). A frozen 1D-CNN judge says whose motion and which activity it sees.

Result: the judge names the subject of **z** 52 % of the time and the subject of **v** 30 % (chance 20 %). The activity follows `z` (74 %). Moving `v` between two subjects shifts the mean posture by 185 mm, so the decoder does read `v`, but identity comes mostly from the motion.

Caption Fig. 4: *What the judge reads after the swap.*
Caption Fig. 5: *One frame of the swap: B's motion with A's `v` keeps B's posture (QR: animation).*

## 6. Capacity: dim z (Fig. 6)

From dim z = 2 to 16:
- the activity moves from `v` into z̄ (ρ 0.85 → 0.52 in `v`, 0.42 → 0.76 in z̄);
- the subject stays and concentrates in `v` (0.59 → 0.78).

A narrow `z` turns `v` into a summary of the whole clip. **H3 holds for *what*, not for *who*.**

Caption Fig. 6: *Left: ρ against dim z (solid: who, dashed: what). Right: KL(v) and error.*

## 7. Price: β (Fig. 7)

On the default loss, β_v from 0.5 to 8 moves KL(v) from 56 to 36 nats, but ρ of the subject stays at 0.76–0.80. The reconstruction is a sum of 4800 terms, so β only trims precision. On a mean-scaled loss, β_v ×480 collapses `v`:
- KL(v) falls from 52 to 0.1 nats;
- the subject moves to z̄;
- the error reaches 29.3 mm, the level of the model without `v` (29.8).

Caption Fig. 7: *Pricing `v` out: the static information moves to z̄ and the DSAE becomes its own ablation.*

## Verdicts

| | Hypothesis | Verdict |
|---|---|---|
| H1 | split between `v` and z̄ | ~ yes in direction (`v` = who), margin 0.14 < 0.2 |
| H2 | β selects the factor | ✗ β decides *whether* `v` is used, not *which* factor |
| H3 | larger `z` empties `v` | ~ yes for *what*, no for *who* |
| H4 | swap transfers the factor | ✗ identity follows `z` (52 %) more than `v` (30 %) |

## Takeaway (full-width strip)

The static latent of a DSAE captures *who* is moving, but a probe is not a test of use: the generator takes identity mostly from the motion code, because in these data identity is a way of moving. Which static factor ends up in `v` is set by the capacity of `z`; whether `v` is used at all is set by its price, once that price is on the scale of the reconstruction.

**Further work (one line):** factorised inference q(z|x), a disentanglement penalty between `v` and `z`, data with real body shapes.

## References

[1] L. Girin, S. Leglaive, X. Bie, J. Diard, T. Hueber, X. Alameda-Pineda. *Dynamical Variational Autoencoders: A Comprehensive Review.* Foundations and Trends in Machine Learning, 2021.
[2] Y. Li, S. Mandt. *Disentangled Sequential Autoencoder.* ICML 2018.
[3] C. Ionescu, D. Papava, V. Olaru, C. Sminchisescu. *Human3.6M.* IEEE TPAMI, 2014.

## Practical

- Title band: *Who or what? The static latent of a DSAE on Human3.6M*. Authors: Mihajlo Stevanović, Louis Urbin, Lucas Lacharme. MVA, Probabilistic Graphical Models and Deep Generative Models, 2026–2027.
- A figure in another size or as SVG: ask Mihajlo, each figure is one notebook cell.
- GIF: link `results/figures/poster/e2_swap.gif` on GitHub with a QR code.
