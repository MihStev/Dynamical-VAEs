"""Draws notebooks/figures/dsae_architecture.png, the block diagram shown in section 3 of the notebook."""
import os
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

GREEN, PURPLE, GREY, RED = "#2e7d32", "#6a3d9a", "#555555", "#c62828"
FILL = {GREEN: "#e8f5e9", PURPLE: "#efe7f6", GREY: "#f2f2f2", RED: "#fdecea"}


def box(ax, x, y, w, h, title, sub, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=FILL[color], ec=color, lw=1.8))
    ax.text(x + w / 2, y + h * 0.64, title, ha="center", va="center", fontsize=11.5, weight="bold", color=color)
    ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=8.6, color="#333333")


def arrow(ax, a, b, color=GREY, ls="-", rad=0.0):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, ls=ls,
                                                    shrinkA=2, shrinkB=2, connectionstyle="arc3,rad=%g" % rad))


def main(path):
    fig, ax = plt.subplots(figsize=(14, 6.6))
    ax.set_xlim(0, 14); ax.set_ylim(0, 6.6); ax.axis("off")

    ax.text(0.2, 6.3, "DSAE: one 2 s window in, one 2 s window out", fontsize=14, weight="bold")
    ax.text(0.2, 5.95, "green = static, once per window (who: posture and style)    "
                       "purple = dynamic, one per frame (the motion)", fontsize=9.5, color=GREY)

    box(ax, 0.2, 2.45, 2.2, 1.5, "input x", "50 frames × 96 coords\n32 joints, 2 s", GREY)

    box(ax, 3.2, 4.1, 2.6, 1.35, "enc_v", "bi-LSTM 64 reads\nthe whole window", GREEN)
    box(ax, 6.6, 4.1, 2.1, 1.35, "v", "10 numbers\nonce per window", GREEN)

    box(ax, 3.2, 1.0, 2.6, 1.35, "enc_z", "bi-LSTM 64 over\n[x_t, v], every frame", PURPLE)
    box(ax, 6.6, 1.0, 2.1, 1.35, "z_1 … z_50", "16 numbers\nper frame", PURPLE)

    box(ax, 9.6, 2.45, 2.0, 1.5, "decoder", "MLP 256 × 256\non [z_t, v]", GREY)
    box(ax, 12.0, 2.45, 1.8, 1.5, "output x̂", "50 × 96\nnoise 10 mm", GREY)

    arrow(ax, (2.4, 3.55), (3.2, 4.75))
    arrow(ax, (2.4, 2.85), (3.2, 1.7))
    arrow(ax, (5.8, 4.78), (6.6, 4.78), GREEN)
    arrow(ax, (5.8, 1.68), (6.6, 1.68), PURPLE)
    arrow(ax, (7.0, 4.1), (4.9, 2.35), GREEN, "--")
    ax.text(5.15, 3.3, "v also feeds enc_z:\nz need not re-encode it", fontsize=8.2, color=GREEN, ha="right")
    arrow(ax, (8.7, 4.6), (9.6, 3.6), GREEN)
    arrow(ax, (8.7, 1.85), (9.6, 2.8), PURPLE)
    arrow(ax, (11.6, 3.2), (12.0, 3.2))

    ax.text(7.65, 3.72, "prior N(0, I)\nprice: β_v · KL(v), paid once", fontsize=8.4, color=GREEN, ha="center", va="top")
    ax.text(7.65, 0.85, "prior: LSTM predicts z_t from z_(t−1)\nprice: β_z · KL(z), paid every frame",
            fontsize=8.4, color=PURPLE, ha="center", va="top")

    ax.add_patch(FancyBboxPatch((9.5, 0.25), 4.3, 1.55, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=FILL[RED], ec=RED, lw=1.4))
    ax.text(11.65, 1.45, "loss = − ELBO", ha="center", fontsize=11, weight="bold", color=RED)
    ax.text(11.65, 0.95, "reconstruction (sum of 4800 terms)\n − β_v · KL(v) − β_z · KL(z)",
            ha="center", va="center", fontsize=9, color="#333333")

    ax.text(0.2, 0.55, "Swap (E2): decode v of window A with z of window B.\n"
                       "Ablation: the same network without v.", fontsize=9, color=GREY, va="center")

    fig.savefig(path, dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main(os.path.join(os.path.dirname(os.path.abspath(__file__)), "dsae_architecture.png"))
