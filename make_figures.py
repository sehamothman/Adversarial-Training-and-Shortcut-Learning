"""Figures for the article and the README. Called by summarize.py."""
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

FIG = Path(__file__).resolve().parent / "figures"
STYLE = {"standard": ("Standard training", "#6B6B6B", "o", ":"),
         "fgsm": ("Trained on FGSM", "#C98A1B", "^", "--"),
         "pgd": ("Trained on PGD", "#1F4E79", "s", "-")}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def attack_figure(runs):
    """Accuracy against the size of the attack. Lines are means, thin lines are single runs."""
    fig, axes = plt.subplots(2, 1, figsize=(3.25, 4.1))
    titles = {"mnist": ("(a) MNIST", 0.3), "fashion": ("(b) Fashion-MNIST", 0.1)}
    for ax, (d, (title, eps)) in zip(axes, titles.items()):
        for method, (label, colour, marker, dash) in STYLE.items():
            curves = [r[method]["sweep"] for r in runs[d]]
            xs = [float(k) for k in curves[0]]
            for c in curves:
                ax.plot(xs, list(c.values()), color=colour, lw=0.6, alpha=0.35)
            ax.plot(xs, [st.mean(v) for v in zip(*(c.values() for c in curves))],
                    color=colour, marker=marker, ls=dash, ms=4, lw=1.4, label=label)
        ax.axvline(eps, color="#999999", lw=0.8)
        ax.set_title(title, loc="left")
        ax.set_ylim(-3, 103)
        ax.set_ylabel("Accuracy (%)")
        ax.grid(axis="y", color="#E6E6E6", lw=0.6)
    axes[1].set_xlabel("Largest allowed pixel change")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=2, handlelength=2.4)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(FIG / "attack_strength.png", dpi=400)
    plt.close(fig)


def shortcut_figure(runs, opponent):
    """Bars are means, dots are single runs."""
    methods = [("standard", "Standard", "#6B6B6B", ""), ("attacked data", "Attacked data", "#1F4E79", "//"),
               (opponent, "Opponent", "#B5402B", "")]
    tests = [("usual_background", "Usual\nbackground"), ("changed_background", "Changed\nbackground"),
             ("empty_follows_background", "Empty background\nread as its digit")]
    fig, ax = plt.subplots(figsize=(3.25, 2.7))
    for i, (key, label, colour, hatch) in enumerate(methods):
        for j, (test, _) in enumerate(tests):
            values = [r[key][test] for r in runs]
            x = j + (i - 1) * 0.27
            ax.bar(x, st.mean(values), 0.25, color=colour, alpha=0.75, hatch=hatch, edgecolor="white",
                   label=label if j == 0 else None)
            spread = [x + (k - (len(values) - 1) / 2) * 0.035 for k in range(len(values))]
            ax.scatter(spread, values, s=6, color="black", zorder=3, linewidths=0)
    ax.set_xticks(range(len(tests)), [t[1] for t in tests])
    ax.set_ylabel("Share of test images (%)")
    ax.set_ylim(0, 104)
    ax.grid(axis="y", color="#E6E6E6", lw=0.6)
    ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncols=3, columnspacing=1, handlelength=1.4)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(FIG / "shortcuts.png", dpi=400)
    plt.close(fig)


def example_figure(per_row=6):
    """What the shortcut data look like: training, changed background, empty background."""
    from src.data import load, paint
    g = torch.Generator().manual_seed(0)
    _, _, x, y = load("mnist")
    pick = torch.stack([(y == d).nonzero()[0, 0] for d in range(per_row)])
    digits = torch.arange(per_row)
    rows = [("Usual background", paint(x[pick], digits, g)),
            ("Changed background", paint(x[pick], (digits + 3) % 10, g)),
            ("Empty background", paint(torch.zeros(per_row, 1, 28, 28), digits, g))]
    fig, axes = plt.subplots(3, 1, figsize=(3.25, 2.35))
    for ax, (title, images) in zip(axes, rows):
        strip = torch.nn.functional.pad(images, (1, 1, 0, 0), value=1).permute(0, 2, 3, 1)
        ax.imshow(torch.cat(list(strip), 1).numpy(), interpolation="nearest")
        ax.set_title(title, loc="left", pad=4)
        ax.axis("off")
    fig.tight_layout(h_pad=0.3)
    fig.savefig(FIG / "shortcut_examples.png", dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    example_figure()
