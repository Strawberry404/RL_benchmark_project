"""One panel per seed (PPO vs policy gradient) plus the final scores side by side.

Usage: python compare.py      -> results/comparison_by_seed.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parent / "results"
SEEDS = range(5)
PPO_BATCH = 2048  # environment steps per PPO iteration
WINDOW = 20       # moving average for policy gradient, in episodes
METHODS = [  # label, file name, color
    ("PPO, lr=0.0003", "ppo_seed{}.npy", "tab:blue"),
    ("Policy gradient, lr=0.01", "vanilla_seed{}.npy", "tab:orange"),
    ("Policy gradient, lr=0.001", "vanilla_seed{}lr0.001.npy", "tab:green"),
]


def load(pattern, seed):
    """Return (environment steps so far, episode length)."""
    y = np.load(RESULTS / pattern.format(seed)).astype(float)
    if pattern.startswith("ppo"):
        return PPO_BATCH * np.arange(1, len(y) + 1), y
    return np.cumsum(y), y


def main():
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    panels = axes.flat
    finals = {label: [] for label, _, _ in METHODS}

    for ax, seed in zip(panels, SEEDS):
        for label, pattern, color in METHODS:
            steps, y = load(pattern, seed)
            finals[label].append(y[steps > 0.9 * steps[-1]].mean())
            if not pattern.startswith("ppo"):  # one point per episode, so smooth it
                k = min(WINDOW, len(y))
                y = np.convolve(y, np.ones(k) / k, mode="valid")
                steps = steps[k - 1:]
            ax.plot(steps / 1000, y, color=color, label=label)
            ax.plot(steps[-1] / 1000, y[-1], "o", color=color)  # where the run stopped
        ax.set_title(f"Seed {seed}")
        ax.set_xlabel("environment steps (thousands)")
        ax.set_ylabel("episode length")
        ax.set_ylim(0, 520)
        ax.grid(alpha=0.3)

    xmax = max(ax.get_xlim()[1] for ax in axes.flat[:len(SEEDS)])
    for ax in axes.flat[:len(SEEDS)]:
        ax.set_xlim(0, xmax)

    last = axes.flat[len(SEEDS)]
    width = 0.27
    for i, (label, _, color) in enumerate(METHODS):
        bars = last.bar(np.arange(len(SEEDS)) + (i - 1) * width, finals[label], width, color=color)
        last.bar_label(bars, fmt="%.0f", fontsize=8)
    last.set_title("Final score (mean over the last 10% of steps)")
    last.set_xticks(range(len(SEEDS)), [f"Seed {s}" for s in SEEDS])
    last.set_ylim(0, 540)

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(METHODS), frameon=False, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(RESULTS / "comparison_by_seed.png", dpi=150)

    for label, scores in finals.items():
        print(f"{label:28s}", "  ".join(f"{s:4.0f}" for s in scores))
    print("Saved results/comparison_by_seed.png")


if __name__ == "__main__":
    main()