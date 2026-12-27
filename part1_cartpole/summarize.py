"""Read the saved runs, fill the results table in README.md and draw results/comparison.png.

Usage: python summarize.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SEEDS = range(5)
PPO_BATCH = 2048
RUNS = [  # label, file name, color
    ("PPO, lr=0.0003", "ppo_seed{}.npy", "tab:blue"),
    ("Policy gradient, lr=0.01", "vanilla_seed{}.npy", "tab:orange"),
    ("Policy gradient, lr=0.001", "vanilla_seed{}lr0.001.npy", "tab:green"),
]


def load(pattern, seed):
    """Return (environment steps so far, episode length) for one run."""
    y = np.load(RESULTS / pattern.format(seed)).astype(float)
    steps = PPO_BATCH * np.arange(1, len(y) + 1) if pattern.startswith("ppo") else np.cumsum(y)
    return steps, y


def final_score(steps, y):
    """Mean episode length over the last 10% of the environment steps."""
    return y[steps > 0.9 * steps[-1]].mean()


def main():
    rows = ["| Method | " + " | ".join(f"Seed {s}" for s in SEEDS) + " |",
            "|---" * (len(SEEDS) + 1) + "|"]
    fig, axes = plt.subplots(1, len(RUNS), figsize=(13, 4), sharey=True)
    for ax, (label, pattern, color) in zip(axes, RUNS):
        cells = []
        for seed in SEEDS:
            steps, y = load(pattern, seed)
            cells.append(f"{final_score(steps, y):.0f} ({steps[-1] / 1000:.0f}k)")
            if not pattern.startswith("ppo"):  # one point per episode: average over 20
                k = min(20, len(y))
                y = np.convolve(y, np.ones(k) / k, mode="valid")
                steps = steps[k - 1:]
            ax.plot(steps, y, color=color, alpha=0.6)
        ax.set_title(label)
        ax.set_xlabel("environment steps")
        ax.set_ylim(0, 520)
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    axes[0].set_ylabel("episode length")
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png", dpi=150)

    table = "\n".join(rows) + ("\n\nMean episode length over the last 10% of training (500 is the maximum). "
                               "In brackets: how many environment steps the run played.")
    print(table)

    readme = HERE / "README.md"
    text = readme.read_text(encoding="utf-8")
    start, end = "<!-- RESULTS:START -->", "<!-- RESULTS:END -->"
    before, rest = text.split(start)
    after = rest.split(end)[1]
    readme.write_text(f"{before}{start}\n{table}\n{end}{after}", encoding="utf-8")


if __name__ == "__main__":
    main()