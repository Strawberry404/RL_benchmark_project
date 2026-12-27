"""Train both algorithms on every seed, then draw one comparison plot.

Usage: python run_all.py
"""
import os
import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures without opening windows
import matplotlib.pyplot as plt
import numpy as np

SEEDS = range(5)
HERE = Path(__file__).resolve().parent


def train():
    env = {**os.environ, "MPLBACKEND": "Agg"}
    for script in ("ppo_cartpole.py", "vanilla_pg.py"):
        for seed in SEEDS:
            print(f"\n=== {script}, seed {seed} ===", flush=True)
            subprocess.run([sys.executable, script, str(seed)], cwd=HERE, env=env, check=True)


def compare():
    plt.figure(figsize=(9, 5))
    for i, seed in enumerate(SEEDS):
        v = np.load(HERE / f"vanilla_seed{seed}.npy")
        k = min(20, len(v))  # moving average over 20 episodes
        smooth = np.convolve(v, np.ones(k) / k, mode="valid")
        plt.plot(np.cumsum(v)[k - 1:], smooth, color="tab:orange", alpha=0.6,
                 label="policy gradient" if i == 0 else None)

        p = np.load(HERE / f"ppo_seed{seed}.npy")
        plt.plot(2048 * np.arange(1, len(p) + 1), p, color="tab:blue", alpha=0.6,
                 label="PPO" if i == 0 else None)

    plt.xlabel("environment steps")
    plt.ylabel("episode length")
    plt.title(f"CartPole-v1, {len(SEEDS)} seeds per method")
    plt.legend()
    plt.savefig(HERE / "comparison.png", dpi=150)
    print("\nSaved comparison.png")


if __name__ == "__main__":
    train()
    compare()