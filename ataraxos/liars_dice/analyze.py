"""Plot one pair of Liar's Dice evaluation CSVs without loading models or OpenSpiel."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import StrMethodFormatter


def plot(ppo: Path, mmd: Path, output: Path):
    runs = [np.genfromtxt(path, names=True, delimiter=",", ndmin=1) for path in (ppo, mmd)]
    games = runs[0]["games"]
    if not np.array_equal(games, runs[1]["games"]) or np.any(np.diff(games) <= 0):
        raise ValueError("Expected matching checkpoints in increasing game order.")

    fig = plt.figure(figsize=(12, 8))
    grid = fig.add_gridspec(2, 2, left=.08, right=.96, top=.84, bottom=.10,
                            hspace=.58, wspace=.27, height_ratios=[1.2, 1])
    panels = [
        (grid[0, :], "exploitability", "Exploitability", "Payoff per game · lower is better"),
        (grid[1, 0], "reward_vs_random", "Payoff vs. random", "Payoff per game · higher is better"),
        (grid[1, 1], "entropy", "Policy entropy", "Nats"),
    ]
    styles = [("PPO", "#225BA8", "o-"), ("MMD", "#BC490D", "s--")]
    for position, metric, title, unit in panels:
        ax = fig.add_subplot(position)
        for run, (label, color, fmt) in zip(runs, styles, strict=True):
            ax.plot(games, run[metric], fmt, color=color, label=label, lw=2, ms=5)
        ax.set_title(title, loc="left", weight="bold", fontsize=14, pad=10)
        ax.set_title(unit, loc="right", fontsize=9, color="#475569", pad=10)
        ax.set_xlabel("Training games")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DEE5EC")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#475569")
        ax.margins(x=.025, y=.12)
        if metric == "exploitability":
            ax.legend(loc="upper right", frameon=False, ncol=2, fontsize=12)

    fig.text(.08, .938, "Liar's Dice   /   PPO vs. MMD", fontsize=21, weight="bold")
    fig.text(.08, .90, f"One run per algorithm   ·   {games[-1]:,.0f} training games   ·   "
             f"{len(games)} evaluations per run", color="#475569", fontsize=11)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--root", type=Path, default=Path("runs/liars_dice"))
    args = parser.parse_args()
    output = args.root / f"performance_{args.seed}.png"
    plot(args.root / "ppo" / str(args.seed) / "evaluation.csv",
         args.root / "mmd" / str(args.seed) / "evaluation.csv", output)
    print(output)


if __name__ == "__main__":
    main()
