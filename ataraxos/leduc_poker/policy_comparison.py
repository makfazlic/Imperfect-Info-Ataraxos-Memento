"""Compare matched Leduc checkpoints without training.

Reward and exploitability come from evaluation.csv. Head-to-head reward is
MMD's exact payoff averaged over seats. Behaviour weights information sets
equally, regardless of how often a policy visits them. Normalized entropy
divides each state's entropy by log(number of legal actions).

Temporal variance is population variance of each legal action probability
over a trailing checkpoint window, averaged over actions then states.
It includes learning trends. Seed variance is sample variance across runs
at a fixed checkpoint and is unavailable for a single seed.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyspiel
import torch

from .environment import GAME
from .evaluate import information_sets
from .model import ActorCritic

NAMES = ("ppo", "mmd")
ACTIONS = ("fold", "check_call", "raise")


def save(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read_run(folder, name, seed):
    config = json.loads((folder / "config.json").read_text())
    if config["algorithm"] != name or config["seed"] != seed:
        raise ValueError(f"Unexpected algorithm or seed in {folder}")
    with (folder / "evaluation.csv").open(newline="") as file:
        scores = {int(r["games"]): r for r in csv.DictReader(file)}
    saved = {int(p.stem.removeprefix("model_")) for p in folder.glob("model_*.pt")}
    if len(saved) < 2 or saved != scores.keys():
        raise ValueError(f"Expected at least two checkpoints matching evaluation.csv in {folder}")
    return (config["experiment"], config["game"], sorted(saved)), scores


def policy(model, path, states):
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    table = {}
    probs = np.zeros((len(states), GAME.num_distinct_actions()))
    for i, (key, state) in enumerate(states.items()):
        logits, _ = model(state)
        p = logits.double().softmax(0).tolist()
        actions = state["legal"].tolist()
        probs[i, actions] = p
        table[key] = list(zip(actions, p, strict=True))
    return pyspiel.TabularPolicy(table), probs


def head_to_head(ppo, mmd):
    root = GAME.new_initial_state()
    first = pyspiel.expected_returns(root, [mmd, ppo], -1, True)[0]
    second = pyspiel.expected_returns(root, [ppo, mmd], -1, True)[1]
    return (first + second) / 2


@torch.inference_mode()
def compare(root, seeds, window, output):
    states = information_sets()
    keys = list(states)
    counts = np.array([len(s["legal"]) for s in states.values()])
    legal = np.zeros((len(states), len(ACTIONS)), dtype=bool)
    for j, state in enumerate(states.values()):
        legal[j, state["legal"].tolist()] = True
    menus = [(label, actions, np.all(legal == mask, axis=1))
             for label, actions, mask in MENUS]
    model = ActorCritic(GAME).eval()
    reference = None
    rows = []
    ranked = []
    for seed in seeds:
        folders = {name: root / name / str(seed) for name in NAMES}
        scores = {}
        for name, folder in folders.items():
            settings, scores[name] = read_run(folder, name, seed)
            if reference is None:
                reference = settings
            if settings != reference:
                raise ValueError(f"Unmatched experiment, game or checkpoints in {folder}")

        games = reference[2]
        width = min(window, len(games))
        history = {name: [] for name in NAMES}
        for i, g in enumerate(games):
            row = dict(seed=seed, games=g)
            policies = {}
            for name, folder in folders.items():
                policies[name], p = policy(model, folder / f"model_{g}.pt", states)
                history[name].append(p)
                for context, actions, mask in menus:
                    for action, label in actions:
                        row[f"{name}_{context}_{label}_pct"] = 100 * p[mask, action].mean()
                score = scores[name][g]
                row[f"{name}_reward"] = float(score["chips_vs_random"])
                row[f"{name}_exploitability"] = float(score["exploitability"])
                entropy = -(p * np.log(np.where(p > 0, p, 1))).sum(axis=1)
                row[f"{name}_entropy_pct"] = 100 * np.mean(entropy / np.log(counts))
                variance = None
                if i + 1 >= width:
                    per_action = np.var(history[name][-width:], axis=0)
                    variance = np.mean(per_action.sum(axis=1) / counts)
                row[f"{name}_action_variance"] = variance

            row["mmd_vs_ppo"] = head_to_head(policies["ppo"], policies["mmd"])
            # Ties use the lowest legal action ID.
            a, b = (history[name][-1].argmax(axis=1) for name in NAMES)
            row["agreement_pct"] = 100 * np.mean(a == b)
            rows.append(row)

        for name in NAMES:
            # Rank situations by their largest local variance,
            # retaining the checkpoint interval for follow-up inspection.
            series = np.asarray(history[name])
            windows = np.lib.stride_tricks.sliding_window_view(series, width, axis=0)
            variances = windows.var(axis=-1)
            for j, key in enumerate(keys):
                for action in states[key]["legal"].tolist():
                    start = int(variances[:, j, action].argmax())
                    values = windows[start, j, action]
                    ranked.append(dict(seed=seed, algorithm=name, action=ACTIONS[action],
                                       start=games[start], end=games[start + width - 1],
                                       variance=values.var(), sd_pp=100 * values.std(),
                                       min_pct=100 * values.min(), max_pct=100 * values.max(),
                                       info_state=key))
        print(f"Compared {len(games)} checkpoints for seed {seed}", flush=True)

    save(output / "checkpoints.csv", rows)
    save(output / "volatile_actions.csv", sorted(ranked, key=lambda r: -r["variance"]))
    summary = [dict(games=g, seeds=len(seeds)) for g in games]
    for metric in sorted(rows[0].keys() - {"games", "seed"}):
        values = np.array([r[metric] for r in rows], dtype=float).reshape(len(seeds), -1)
        for record, column in zip(summary, values.T, strict=True):
            available = np.isfinite(column).all()
            record[metric] = column.mean() if available else None
            record[metric + "_seed_variance"] = (
                column.var(ddof=1) if available and len(seeds) > 1 else None
            )
    save(output / "summary.csv", summary)
    stages = []
    for i, stage in enumerate(("early", "middle", "late")):
        # Equal thirds of the hand budget, excluding the untrained policy.
        part = [r for r in summary if i * games[-1] < 3 * r["games"] <= (i + 1) * games[-1]]
        for metric in ("reward", "exploitability", "entropy_pct", "action_variance"):
            valid = [r for r in part if r[f"ppo_{metric}"] is not None
                     and r[f"mmd_{metric}"] is not None]
            if valid:
                ppo, mmd = (np.mean([r[f"{name}_{metric}"] for r in valid]) for name in NAMES)
                stages.append(dict(stage=stage, metric=metric, checkpoints=len(valid),
                                   ppo=ppo, mmd=mmd, mmd_minus_ppo=mmd - ppo))
    save(output / "stages.csv", stages)
    return summary, width


# Each distribution uses identical legal choices and sums to 100%.
MENUS = [
    ("opening_bet", [(1, "check"), (2, "bet")], [False, True, True]),
    ("facing_bet", [(0, "fold"), (1, "call"), (2, "raise")], [True, True, True]),
    ("raise_cap", [(0, "fold"), (1, "call")], [True, True, False]),
]
COLORS = ("#195a9b", "#bc490e")


def figure(title, unit, note):
    fig, ax = plt.subplots(figsize=(9, 4.8), layout="constrained")
    ax.set_title(title, loc="left", weight="bold", fontsize=15, pad=28)
    ax.text(0, 1.025, note, transform=ax.transAxes, color="#455567", fontsize=10)
    ax.set_ylabel(unit)
    ax.set_axisbelow(True)
    ax.grid(axis="y", alpha=.2)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    return fig, ax


def finish(fig, ax, path):
    ax.legend(frameon=False, ncol=2, loc="lower right", bbox_to_anchor=(1, 1.06))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot(rows, width, output):
    games = [r["games"] for r in rows]
    n = rows[0]["seeds"]
    note = "One paired seed" if n == 1 else f"{n} paired seeds · shading shows ±1 SD across seeds"
    for metric, title, unit in [
        ("reward", "Reward against uniform random play", "Chips per hand"),
        ("exploitability", "Exploitability · lower is better", "Chips per hand"),
        ("entropy_pct", "Normalized entropy", "Percent of maximum"),
        ("action_variance", f"Action variance · {width} checkpoints", "Probability squared"),
    ]:
        fig, ax = figure(title, unit, note)
        for name, color in zip(NAMES, COLORS, strict=True):
            key = f"{name}_{metric}"
            y = np.array([r[key] for r in rows], dtype=float)
            if n > 1:
                sd = np.sqrt(np.array([r[key + "_seed_variance"] for r in rows], dtype=float))
                ax.fill_between(games, y - sd, y + sd, color=color, alpha=.12)
            # If only one full variance window exists, show a single point.
            marker = "o" if np.isfinite(y).sum() == 1 else None
            ax.plot(games, y, color=color, label=name.upper(), lw=2, marker=marker)
        ax.set_xlabel("Training hands")
        ax.xaxis.set_major_formatter("{x:,.0f}")
        finish(fig, ax, output / f"{metric}.png")

    # Keep the three choice sets separate to avoid merging checks with calls.
    last = rows[-1]
    fig, ax = figure("Final action probabilities", "Mean probability (%)",
                     f"{games[-1]:,} hands · {n} seed(s) · equal weight per information set")
    x = np.array([0, 1, 2.6, 3.6, 4.6, 6.2, 7.2])
    keys = [(context, label) for context, actions, _ in MENUS for _, label in actions]
    for name, color, offset in zip(NAMES, COLORS, (-.2, .2), strict=True):
        values = [last[f"{name}_{context}_{label}_pct"] for context, label in keys]
        bars = ax.bar(x + offset, values, .38, color=color, label=name.upper())
        ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
    ax.set_xticks(x, [label.title() for _, label in keys])
    ax.set_ylim(0, 112)
    for center, title in [(0.5, "No bet"), (3.6, "Facing a bet"), (6.7, "Raise cap reached")]:
        ax.text(center, -.13, title, transform=ax.get_xaxis_transform(), ha="center", weight="bold")
    finish(fig, ax, output / "actions.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/leduc"))
    parser.add_argument("--seeds", "--seed", type=int, nargs="+", default=[42])
    parser.add_argument("--window", type=int, default=5)
    args = parser.parse_args()
    if args.window < 2 or len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds and a window of at least two checkpoints.")
    torch.set_num_threads(1)
    output = args.root / "policy_comparison" / "_".join(map(str, args.seeds))
    output.mkdir(parents=True, exist_ok=True)
    rows, width = compare(args.root, args.seeds, args.window, output)
    plot(rows, width, output)
    print(output)


if __name__ == "__main__":
    main()
