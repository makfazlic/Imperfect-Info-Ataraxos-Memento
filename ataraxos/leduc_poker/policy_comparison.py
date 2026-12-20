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
    return summary, width


def plot(rows, width, output):
    games = [r["games"] for r in rows]
    for filename, panels in {
        "performance": [
            ("reward", "Expected reward vs random", "Chips / hand"),
            ("exploitability", "Exploitability · lower is better", "Chips / hand"),
            ("mmd_vs_ppo", "Head-to-head · positive favors MMD", "MMD chips / hand"),
        ],
        "behaviour": [
            ("entropy_pct", "Normalized entropy · 100% means uniform", "Percent"),
            ("action_variance", f"Action probability variance · trailing {width} checkpoints",
             "Probability squared"),
            ("agreement_pct", "Same most likely action in the same situation", "Percent of states"),
        ],
    }.items():
        fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True, layout="constrained")
        count = rows[0]["seeds"]
        note = "One paired seed" if count == 1 else f"{count} paired seeds · mean ± 1 SD across seeds"
        fig.suptitle(f"Leduc poker   /   {filename.capitalize()}     ·     {note}", weight="bold")
        for ax, (metric, title, unit) in zip(axes, panels, strict=True):
            paired = metric in ("mmd_vs_ppo", "agreement_pct")
            if metric == "mmd_vs_ppo":
                ax.axhline(0, color="#8692a2", lw=1)
            for name, color, style in [("ppo", "#195a9b", "-"), ("mmd", "#b74612", "--")]:
                key = metric if paired else f"{name}_{metric}"
                if paired:
                    color = "#08766c"
                y = np.array([r[key] for r in rows], dtype=float)
                ax.plot(games, y, style, color=color, label=name.upper(), marker=".", ms=3)
                if count > 1:
                    sd = np.sqrt(np.array([r[key + "_seed_variance"] for r in rows], dtype=float))
                    ax.fill_between(games, y - sd, y + sd, color=color, alpha=.13)
                if paired:
                    break
            ax.set_title(title, loc="left", weight="bold")
            ax.set_ylabel(unit)
            ax.grid(axis="y", alpha=.2)
            ax.spines[:].set_visible(False)
            ax.xaxis.set_major_formatter("{x:,.0f}")
        axes[0].legend(frameon=False, ncol=2)
        axes[-1].set_xlabel("Training hands")
        fig.savefig(output / f"{filename}.png", dpi=180)
        plt.close(fig)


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
