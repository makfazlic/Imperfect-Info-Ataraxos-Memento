"""Compare matched Leduc checkpoints. All means weight information sets equally.

Action means include only states where that action is legal. Entropy, KL and
Jensen-Shannon divergence use natural logs. KL compares current to previous
saved policy, so the first checkpoint has no KL value.
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch

from .environment import GAME
from .evaluate import information_sets
from .model import ActorCritic

ACTIONS = ("fold", "check_call", "raise")
ALGORITHMS = ("ppo", "mmd")


def hand(info):
    # Standard two-player OpenSpiel Leduc: seat, six private bits, six public bits.
    # Adjacent card IDs share a rank. J/Q/K label ranks from low to high.
    private = "JQK"[info[2:8].argmax().item() // 2]
    board = info[8:14]
    public = "JQK"[board.argmax().item() // 2] if board.any() else ""
    group = "opening" if not public else ("pair" if private == public else "unpaired")
    return private, public, group


def checkpoints(folder):
    with (folder / "evaluation.csv").open(newline="") as file:
        scores = {int(r["games"]): float(r["exploitability"]) for r in csv.DictReader(file)}
    saved = {int(p.stem.removeprefix("model_")) for p in folder.glob("model_*.pt")}
    if not saved or saved != scores.keys():
        raise ValueError(f"Checkpoints and evaluation.csv must match in {folder}")
    return scores


def kl(log_p, log_q):
    return (log_p.exp() * (log_p - log_q)).sum().item()


@torch.inference_mode()
def analyze(root, seed, output):
    folders = [root / name / str(seed) for name in ALGORITHMS]
    scores = [checkpoints(folder) for folder in folders]
    if scores[0].keys() != scores[1].keys():
        raise ValueError("PPO and MMD must have the same checkpoint game counts.")

    states = information_sets()
    hands = [hand(state["info"]) for state in states.values()]
    groups = {cards: [i for i, h in enumerate(hands) if h == cards] for cards in sorted(set(hands))}
    model = ActorCritic(GAME).eval()
    previous = {}
    summary = []
    by_hand = []
    with (output / "states.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["games", "algorithm", "info_state", "private", "public", "group",
                         *ACTIONS, "entropy", "kl_previous", "js_ppo_mmd"])
        for games in sorted(scores[0]):
            policies = {}
            for name, folder in zip(ALGORITHMS, folders, strict=True):
                path = folder / f"model_{games}.pt"
                model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
                policies[name] = [model(s)[0].double().log_softmax(0) for s in states.values()]

            rows = {name: [] for name in ALGORITHMS}
            for i, (key, state) in enumerate(states.items()):
                p, q = policies["ppo"][i], policies["mmd"][i]
                mixture = torch.logaddexp(p, q) - math.log(2)
                js = (kl(p, mixture) + kl(q, mixture)) / 2
                for name in ALGORITHMS:
                    logp = policies[name][i]
                    entropy = -(logp.exp() * logp).sum().item()
                    drift = kl(logp, previous[name][i]) if previous else None
                    probs = [None] * len(ACTIONS)
                    for action, prob in zip(state["legal"].tolist(), logp.exp().tolist(), strict=True):
                        probs[action] = prob
                    writer.writerow([games, name, key, *hands[i], *probs, entropy, drift, js])
                    rows[name].append([*probs, entropy, drift, js])

            for name, score in zip(ALGORITHMS, scores, strict=True):
                data = np.asarray(rows[name], dtype=float)
                for cards, indices in groups.items():
                    subset = data[indices]
                    by_hand.append([games, name, *cards, len(indices),
                                    *np.nanmean(subset[:, :4], axis=0)])
                means = [np.nanmean(col) if np.isfinite(col).any() else None for col in data.T]
                summary.append(dict(zip(
                    ["games", "algorithm", *ACTIONS, "entropy", "kl_previous", "js_ppo_mmd",
                     "exploitability"],
                    [games, name, *means, score[games]], strict=True)))
            previous = policies

    with (output / "hands.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["games", "algorithm", "private", "public", "group", "states",
                         *ACTIONS, "entropy"])
        writer.writerows(by_hand)
    with (output / "summary.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    return summary


def paired_data(output, summary):
    """Align by information state, even if the CSV row order changes."""
    games = sorted({r["games"] for r in summary})
    index = {g: i for i, g in enumerate(games)}
    keys = {}
    with (output / "states.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            if int(row["games"]) == games[0] and row["algorithm"] == "ppo":
                keys[row["info_state"]] = (row["group"], row["private"])
    positions = {key: i for i, key in enumerate(keys)}
    probs = np.full((2, len(games), len(keys), 3), np.nan)
    seen = np.zeros(probs.shape[:-1], dtype=bool)
    with (output / "states.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            pos = (ALGORITHMS.index(row["algorithm"]), index[int(row["games"])],
                   positions[row["info_state"]])
            if seen[pos]:
                raise ValueError("Duplicate information state at a checkpoint")
            seen[pos] = True
            probs[pos] = [float(row[a]) if row[a] else np.nan for a in ACTIONS]
    legal = np.isfinite(probs[0, 0])
    if not seen.all() or not np.all(np.isfinite(probs) == legal):
        raise ValueError("All checkpoints must cover identical states and legal actions")
    return np.array(games), list(keys.values()), legal, np.nan_to_num(probs)


BLUE, ORANGE, INK = "#20599a", "#bb4918", "#24364c"


def training(output, summary, games, probs):
    """Total variation is the fraction of probability mass that must move."""
    def series(metric):
        values = {(r["algorithm"], r["games"]): r[metric] for r in summary}
        return np.array([[values[name, g] for g in games] for name in ALGORITHMS])

    scores = series("exploitability")
    gap = scores[1] - scores[0]
    movement = 50 * np.abs(np.diff(probs, axis=1)).sum(axis=-1).mean(axis=-1)
    distance = 50 * np.abs(probs[1] - probs[0]).sum(axis=-1).mean(axis=-1)
    disagree = 100 * (probs[0].argmax(-1) != probs[1].argmax(-1)).mean(axis=-1)
    with (output / "paired.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["games", "interval_hands", "ppo_exploitability", "mmd_exploitability",
                         "mmd_minus_ppo", "ppo_shift_pct", "mmd_shift_pct",
                         "between_policy_tv_pct", "different_top_action_pct"])
        for i, g in enumerate(games):
            interval = g - games[i-1] if i else None
            shifts = movement[:, i-1] if i else (None, None)
            writer.writerow([g, interval, *scores[:, i], gap[i], *shifts, distance[i], disagree[i]])

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)
    fig.subplots_adjust(left=.11, right=.96, top=.87, bottom=.16, hspace=.52)
    window = 5 if len(games) >= 15 else 1

    def curve(ax, x, y, color, label):
        if window > 1:
            ax.plot(x, y, color=color, alpha=.26, lw=1)
        trend = np.convolve(y, np.ones(window) / window, mode="valid")
        ax.plot(x[window-1:], trend, color=color, label=label, lw=2.3)

    fig.text(.11, .956, "Leduc poker   /   How the policies change", size=20, weight="bold")
    note = "Bold lines show trailing 5-checkpoint means. Faint lines show raw values." if window > 1 else "Raw checkpoint values."
    fig.text(.11, .92, f"Seed {output.name}   ·   {probs.shape[2]} equally weighted information sets   ·   {note}", color=INK)
    axes[0].axhline(0, color="#758295", lw=1)
    curve(axes[0], games, gap, INK, "MMD − PPO")
    for name, color, y in zip(ALGORITHMS, (BLUE, ORANGE), movement, strict=True):
        curve(axes[1], games[1:], y, color, name.upper())
    curve(axes[2], games, distance, "#6753a4", "Probability mass differing")
    curve(axes[2], games, disagree, "#008074", "Different top action")
    titles = ["Exploitability gap   /   Below zero favors MMD, above zero favors PPO",
              "Policy change since the previous checkpoint   /   Mean total variation",
              "How differently do the two policies play?"]
    for i, ax in enumerate(axes):
        ax.set_title(titles[i], loc="left", color=INK, weight="bold", pad=10)
        ax.set_ylabel("Chips per hand" if i == 0 else "Percent")
        ax.grid(axis="y", alpha=.22)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.margins(x=.01)
        if i:
            ax.set_ylim(bottom=0)
    axes[1].legend(frameon=False, ncol=2, loc="upper right")
    axes[2].legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.32))
    axes[-1].set_xlabel("Training hands")
    axes[-1].xaxis.set_major_formatter("{x:,.0f}")
    fig.savefig(output / "policy.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def decisions(output, games, hands, legal, probs):
    """Compare actions with the same alternatives and hand category."""
    # Fold is available only facing a bet. Raise is unavailable at the cap.
    contexts = [
        ("No bet", ~legal[:, 0], [(1, "Check"), (2, "Bet")]),
        ("Facing bet", legal[:, 0] & legal[:, 2], [(0, "Fold"), (1, "Call"), (2, "Raise")]),
        ("At cap", ~legal[:, 2], [(0, "Fold"), (1, "Call")]),
    ]
    categories = ["Opening J", "Opening Q", "Opening K", "Unpaired J", "Unpaired Q",
                  "Unpaired K", "Pair"]
    labels = np.array(["Pair" if group == "pair" else f"{group.title()} {rank}"
                       for group, rank in hands])
    # Exclude initialization. Assign checkpoints to thirds by hands, including the final hand.
    ends = games[-1] * np.arange(1, 4) / 3
    stages = [(games > start) & (games <= end) for start, end in zip([0, *ends[:-1]], ends)]
    matrices = []
    with (output / "decisions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["from_hand", "to_hand", "checkpoints", "context", "hand", "states",
                         "action", "ppo_pct", "mmd_pct", "mmd_minus_ppo_pp"])
        for stage in stages:
            if not stage.any():
                continue
            means = probs[:, stage].mean(axis=1) * 100
            matrix = []
            for category in categories:
                row = []
                for context, available, actions in contexts:
                    mask = available & (labels == category)
                    for action, label in actions:
                        p, m = means[:, mask, action].mean(axis=1)
                        row.append(m - p)
                        writer.writerow([games[stage][0], games[stage][-1], stage.sum(), context,
                                         category, mask.sum(), label, p, m, m - p])
                matrix.append(row)
            matrices.append((games[stage], np.array(matrix)))

    limit = max(1, max(np.abs(data).max() for _, data in matrices))
    fig, axes = plt.subplots(1, len(matrices), figsize=(5 * len(matrices) + 2, 5.6),
                             squeeze=False, sharey=True)
    fig.subplots_adjust(left=.13, right=.98, top=.70, bottom=.14, wspace=.12)
    fig.text(.13, .92, "Action probability gaps   /   MMD minus PPO", size=18, weight="bold")
    fig.text(.13, .85, "Percentage points    ·    Blue = PPO higher    ·    Orange = MMD higher", color=INK)
    cmap = LinearSegmentedColormap.from_list("gap", [BLUE, "#f7f9fc", ORANGE])
    for ax, (x, data) in zip(axes[0], matrices, strict=True):
        ax.imshow(data, cmap=cmap, vmin=-limit, vmax=limit, aspect="auto")
        ax.set_title(f"{x[0]:,} – {x[-1]:,} hands", pad=30, weight="bold")
        ax.set_yticks(range(len(categories)), categories)
        ax.set_xticks(range(7), [label for _, _, actions in contexts for _, label in actions])
        ax.tick_params(length=0)
        for center, (context, _, _) in zip((.5, 3, 5.5), contexts, strict=True):
            ax.text(center, 1.03, context, transform=ax.get_xaxis_transform(), ha="center")
        for edge in (1.5, 4.5):
            ax.axvline(edge, color="white", lw=3)
        for (i, j), value in np.ndenumerate(data):
            text = "0" if abs(value) < .05 else f"{value:+.1f}"
            ax.text(j, i, text, ha="center", va="center", fontsize=9,
                    color="white" if abs(value) > .64 * limit else INK)
        ax.spines[:].set_visible(False)
    fig.text(.13, .03, "Equal weight per state and checkpoint. Opening = before the public card. At cap = no raise left.", fontsize=9)
    fig.savefig(output / "decisions.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/leduc"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--from-csv", action="store_true", help="Reuse states.csv and summary.csv")
    args = parser.parse_args()
    output = args.root / "policy_analysis" / str(args.seed)
    output.mkdir(parents=True, exist_ok=True)
    if args.from_csv:
        with (output / "summary.csv").open(newline="") as file:
            summary = [dict(r, games=int(r["games"]), exploitability=float(r["exploitability"]))
                       for r in csv.DictReader(file)]
    else:
        torch.set_num_threads(1)
        summary = analyze(args.root, args.seed, output)
    games, hands, legal, probs = paired_data(output, summary)
    if len(games) < 2:
        parser.error("At least two checkpoints are required.")
    training(output, summary, games, probs)
    decisions(output, games, hands, legal, probs)
    print(output)


if __name__ == "__main__":
    main()
