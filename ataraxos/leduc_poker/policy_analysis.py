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


def plot(summary, output):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained", sharex=True)
    metrics = [*ACTIONS, "entropy", "kl_previous", "js_ppo_mmd"]
    titles = ["Fold", "Check / call", "Raise", "Entropy", "KL to previous checkpoint", "PPO vs MMD · JS"]
    for ax, metric, title in zip(axes.flat, metrics, titles, strict=True):
        for name, style in (("ppo", "o-"), ("mmd", "s--")):
            paired = metric == "js_ppo_mmd"
            if paired and name == "mmd":
                continue
            rows = [r for r in summary if r["algorithm"] == name and r[metric] is not None]
            ax.plot([r["games"] for r in rows], [r[metric] for r in rows], style,
                    label=name.upper(), ms=3, color="#7353A6" if paired else None)
        ax.set_title(title)
        ax.set_ylabel("Mean probability when legal" if metric in ACTIONS else "Nats")
        ax.grid(alpha=0.2)
    axes[0, 0].legend()
    for ax in axes[1]:
        ax.set_xlabel("Training hands")
    fig.savefig(output / "policy.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/leduc"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    output = args.root / "policy_analysis" / str(args.seed)
    output.mkdir(parents=True, exist_ok=True)
    plot(analyze(args.root, args.seed, output), output)
    print(output)


if __name__ == "__main__":
    main()
