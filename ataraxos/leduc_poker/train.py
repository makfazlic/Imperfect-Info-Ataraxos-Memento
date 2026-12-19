"""Matched CPU experiments for PPO and magnetic PPO."""

import argparse
import csv
import json
import random
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch

from .buffer import RolloutBuffer
from .config import TrainConfig
from .environment import GAME, play_hand
from .evaluate import evaluate
from .mmd import MMDConfig, MMDTrainer
from .model import ActorCritic
from .ppo import PPOTrainer


def train(config: TrainConfig, algorithm: str, seed: int, output: Path):
    run = output / algorithm / str(seed)
    run.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    model = ActorCritic(GAME).eval()
    shuffle = random.Random(f"{seed}:shuffle")
    if algorithm == "ppo":
        trainer = PPOTrainer(model, config.ppo)
    else:
        settings = asdict(config.ppo)
        magnet = settings.pop("entropy_coef")
        trainer = MMDTrainer(model, MMDConfig(**settings, magnet_coef=magnet))

    metadata = dict(
        algorithm=algorithm,
        seed=seed,
        experiment=asdict(config),
        optimizer=asdict(trainer.config),
        torch=torch.__version__,
        open_spiel=version("open-spiel"),
        game=GAME.get_parameters(),
    )
    (run / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (
        (run / "evaluation.csv").open("w", newline="") as file,
        (run / "metrics.jsonl").open("w") as log,
    ):
        writer = csv.DictWriter(file, ["games", "chips_vs_random", "entropy", "exploitability"])
        writer.writeheader()

        def checkpoint(games):
            scores = evaluate(model)
            writer.writerow({"games": games, **scores})
            file.flush()
            torch.save(model.state_dict(), run / f"model_{games}.pt")
            print(
                f"{algorithm} seed={seed} games={games} "
                f"chips={scores['chips_vs_random']:+.4f} "
                f"exploitability={scores['exploitability']:.4f}",
                flush=True,
            )

        checkpoint(0)
        for update, start in enumerate(range(0, config.games, config.games_per_update), 1):
            end = min(start + config.games_per_update, config.games)
            buffer = RolloutBuffer(config.gae_lambda)
            for hand in range(start, end):
                play_hand(model, buffer, seed, hand)
            # Reset by update so divergent trajectory lengths cannot shift future seeds.
            trainer.generator.manual_seed(shuffle.getrandbits(63))
            metrics = trainer.update(buffer)
            print(json.dumps(dict(update=update, games=end, **metrics), allow_nan=False), file=log)
            if update % config.eval_every == 0 or end == config.games:
                checkpoint(end)


def plot(output, algorithms, seeds):
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(13, 4), layout="constrained")
    labels = {
        "chips_vs_random": "Chips vs random / hand",
        "entropy": "Entropy (nats)",
        "exploitability": "Exploitability (chips / hand)",
    }
    for algorithm, color in zip(algorithms, ["#16649a", "#bc4826"], strict=False):
        runs = [
            np.atleast_1d(
                np.genfromtxt(
                    output / algorithm / str(seed) / "evaluation.csv", delimiter=",", names=True
                )
            )
            for seed in seeds
        ]
        for ax, (metric, title) in zip(axes, labels.items(), strict=True):
            values = np.stack([run[metric] for run in runs])
            games = runs[0]["games"]
            if len(seeds) > 1:
                ax.plot(games, values.T, color=color, alpha=0.22, linewidth=1)
            ax.plot(games, values.mean(axis=0), color=color, label=algorithm.upper(), marker=".")
            ax.set(title=title, xlabel="Training hands")
            ax.grid(alpha=0.2)
    axes[0].legend()
    fig.suptitle(f"OpenSpiel Leduc poker · mean over {len(seeds)} seed(s)")
    fig.savefig(output / "learning_curves.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["ppo", "mmd", "both"], default="both")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--games", type=int, default=TrainConfig.games)
    parser.add_argument("--games-per-update", type=int, default=TrainConfig.games_per_update)
    parser.add_argument("--eval-every", type=int, default=TrainConfig.eval_every)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/leduc"))
    args = parser.parse_args()
    if min(args.games, args.games_per_update, args.eval_every) < 1:
        parser.error("Game counts and evaluation interval must be positive.")
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= s < 2**32 for s in args.seeds):
        parser.error("Provide distinct unsigned 32-bit seeds.")
    algorithms = ["ppo", "mmd"] if args.algorithm == "both" else [args.algorithm]
    config = TrainConfig(args.games, args.games_per_update, args.eval_every)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for seed in args.seeds:
        for algorithm in algorithms:
            train(config, algorithm, seed, args.output_dir)
    plot(args.output_dir, algorithms, args.seeds)


if __name__ == "__main__":
    main()
