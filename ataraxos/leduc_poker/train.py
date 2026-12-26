import argparse
import csv
import json
import random
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

import torch

from ..magnets import add_magnet_arguments, magnet_options

from .buffer import RolloutBuffer
from .config import TrainConfig
from .environment import GAME, PARAMETERS, RUN_DIR, SCORE, rollout
from .evaluate import evaluate
from .mmd import MMDConfig, MMDTrainer
from .model import ActorCritic
from .ppo import PPOConfig, PPOTrainer


def train(config: TrainConfig, algorithm: str, seed: int, output: Path, *, variant=None,
          magnet_coef=None, behavior_kl_coef=None, magnet_settings=None):
    run = output / (variant or algorithm) / str(seed)
    run.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    model = ActorCritic(GAME).eval()
    shuffle = random.Random(f"{seed}:shuffle")
    if algorithm == "ppo":
        trainer = PPOTrainer(model, config.ppo)
    else:
        settings = asdict(config.ppo)
        default_magnet = settings.pop("entropy_coef")
        if behavior_kl_coef is not None:
            settings["behavior_kl_coef"] = behavior_kl_coef
        magnet = default_magnet if magnet_coef is None else magnet_coef
        if (magnet_settings or {}).get("magnet") == "none":
            magnet = 0.0
        trainer = MMDTrainer(model, MMDConfig(**settings, magnet_coef=magnet, **(magnet_settings or {})))

    metadata = dict(
        algorithm=algorithm,
        variant=variant or algorithm,
        seed=seed,
        experiment=asdict(config),
        optimizer=asdict(trainer.config),
        torch=torch.__version__,
        open_spiel=version("open-spiel"),
        game=PARAMETERS,
    )
    (run / "config.json").write_text(json.dumps(metadata, indent=2) + "\n")
    with (
        (run / "evaluation.csv").open("w", newline="") as file,
        (run / "metrics.jsonl").open("w") as log,
    ):
        writer = csv.DictWriter(file, ["games", f"{SCORE}_vs_random", "entropy", "exploitability"])
        writer.writeheader()

        def checkpoint(games, update=0):
            scores = evaluate(model)
            writer.writerow({"games": games, **scores})
            file.flush()
            if update % 100 and games != config.games:
                return
            torch.save(model.state_dict(), run / f"model_{games}.pt")
            if algorithm == "mmd" and trainer.magnet is not None and trainer.magnet.name != "uniform":
                torch.save(trainer.magnet.state_dict(), run / f"magnet_{games}.pt")
            print(
                f"{variant or algorithm} seed={seed} games={games} "
                f"{SCORE}={scores[SCORE + '_vs_random']:+.4f} "
                f"exploitability={scores['exploitability']:.4f}",
                flush=True,
            )

        checkpoint(0)
        for update, start in enumerate(range(0, config.games, config.games_per_update), 1):
            end = min(start + config.games_per_update, config.games)
            buffer = RolloutBuffer(config.gae_lambda)
            rollout(model, buffer, seed, start, end)
            trainer.generator.manual_seed(shuffle.getrandbits(63))
            metrics = trainer.update(buffer)
            print(json.dumps(dict(update=update, games=end, **metrics), allow_nan=False), file=log, flush=True)
            if update % config.eval_every == 0 or end == config.games:
                checkpoint(end, update)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=["ppo", "mmd"], default="ppo")
    parser.add_argument("--variant")
    parser.add_argument("--entropy-coef", type=float)
    parser.add_argument("--magnet-coef", type=float)
    parser.add_argument("--behavior-kl-coef", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--games", type=int, default=TrainConfig.games)
    parser.add_argument("--games-per-update", type=int, default=TrainConfig.games_per_update)
    parser.add_argument("--eval-every", type=int, default=TrainConfig.eval_every)
    parser.add_argument("--output-dir", type=Path, default=Path("runs") / RUN_DIR)
    add_magnet_arguments(parser, openspiel=True)
    args = parser.parse_args()
    if min(args.games, args.games_per_update, args.eval_every) < 1:
        parser.error("Game counts and evaluation interval must be positive.")
    if args.algorithm == "ppo" and (args.magnet_coef is not None or args.behavior_kl_coef is not None or magnet_options(args)):
        parser.error("Magnetic coefficients require MMD.")
    if args.algorithm == "mmd" and args.entropy_coef is not None:
        parser.error("Use --magnet-coef for MMD.")
    if args.variant and (Path(args.variant).name != args.variant or args.variant == ".."):
        parser.error("Variant must be a single folder name.")
    ppo = PPOConfig() if args.entropy_coef is None else PPOConfig(entropy_coef=args.entropy_coef)
    config = TrainConfig(args.games, args.games_per_update, args.eval_every, ppo=ppo)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    train(config, args.algorithm, args.seed, args.output_dir, variant=args.variant,
          magnet_coef=args.magnet_coef, behavior_kl_coef=args.behavior_kl_coef, magnet_settings=magnet_options(args))


if __name__ == "__main__":
    main()
