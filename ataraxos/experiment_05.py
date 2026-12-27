import csv
import fcntl
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from time import monotonic

from .bulk_run import EXPERIMENTS, ROOT

OUTPUT = ROOT.parent / "runs" / "experiment_05_yugioh"
SEEDS = (42, 200_042, 400_042)
VARIANTS = ("ppo", "mmd_none") + tuple(
    name for name, (_, opts) in EXPERIMENTS.items()
    if opts.get("magnet") in ("uniform", "initial", "ema", "lagged")
)
STAGES = (600, 1200)
WORKERS = 4
MAX_HOURS = 60


def train_and_test(variant, seed, updates):
    from .yugioh.config import TrainConfig
    from .yugioh.train import train

    algorithm, options = EXPERIMENTS[variant]
    settings = {}
    if algorithm == "mmd":
        magnet = "uniform" if variant == "mmd_none" else options["magnet"]
        settings = dict(magnet_coef=options["magnet-coef"],
                        behavior_kl_coef=options["behavior-kl-coef"],
                        magnet_settings={"magnet": magnet})
    folder = OUTPUT / variant / str(seed)
    config = TrainConfig(seed=seed, output_dir=str(folder), updates=updates,
                         checkpoint_every=50, duels_per_update=2, max_attempts_per_update=32,
                         eval_duels=30, save_replays=False)
    train(config, algorithm=algorithm, resume=True, **settings)

    from .bulk_plot import evaluate_checkpoint

    checkpoint = folder / "checkpoints" / f"update_{updates:04d}.pt"
    evaluate_checkpoint(checkpoint, updates * config.duels_per_update)


def summarize():
    rows = []
    for variant, seed in product(VARIANTS, SEEDS):
        path = OUTPUT / variant / str(seed) / "evaluation.csv"
        if path.exists():
            with path.open() as file:
                for row in csv.DictReader(file):
                    row.pop("signature")
                    rows.append(dict(variant=variant, seed=seed, **row))
    if rows:
        with (OUTPUT / "results.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)


def run():
    deadline = monotonic() + MAX_HOURS * 3600
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", TERM="dumb", MPLBACKEND="Agg")

    def launch(job):
        seed, variant, updates = job
        remaining = deadline - monotonic()
        if remaining <= 0:
            return job
        print(f"[RUN] {variant} seed={seed} target={2 * updates} duels", flush=True)
        command = [sys.executable, "-m", "ataraxos.experiment_05", variant, str(seed), str(updates)]
        try:
            subprocess.run(command, cwd=ROOT.parent, env=env, timeout=remaining, check=True)
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as error:
            print(f"[INCOMPLETE] {job}: {error}", flush=True)
            return job

    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for stage in STAGES:
            jobs = product(SEEDS, VARIANTS, (stage,))
            failed = [job for job in pool.map(launch, jobs) if job]
            summarize()
            if failed:
                raise SystemExit(f"Unfinished jobs: {failed}. Rerun to resume.")
            print(f"Finished {2 * stage} duels per run. See {OUTPUT / 'results.csv'}", flush=True)


def main():
    if len(sys.argv) == 4:
        train_and_test(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".bulk.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run()


if __name__ == "__main__":
    main()
