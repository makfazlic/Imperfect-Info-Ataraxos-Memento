from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import fcntl
import os
import subprocess
import sys
from datetime import datetime
from itertools import product

ROOT = Path(__file__).resolve().parent
GAMES = ("leduc_poker", "liars_dice", "goofspiel")
FILES = "__init__ buffer config encoder environment evaluate mmd model ppo train".split()

EXPERIMENT = "experiment_04_openspiel"

# Yu-Gi-Oh increments the seed per attempt and reserves 100000 for evaluation.
SEEDS = (42, 200_042, 400_042, 600_042, 800_042, 1_000_042, 1_200_042)
WORKERS = 4

OUTPUT = ROOT.parent / "runs" / EXPERIMENT

INCLUDE_YUGIOH = False
MAGNETS = ("uniform", "initial", "ema", "lagged", "arithmetic", "geometric")
EXPERIMENTS = {
    "ppo": ("ppo", {}),
    "mmd_none": ("mmd", {"magnet": "none", "magnet-coef": 0.0, "behavior-kl-coef": 0.1}),
}
for alpha, suffix in ((0.01, ""), (0.05, "_005")):
    for name in MAGNETS:
        EXPERIMENTS[f"mmd_{name}{suffix}"] = ("mmd", {
            "magnet": name, "magnet-coef": alpha, "behavior-kl-coef": 0.1,
        })
YUGIOH_VARIANTS = ("ppo", "mmd_uniform", "mmd_initial", "mmd_ema", "mmd_lagged")

OPENSPIEL_CONFIG = {
    "games": 1_000_000,
    "games-per-update": 256,
    "eval-every": 20,
}

YUGIOH_CONFIG = {
    "updates": 5_000,
    "max-attempts-per-update": 16,
    "duels-per-update": 2,
    "checkpoint-every": 100,
}


def comparable(path):
    data = path.read_bytes()
    if path.stem == "environment":
        start = data.index(b"\nGAME =") if path.parent.name != "goofspiel" else data.index(b"\nPARAMETERS =")
        end = data.index(b"@cache", start)
        return data[:start] + data[end:]
    return data


def check_files():
    errors = []
    for name in FILES:
        groups = {}
        for game in GAMES:
            path = ROOT / game / f"{name}.py"
            try:
                groups.setdefault(comparable(path), []).append(game)
            except (OSError, ValueError) as exc:
                errors.append(f"{game}/{path.name}: {exc}")
        if len(groups) > 1:
            variants = " vs ".join(", ".join(games) for games in groups.values())
            errors.append(f"{name}.py differs: {variants}")
    if errors:
        raise SystemExit("\n".join(errors))


def train_game(game, variant, seed, *, root=None, variants=None):
    directory = (root or OUTPUT) / ("yugioh_10000" if game == "yugioh" else game)
    run = directory / variant / str(seed)
    algorithm, coefficients = (variants or EXPERIMENTS)[variant]

    if game == "yugioh":
        config = {**YUGIOH_CONFIG, **coefficients}
        final = run / "checkpoints" / f"update_{config['updates']:04d}.pt"
    else:
        config = {**OPENSPIEL_CONFIG, "variant": variant, **coefficients}
        final = run / f"model_{config['games']}.pt"

    if (run / "completed").exists() and final.is_file() and final.stat().st_size:
        print(f"[SKIP] {game} | {variant} | seed={seed}")
        return

    if game == "yugioh":
        (run / "completed").unlink(missing_ok=True)
    elif run.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run.rename(run.with_name(f"{seed}_interrupted_{timestamp}"))

    output = run if game == "yugioh" else directory

    command = [
        sys.executable,
        "-m",
        f"ataraxos.{game}.train",
        "--algorithm", algorithm,
        "--seed", str(seed),
        "--output-dir", str(output),
    ]

    if game == "yugioh":
        command.append("--resume")
    for key, value in config.items():
        command.extend([f"--{key}", str(value)])

    print(f"[TRAIN] {game} | {variant} | seed={seed}", flush=True)

    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", TERM="dumb")
    subprocess.run(command, cwd=ROOT.parent, check=True, env=env)

    if not final.is_file() or final.stat().st_size == 0:
        raise RuntimeError(f"Missing final checkpoint: {final}")

    (run / "completed").touch()


def run_jobs():
    jobs = []
    if INCLUDE_YUGIOH:
        jobs.extend(product(("yugioh",), YUGIOH_VARIANTS, SEEDS))
    jobs.extend((game, variant, seed) for seed, game, variant in product(SEEDS, GAMES, EXPERIMENTS))
    execute(jobs, train_game)


def execute(jobs, train):
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(train, *job): job for job in jobs}
        failed = []
        for future in as_completed(futures):
            if future.exception():
                failed.append(futures[future])
                print(f"[FAILED] {futures[future]}: {future.exception()}", flush=True)
        if failed:
            raise SystemExit(f"Failed runs: {failed}")


def main(*, root=None, jobs=None, variants=None):
    from functools import partial

    root = root or OUTPUT
    check_files()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".bulk.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Bulk training already running in {root}") from None
        if jobs is None:
            run_jobs()
        else:
            execute(jobs, partial(train_game, root=root, variants=variants))
    print("All training experiments completed.")


if __name__ == "__main__":
    main()
