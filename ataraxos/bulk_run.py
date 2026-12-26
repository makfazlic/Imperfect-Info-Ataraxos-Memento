from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import argparse
import fcntl
import os
import subprocess
import sys
from datetime import datetime
from itertools import product

ROOT = Path(__file__).resolve().parent
GAMES = ("leduc_poker", "liars_dice", "goofspiel")
FILES = "__init__ buffer config encoder environment evaluate mmd model ppo train".split()

SETUP = {
    "leduc_poker": b"""# LOAD GAME
GAME = pyspiel.load_game("leduc_poker")""",
    "liars_dice": b"""# LOAD GAME
GAME = pyspiel.load_game("liars_dice")
ACTIONS = tuple(f"bid_{n}_{f}" for n in (1, 2) for f in range(1, 7)) + ("liar",)""",
    "goofspiel": b"""
# LOAD GAME
PARAMETERS = dict(players=2, num_cards=4, imp_info=True, points_order="random",
                  returns_type="win_loss")
GAME = pyspiel.convert_to_turn_based(pyspiel.load_game("goofspiel", PARAMETERS))
ACTIONS = tuple(f"bid_{i + 1}" for i in range(GAME.num_distinct_actions()))""",
}

EXPERIMENT = "experiment_03_magnets"

# Yu-Gi-Oh increments the seed per attempt and reserves 100000 for evaluation.
SEEDS = (42, 200_042, 400_042, 600_042, 800_042)
WORKERS = 4

OUTPUT = ROOT.parent / "runs" / EXPERIMENT

EXPERIMENTS = {
    "ppo": ("ppo", {}),
    **{f"mmd_{name}": ("mmd", {"magnet": name, "magnet-coef": 0.01, "behavior-kl-coef": 0.1})
       for name in ("uniform", "initial", "ema", "lagged")},
}

INCLUDE_YUGIOH = True

OPENSPIEL_CONFIG = {
    "games": 500_000,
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
    game = path.parent.name
    if path.stem == "environment":
        newline = b"\r\n" if b"\r\n" in data else b"\n"
        setup = SETUP[game].replace(b"\n", newline)
        if setup not in data:
            raise ValueError("unexpected game setup")
        data = data.replace(setup, b"# GAME", 1)
        name = dict(leduc_poker=b"cards", liars_dice=b"rolls", goofspiel=b"prizes")[game]
        return data.replace(name + b", weights", b"outcomes, weights")
    if path.stem in ("evaluate", "train"):
        label = b"chips" if game == "leduc_poker" else b"reward"
        data = data.replace(label + b"_vs_random", b"score_vs_random")
        data = data.replace(b'f"' + label + b'=', b'f"score=')
    if path.stem == "train":
        folder = "leduc" if game == "leduc_poker" else game
        data = data.replace(f'Path("runs/{folder}")'.encode(), b'Path("runs/game")')
        if game == "goofspiel":
            data = data.replace(b"GAME, PARAMETERS, play_hand", b"GAME, play_hand")
            data = data.replace(b"game=PARAMETERS,", b"game=GAME.get_parameters(),")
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


def train_game(game, variant, seed):
    directory = OUTPUT / ("yugioh_10000" if game == "yugioh" else game)
    run = directory / variant / str(seed)
    algorithm, coefficients = EXPERIMENTS[variant]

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


def run_jobs(yugioh_only=False):
    jobs = []
    if INCLUDE_YUGIOH or yugioh_only:
        jobs.extend(product(("yugioh",), EXPERIMENTS, SEEDS))
    games = sorted(GAMES, key=lambda game: game != "goofspiel")
    if not yugioh_only:
        jobs.extend(product(games, EXPERIMENTS, SEEDS))
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futures = {pool.submit(train_game, *job): job for job in jobs}
        failed = []
        for future in as_completed(futures):
            if future.exception():
                failed.append(futures[future])
                print(f"[FAILED] {futures[future]}: {future.exception()}", flush=True)
        if failed:
            raise SystemExit(f"Failed runs: {failed}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--yugioh-updates", type=int, help="Only Yu-Gi-Oh, total updates per model and seed")
    updates = parser.parse_args().yugioh_updates
    if updates is not None:
        if not 100 <= updates <= 5000 or updates % YUGIOH_CONFIG['checkpoint-every']:
            parser.error("Choose a multiple of 100 up to 5000 updates")
        YUGIOH_CONFIG["updates"] = updates
    check_files()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / ".bulk.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Bulk training already running in {OUTPUT}") from None
        run_jobs(yugioh_only=updates is not None)
    print("All training experiments completed.")


if __name__ == "__main__":
    main()
