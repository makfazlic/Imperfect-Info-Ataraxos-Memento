from itertools import product

from . import bulk_run

OUTPUT = bulk_run.OUTPUT.parent / "experiment_05_strength"
GAMES = ("goofspiel", "leduc_poker")
STRENGTHS = (0.001, 0.01, 0.05, 0.1, 0.2)
EXPERIMENTS = {
    f"mmd_{name}_alpha_{alpha:g}": ("mmd", {
        "magnet": name, "magnet-coef": alpha, "behavior-kl-coef": 0.1,
    })
    for alpha in STRENGTHS if alpha not in (0.01, 0.05)
    for name in bulk_run.MAGNETS
}


def main():
    jobs = [(game, variant, seed)
            for seed, game, variant in product(bulk_run.SEEDS, GAMES, EXPERIMENTS)]
    print(f"{len(jobs)} runs · {bulk_run.WORKERS} workers · {OUTPUT}", flush=True)
    bulk_run.main(root=OUTPUT, jobs=jobs, variants=EXPERIMENTS)


if __name__ == "__main__":
    main()
