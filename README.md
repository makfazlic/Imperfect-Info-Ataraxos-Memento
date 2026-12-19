# MMD Implementation following the Ataraxos paper

The project is based on YGO-Bench. The `full_duel.py` file was modified to shuffle both decks before each duel. That was the only YGO-Bench file modified.

Most of the new code is in the `ataraxos/` folder.

From the repository root, run `uv run ygo-bench setup` once to build the duel engine and prepare its data.

Run PPO:
```bash
uv run python -m ataraxos.yugioh.train
```

Run MMD-inspired PPO:
```bash
uv run python -m ataraxos.yugioh.train_model --algorithm mmd
```

Both can run independently or in parallel.

Run the benchmark after training:
```bash
uv run python -m ataraxos.yugioh.benchmark --ppo runs/ppo_baseline --mmd runs/mmd_baseline --plot
```

The benchmark evaluates saved checkpoints, and `analyze.py` handles the results and plots.

## Leduc poker with OpenSpiel

Run from the repository root. Leduc does not require the Yu-Gi-Oh! engine setup.

```bash
uv run --extra leduc python -m ataraxos.leduc_poker.train --algorithm both --seeds 42 43 44 --games 50000
```

Use `--algorithm ppo` or `--algorithm mmd` for one trainer. Choose a fresh
`--output-dir` for each invocation. The default is `runs/leduc`.

Each seed pairs initial weights, per-hand deals, action sampling streams and
per-update shuffle seeds. The shared settings are in `ataraxos/leduc_poker/config.py`.
The budget counts hands per algorithm per seed. Different play can produce
different numbers of decisions and optimizer steps, recorded in `metrics.jsonl`.
MMD here is the existing magnetic PPO variant with a uniform magnet and a
behavior KL penalty.

Each algorithm and seed gets checkpoints, `config.json` and `evaluation.csv`.
Compare final exploitability within each seed pair (lower is better).
OpenSpiel evaluates the full game tree. Chips against uniform random play
are averaged over both seats. Entropy weights each information set equally.
`learning_curves.png` shows individual seeds and their mean.
