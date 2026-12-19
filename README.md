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
