# MMD Implementation following the Ataraxos paper

The project is based on YGO-Bench. The `full_duel.py` file was modified to shuffle both decks before each duel. That was the only YGO-Bench file modified.

Most of the new code is in the `ataraxos/` folder.

Run PPO:
```bash
uv run python -m ataraxos.train
```

Run MMD-inspired PPO:
```bash
uv run python -m ataraxos.train_model --algorithm mmd
```

Both can run independently or in parallel.

Run the benchmark after training:
```bash
uv run python -m ataraxos.benchmark --plot
```

The benchmark evaluates saved checkpoints, and `analyze.py` handles the results and plots.
