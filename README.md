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

Choose one command per run. PPO is the default.

```bash
uv run --extra leduc python -m ataraxos.leduc_poker.train --algorithm ppo --seed 42
uv run --extra leduc python -m ataraxos.leduc_poker.train --algorithm mmd --seed 42
```

Use the same seed and game count for paired comparisons. Shared defaults live
in `ataraxos/leduc_poker/config.py`. Each run saves checkpoints, settings,
metrics and exact evaluation scores under `runs/leduc/<algorithm>/<seed>/`.
Use a new `--output-dir` to repeat a run.

## Liar's Dice with OpenSpiel

The default game has two players, one six-sided die each, wild sixes and
perfect recall. Run each trainer separately with matching settings.

```bash
uv run --extra liars-dice python -m ataraxos.liars_dice.train --algorithm ppo --seed 43
uv run --extra liars-dice python -m ataraxos.liars_dice.train --algorithm mmd --seed 43
uv run --extra liars-dice python -m ataraxos.liars_dice.policy_comparison --seed 43
```

The default budget is 50,000 games per trainer. The default root is
`runs/liars_dice`. For a separate experiment use the same new `--output-dir`
on each trainer and pass that directory as `--root` for analysis.

As in Leduc, `analyze` plots the evaluation CSVs, `policy_comparison` compares
matched checkpoints and `policy_analysis` exports per-state probabilities.
Exact evaluation includes forced moves and reports payoff per game.
Behaviour comparisons exclude forced challenges. The action charts group bids
by quantity (one or two dice) and show challenges as “Liar”. In `states.csv`,
`bid_2_4` means a bid of two fours, `private` is the player's roll and
`public` is the last bid. The full bid sequence is in `info_state`.

## Goofspiel with OpenSpiel

Two players each hold cards 1–4. Prize cards appear in random order. Players
bid simultaneously with unused cards. The winner of each round is public and
opposing bids stay hidden. OpenSpiel's turn-based wrapper keeps pending bids
private. The final card plays automatically. The game pays +1 for a win,
0 for a draw and −1 for a loss. Four cards keep exact evaluation tractable.

Run separately from the repository root with matching seeds and budgets.

```bash
uv run --extra goofspiel python -m ataraxos.goofspiel.train --algorithm ppo --games 150000 --seed 43
uv run --extra goofspiel python -m ataraxos.goofspiel.train --algorithm mmd --games 150000 --seed 43
uv run --extra goofspiel python -m ataraxos.goofspiel.policy_comparison --seed 43
```

Outputs use `runs/goofspiel`. As in Liar's Dice, use `--output-dir` for a
different training root and `--root` for analysis. Use `analyze` to plot the
evaluation CSVs and `policy_analysis` for per-state probabilities and bid
differences by prize and round. Round-level charts count spent cards as
zero probability. State CSVs leave unavailable bids blank.
