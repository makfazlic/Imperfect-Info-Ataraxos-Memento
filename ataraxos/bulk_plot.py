import csv
from statistics import mean, stdev
from hashlib import sha256
import json
from pathlib import Path

import matplotlib.pyplot as plt

from .bulk_run import OUTPUT as EXPERIMENT, SEEDS, YUGIOH_CONFIG, INCLUDE_YUGIOH, YUGIOH_VARIANTS

YGO = EXPERIMENT / "yugioh_10000"
SHOW_PLOTS = False
MODELS = {
    "ppo": ("PPO", "#2066bc", "-"),
    "mmd_uniform": ("Uniform", "#008462", "--"),
    "mmd_initial": ("Initial", "#bc6000", ":"),
    "mmd_ema": ("EMA", "#ba2554", "-."),
    "mmd_lagged": ("Lagged", "#7849ae", "-"),
    "mmd_arithmetic": ("Arithmetic", "#0284a4", "-."),
    "mmd_geometric": ("Geometric", "#985133", "--"),
    "mmd_none": ("No magnet", "#374151", ":"),
}
KL = "KL divergence · 20-update rolling mean"


def read(path):
    if not path.exists():
        print(f"Missing {path}")
        return []
    with path.open() as f:
        lines = (line for line in f if line.endswith("\n"))
        if path.suffix == ".csv":
            return list(csv.DictReader(lines))
        return [json.loads(line) for line in lines]


def summarize(series, key):
    values = []
    for rows in series:
        games = [int(row["games"]) for row in rows]
        scores = [float(row[key]) for row in rows]
        if key == "kl_new_old":
            scores = [mean(scores[max(0,i-19):i+1]) for i in range(len(scores))]
        values.append(dict(zip(games, scores)))
    x = sorted(set.intersection(*(set(v) for v in values)))
    samples = [[v[t] for v in values] for t in x]
    return x, [mean(s) for s in samples], [stdev(s) for s in samples]


def plot(game, title, runs, key, alpha=None):
    from bisect import bisect_left
    from math import isfinite
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    if not all(all(series) for series in runs.values()):
        return

    unit = "duels" if game == "Yu-Gi-Oh!" else "games"
    ink, muted, paper = "#142B46", "#536982", "#F6F8FC"
    hint = {
        "exploitability": "Lower is better",
        "entropy": "Higher values mean more varied action choices",
        "kl_new_old": "Higher values mean larger policy updates",
    }.get(key, "Higher is better")
    fig, ax = plt.subplots(figsize=(11.8, 6.5), facecolor=paper)
    fig.canvas.manager.set_window_title(f"{game} | {title}")
    fig.subplots_adjust(left=.095, bottom=.16, top=.76, right=.715)
    fig.text(.095, .915, game.upper(), fontsize=11, weight="bold", color="#2263B4")
    fig.text(.945, .915, f"{len(SEEDS)} SEEDS   ·   MEAN ± 1 SD", ha="right", color=muted, weight="bold")
    fig.text(.095, .845, title, fontsize=20, weight="bold", color=ink)
    fig.text(.095, .798, hint, fontsize=11, color=muted)
    ax.set_facecolor(paper)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D9E1EB", linewidth=.9)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=10, colors=muted)
    ax.xaxis.set_major_formatter("{x:,.0f}")
    ax.xaxis.set_major_locator(MaxNLocator(6, integer=True))
    ax.set_xlabel(f"Self-play {unit}", labelpad=13, color=ink, weight="normal")
    ax.margins(x=.015, y=.09)
    if key == "win_rate":
        ax.set_ylim(-2, 102)
        ax.set_yticks(range(0, 101, 20))
        ax.yaxis.set_major_formatter(PercentFormatter(100))

    panel = fig.add_axes([.75, .16, .215, .60], facecolor="white")
    panel.set(xlim=(0, 1), ylim=(0, 1), xticks=[], yticks=[])
    panel.spines[:].set_visible(False)
    header = panel.text(.08, .91, "LATEST VALUES", fontsize=10, color=muted, weight="bold")
    curves = []
    for model, series in runs.items():
        label, color, style = MODELS[model]
        x, y, sd = summarize(series, key)
        if not x:
            raise ValueError(f"No shared games for {game} {model} {key}")
        width = 2.4 if model == "ppo" else 1.9
        ax.fill_between(x, [v-d for v,d in zip(y, sd)], [v+d for v,d in zip(y, sd)],
                        color=color, alpha=.12, linewidth=0)
        ax.plot(x, y, style, color=color, linewidth=width, marker="o" if len(x) < 8 or key=="win_rate" else None)
        dot, = ax.plot([], [], "o", color=color, mec="white", ms=8, zorder=6)
        top = .82 - .8 * len(curves) / len(runs)
        panel.plot([.08, .22], [top, top], style, color=color, lw=2.5)
        panel.text(.26, top, label, va="center", color=color, fontsize=10, weight="bold")
        value = panel.text(.08, top-.047, "", va="center", color=ink, fontsize=11, weight="bold")
        step = panel.text(.93, top-.047, "", va="center", ha="right", color=muted, fontsize=8)
        curves.append((x, y, dot, value, step))

    cursor = ax.axvline(curves[0][0][0], color=muted, lw=1, ls=":", visible=False)
    label = f"Magnet α = {alpha}" if alpha else EXPERIMENT.name
    fig.text(.75, .107, label, color=muted, fontsize=10)

    def inspect(event=None):
        pos = event.xdata if event and event.inaxes is ax else None
        header.set_text("LATEST VALUES" if pos is None else "NEAREST VALUES")
        cursor.set_visible(pos is not None)
        if pos is not None:
            cursor.set_xdata([pos, pos])
        for x, y, dot, value, step in curves:
            i = len(x)-1 if pos is None else min(bisect_left(x, pos), len(x)-1)
            if pos is not None and i and abs(x[i-1]-pos) < abs(x[i]-pos):
                i -= 1
            dot.set_data([x[i]], [y[i]])
            number = f"{y[i]:.1f}%" if key == "win_rate" else f"{y[i]:.4g}"
            value.set_text(number if isfinite(y[i]) else "N/A")
            step.set_text(f"at {x[i]:,}")
        fig.canvas.draw_idle()

    inspect()
    fig.canvas.mpl_connect("motion_notify_event", inspect)
    fig.canvas.mpl_connect("figure_leave_event", lambda event: inspect())
    slug = {"Leduc Poker": "leduc_poker", "Liar's Dice": "liars_dice",
            "GoofSpiel": "goofspiel", "Yu-Gi-Oh!": "yugioh"}[game]
    folder = EXPERIMENT / "plots" / f"{len(SEEDS)}_seeds" / slug
    if alpha:
        folder = folder / f"alpha_{alpha}"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{key}.png"
    fig.savefig(path, dpi=220)
    print(f"Saved {path}", flush=True)
    if SHOW_PLOTS:
        plt.show(block=True)
    plt.close(fig)


def evaluate_checkpoint(path, games):
    from ataraxos.yugioh.evaluate import EvaluationAgent, RandomAgent, check_seeds, load_checkpoint, outcome
    from ygobench.engine.full_duel import run_duel

    model, vocab, checkpoint = load_checkpoint(path)
    cfg = checkpoint["config"]
    deck = Path(cfg["deck"])
    seeds = range(100000, 100015)
    cache = path.parents[1] / "evaluation.csv"
    previous = read(cache) if cache.exists() else []
    signature = sha256(path.read_bytes() + deck.read_bytes() + str(seeds).encode()).hexdigest()
    update = checkpoint["update"]
    for row in previous:
        if row["signature"] == signature and int(row["update"]) == update:
            print(f"[Cached] {path}")
            return row
    check_seeds(checkpoint, seeds)
    results = []
    print(f"Testing {path} against random (30 duels)", flush=True)
    for seed in seeds:
        pair = []
        for seat in (0, 1):
            agents = [EvaluationAgent(model, vocab, 2*seed), RandomAgent(2*seed+1)]
            if seat:
                agents.reverse()
            result = run_duel(deck, deck, agent1=agents[0], agent2=agents[1],
                              seed=seed, max_decisions=cfg["max_decisions"], save_replay=False)
            pair.append(outcome(result, seat))
        if all(v in ("win", "draw", "loss") for v in pair):
            results.extend(pair)
    print(f"{len(results)} valid paired duels out of 30", flush=True)
    if not results:
        raise RuntimeError(f"No complete seat pairs for {path}")
    row = dict(update=update, games=games, wins=results.count("win"),
               losses=results.count("loss"), draws=results.count("draw"),
               excluded=30-len(results), win_rate=100*results.count("win")/len(results),
               signature=signature)
    previous = [r for r in previous if int(r["update"]) != update]
    tmp = cache.with_suffix(".csv.tmp")
    with tmp.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=row)
        writer.writeheader()
        writer.writerows(sorted([*previous,row], key=lambda r:int(r["update"])))
    tmp.replace(cache)
    return row



def yugioh():
    paths = {m: [YGO / m / str(seed) for seed in SEEDS] for m in YUGIOH_VARIANTS}
    runs = {m: [read(p / "metrics.jsonl") for p in folders] for m, folders in paths.items()}
    for series in runs.values():
        for rows in series:
            for row in rows:
                row["games"] = row["total_accepted_duels"]
    plot("Yu-Gi-Oh!", "Training entropy (nats)", runs, "entropy")
    plot("Yu-Gi-Oh!", KL, runs, "kl_new_old")
    common = set.intersection(*({int(c.stem.split("_")[1]) for c in (p / "checkpoints").glob("update_*.pt")}
                                for folders in paths.values() for p in folders))
    if not common:
        print("No shared Yu-Gi-Oh checkpoint yet.")
        return
    import torch
    torch.set_num_threads(1)
    rates = {m: [] for m in paths}
    for m, folders in paths.items():
        for p in folders:
            points = []
            for t in sorted({0, max(common)} | {t for t in common if t % 500 == 0}):
                path = p / "checkpoints" / ("initial.pt" if t == 0 else f"update_{t:04d}.pt")
                points.append(evaluate_checkpoint(path, t * YUGIOH_CONFIG["duels-per-update"]))
            rates[m].append(points)
    plot("Yu-Gi-Oh!", "Win rate vs random (%)", rates, "win_rate")


def openspiel(alpha):
    for game, name in [("leduc_poker", "Leduc Poker"), ("liars_dice", "Liar's Dice"),
                       ("goofspiel", "GoofSpiel")]:
        paths = {}
        for model in MODELS:
            variant = model if alpha == 0.01 or model in ("ppo", "mmd_none") else model + "_005"
            paths[model] = [EXPERIMENT / game / variant / str(seed) for seed in SEEDS]
        scores = {m: [read(p / "evaluation.csv") for p in folders] for m, folders in paths.items()}
        metric = "chips" if game == "leduc_poker" else "reward"
        plot(name, f"Average {metric} vs random", scores, metric + "_vs_random", alpha)
        plot(name, "Exploitability", scores, "exploitability", alpha)
        plot(name, "Policy entropy (nats)", scores, "entropy", alpha)
        logs = {m: [read(p / "metrics.jsonl") for p in folders] for m, folders in paths.items()}
        plot(name, KL, logs, "kl_new_old", alpha)


def main():
    openspiel(0.01)
    openspiel(0.05)
    if INCLUDE_YUGIOH:
        yugioh()


if __name__ == "__main__":
    main()
