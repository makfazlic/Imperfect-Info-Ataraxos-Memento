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


def series(folder, magnetic):
    import math

    result = {}
    try:
        for row in read(folder / "evaluation.csv"):
            values = [float(row[k]) for k in ("exploitability", "chips_vs_random"
                      if "chips_vs_random" in row else "reward_vs_random", "entropy")]
            if all(map(math.isfinite, values)):
                result.setdefault("eval", []).append([int(row["games"]), *values])
        block = []
        path = folder / "metrics.jsonl"
        if path.exists():
            with path.open() as stream:
                for line in stream:
                    if not line.endswith("\n"):
                        break
                    row = json.loads(line)
                    values = [row["kl_new_old"]]
                    if magnetic:
                        values.append(row["magnet_kl"])
                    block.append(values)
                    if len(block) == 20:
                        result.setdefault("kl", []).append([row["games"], *map(mean, zip(*block))])
                        block.clear()
                if block and (folder / "completed").exists():
                    result.setdefault("kl", []).append([row["games"], *map(mean, zip(*block))])
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Skipped incomplete data in {folder}: {error}")
    return result


def dashboard(*, output=None, sources=None, strengths=None):
    from datetime import datetime
    from .bulk_run import EXPERIMENTS, GAMES, OPENSPIEL_CONFIG

    output = output or EXPERIMENT
    if sources is None:
        variants = {k: (EXPERIMENT, opts) for k, (_, opts) in EXPERIMENTS.items()}
        sources = dict.fromkeys(GAMES, variants)
    games = {}
    complete = 0
    target = OPENSPIEL_CONFIG["games"]
    for game, variants in sources.items():
        games[game] = {}
        for variant, (root, options) in variants.items():
            runs = {}
            for seed in SEEDS:
                folder = root / game / variant / str(seed)
                if not folder.is_dir():
                    continue
                data = series(folder, options.get("magnet-coef", 0) > 0)
                if data:
                    runs[seed] = data
                if (folder / "completed").exists() and (folder / f"model_{target}.pt").exists():
                    complete += 1
            key = variant
            if strengths and options.get("magnet-coef"):
                key = f"mmd_{options['magnet']}@{options['magnet-coef']:g}"
            games[game][key] = runs
    payload = dict(games=games, seeds=SEEDS, complete=complete, target=target,
                   total=sum(map(len, games.values())) * len(SEEDS), strengths=strengths,
                   updated=datetime.now().strftime("%d %b %Y · %H:%M"))
    path = output / "plots" / "dashboard.html"
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, separators=(",", ":"), allow_nan=False).replace("</", "<\\/")
    path.write_text(HTML.replace("__DATA__", content), encoding="utf-8")
    print(f"{complete}/{payload['total']} complete. Saved {path}")
    return path


HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Ataraxos • Magnet experiments</title>
<style>
*{box-sizing:border-box}
body{margin:0;color:#222;font:14px Arial,sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1500px;margin:auto;padding:0 3%}
.row,.tabs,.choices{display:flex;align-items:center;gap:12px;flex-wrap:wrap}
.row{justify-content:space-between}
.intro{margin:18px 0 12px}
small,.sub,#summary{color:#555;font-size:13px;line-height:1.6}
h1,h2{margin:0 0 4px;font-size:18px}
h2{font-size:16px}
button,select{font:inherit;color:inherit;border:1px solid #bbb;background:white;border-radius:3px;padding:6px 9px;cursor:pointer}
button:hover,select:hover{background:#f4f4f4}
button:disabled{opacity:.42;cursor:default}
.tabs button{border:0;border-radius:0;border-bottom:2px solid transparent}
.tabs button.on{border-color:#2461ad;color:#164e94}
.filters{display:flex;gap:16px;align-items:end;flex-wrap:wrap;padding:12px 0;border-block:1px solid #ddd}
label{display:flex;align-items:center;gap:5px;cursor:pointer}input{accent-color:#2263cb}
.field{display:grid;gap:4px}.cap,.field>span{font-size:13px;font-weight:bold}
.push{margin-left:auto}.content{padding-top:16px}
.grid{display:grid;grid-template-columns:minmax(0,1fr) 252px;gap:24px;margin-top:14px}
aside{border-left:1px solid #e1e9f1;padding-left:18px}.link{color:#2260b4;border:none;background:none;padding:5px;font-size:12px}
.item{display:flex;width:100%;align-items:center;padding:6px 4px;gap:9px;text-align:left;border:0;font-size:13px}
.item.off{color:#8291a4;font-weight:400}.item.off i{opacity:.23}.item i{width:21px;border-top:3px solid}.item b{margin-left:auto;font-size:12px}
#chart{position:relative;min-width:0}svg{display:block;width:100%;touch-action:pan-y;user-select:none}
#tip{pointer-events:none;position:absolute;background:white;color:#222;border:1px solid #aaa;padding:8px;font-size:12px;line-height:1.65;white-space:pre}
.choices{gap:8px;font-size:13px}.empty{margin:70px 0;text-align:center;color:#506780}
@media(max-width:980px){.grid{grid-template-columns:1fr}aside{padding:0;border:none}#models{display:grid;grid-template-columns:repeat(2,1fr);gap:0 10px}.push{margin:0}}
@media(max-width:550px){#models{grid-template-columns:1fr}.tabs button{padding:8px}#chart{overflow:auto}}
</style></head><body>
<main>
<div class="row intro"><div><h1>Experiment 04 · Magnet comparison</h1>
<div class="sub"><span id="status"></span> · <span id="stamp"></span></div></div>
<nav class="tabs" id="views"><button class="on">Learning curves</button><button>Ranking</button><button>Strength effect</button></nav></div>
<div class="filters">
<label class="field"><span>Game</span><select id="game"><option value="leduc_poker">Leduc Poker</option><option value="liars_dice">Liar’s Dice</option><option value="goofspiel">Goofspiel</option></select></label>
<label class="field"><span>Metric</span><select id="metric"><option>Exploitability</option><option>Payoff vs random</option><option>Policy entropy</option><option>Update KL</option><option>Magnet KL</option></select></label>
<label class="field"><span>Magnet α</span><select id="strength"><option>0.01</option><option>0.05</option><option>Both</option></select></label>
<label class="field"><span>Training seed</span><select id="seed"><option value="">Matched seeds</option></select></label>
<div class="choices push"><button id="reset">Reset</button><button id="export">Export SVG ↓</button></div>
</div>
<div class="content">
<div class="row"><div><h2 id="title"></h2><div id="note" class="sub"></div></div><div id="summary"></div></div>
<div class="grid"><div><div id="chart"></div>
<div class="row"><div class="choices" id="options"><label><input type="checkbox" id="band">±1 SD</label><label><input type="checkbox" id="traces">Seed lines</label><button class="link" id="zoom">Reset zoom</button></div>
<label id="windowLabel">Summarize <select id="period"><option>Last 10%</option><option>Last checkpoint</option><option>Full curve</option></select></label></div>
</div>
<aside><div class="row"><span class="cap">Models</span><div><button id="all" class="link">All</button><button id="clear" class="link">Clear</button></div></div>
<div class="sub" id="at"></div><div id="models"></div></aside></div>
</div>
</main>
<script>
const data=__DATA__;
const $=id=>document.getElementById(id), fmt=x=>x.toLocaleString("en-US"), num=x=>Number(x.toPrecision(4)).toString();
const colors={ppo:"#2462cc",mmd_none:"#536176",mmd_uniform:"#00866c",mmd_initial:"#c27104",mmd_ema:"#8545ce",mmd_lagged:"#c43063",mmd_arithmetic:"#009cb6",mmd_geometric:"#ab4f2c"};
const names=["PPO","No magnet","Uniform","Initial","EMA","Lagged","Arithmetic","Geometric"];
const curveColors={"0.001":"#2462cc","0.01":"#00866c","0.05":"#ce7400","0.1":"#cc3047","0.2":"#8545ce",ppo:"#263549",mmd_none:"#788698"};
const dashed=k=>view===4?!active(k):strong(k);
const base=k=>k.replace("_005",""), strong=k=>k.endsWith("_005"), color=k=>view===4?curveColors[k]:colors[base(k)];
const active=k=>!["ppo","mmd_none"].includes(k);
const name=k=>names[Object.keys(colors).indexOf(base(k))];
const sweep=data.strengths;
const label=k=>view===4&&active(k)?"α = "+k:name(k)+(active(k)&&view!==3?" "+(sweep?(strong(k)?$("compare").value:$("strength").value):(strong(k)?".05":".01")):"");
const avg=a=>a.reduce((s,x)=>s+x,0)/a.length;
const sd=a=>{const m=avg(a);return a.length<2?0:Math.sqrt(a.reduce((s,x)=>s+(x-m)**2,0)/(a.length-1))};
const metrics=["Exploitability","Payoff vs random","Policy entropy · nats","KL after update · nats","KL to magnet · nats"];
const notes=["Lower is better · Best-response advantage","Higher is better · Expected payoff across both seats","Higher means more varied action probabilities","Higher means larger changes from the rollout policy","Higher means greater divergence from each model’s own reference"];
function setStrengths(){
  const keys=Object.keys(data.games[$("game").value]);
  const alphas=sweep.filter(a=>keys.includes("mmd_uniform@"+a));
  for(const id of ["strength","compare"]){
    const value=$(id).value;
    $(id).replaceChildren(...alphas.map(a=>new Option(a,a)));
    $(id).value=alphas.includes(Number(value))?value:id==="strength"?"0.01":"0.05"
  }
  if($("compare").value===$("strength").value)
    $("compare").value=$("strength").value==="0.05"?"0.01":"0.05"
}
if(sweep){
  document.querySelector("h1").textContent="Experiments 04 and 05 · Magnet strength";
  $("strength").parentElement.insertAdjacentHTML("afterend",'<label class="field" id="pair"><span>Compare with α</span><select id="compare"></select></label>');
  setStrengths();
  $("compare").onchange=refresh;
  $("views").insertAdjacentHTML("beforeend","<button>Strength sweep</button><button>Strength curves</button>");
  $("strength").parentElement.insertAdjacentHTML("afterend",'<label class="field" id="magnetField"><span>Magnet</span><select id="magnet"></select></label>');
  for(const k of Object.keys(colors).filter(active))$("magnet").add(new Option(name(k),k));
  $("magnet").onchange=refresh;
}
const curves=new Set(Object.keys(curveColors));
const selection=()=>view===4?curves:selected;
let view=sweep?3:0, selected=new Set(), range=null, download="";
$("status").textContent=fmt(data.complete)+" / "+fmt(data.total)+" runs complete";
$("stamp").textContent=fmt(data.target)+" games per run · "+data.updated;
for(const seed of data.seeds)$("seed").add(new Option(fmt(seed),seed));
function refresh(){range=null;draw()}
function reset(){
  $("strength").selectedIndex=0;
  $("seed").value="";
  $("period").selectedIndex=0;
  $("band").checked=$("traces").checked=false;
  selected=new Set(["ppo","mmd_none","mmd_uniform","mmd_ema","mmd_arithmetic","mmd_geometric"]);
  if(sweep){
    $("magnet").selectedIndex=0;
    Object.keys(curveColors).forEach(k=>curves.add(k));
    $("metric").selectedIndex=0;
    $("strength").value="0.01";
    $("compare").value="0.05";
    selected=new Set(Object.keys(colors));
    view=3;
    [...$("views").children].forEach((b,i)=>b.classList.toggle("on",i===view))
  }
  refresh()
}
$("game").onchange=()=>{if(sweep)setStrengths();refresh()};
for(const id of ["metric","seed","period","strength"])$(id).onchange=refresh;
$("traces").onchange=$("band").onchange=draw;
$("reset").onclick=reset;
$("zoom").onclick=refresh;
$("all").onclick=()=>{Object.keys(view===4?curveColors:colors).forEach(k=>selection().add(k));refresh()};
$("clear").onclick=()=>{selection().clear();refresh()};
[...$("views").children].forEach((b,i)=>b.onclick=()=>{
  view=i;for(const el of $("views").children)el.classList.toggle("on",el===b);
  refresh()
});
$("export").onclick=()=>{
  const a=document.createElement("a");
  a.href=URL.createObjectURL(new Blob([download],{type:"image/svg+xml"}));
  a.download=[$("game").value,$("metric").selectedIndex,view,view===4?$("magnet").value:view===3?"sweep":$("strength").value,view===2&&sweep?$("compare").value:""].filter(v=>v!=="").join("_")+".svg";
  a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)
};
function sweepData(source,field,col,pool){
 const runs={};
 const read=(k,a)=>source[active(k)?k+"@"+a:k]||{};
 if(view===4){
   const magnet=$("magnet").value;
   for(const a of sweep)if(source[magnet+"@"+a])runs[a]=read(magnet,a);
   return {...runs,ppo:source.ppo,mmd_none:source.mmd_none}
 }
 const ready=rows=>rows?.at(-1)?.[0]===data.target&&rows.at(-1)[col]!=null;
 const magnets=Object.keys(colors).filter(k=>active(k)&&selected.has(k));
 const strengths=sweep.filter(a=>source["mmd_uniform@"+a]&&pool.some(s=>magnets.every(k=>ready(read(k,a)[s]?.[field]))));
 for(const k of Object.keys(colors)){
   if(view!==3){
     runs[k]=read(k,active(k)?Number($("strength").value):0);
     if(view===2&&active(k))runs[k+"_005"]=read(k,Number($("compare").value));
     continue
   }
   runs[k]={};
   for(const s of pool){
     const series=strengths.map(a=>read(k,active(k)?a:0)[s]?.[field]);
     if(!series.length||!series.every(ready))continue;
     const points=series.map((rows,i)=>{
       const period=$("period").selectedIndex;
       const window=period===1?rows.slice(-1):period===2?rows:rows.filter(r=>r[0]>=.9*data.target);
       const point=[strengths[i]];
       point[col]=avg(window.map(r=>r[col]));
       return point
     });
     runs[k][s]={[field]:points}
   }
 }
 return runs
}
function draw(){
 const game=$("game").value, metric=$("metric").selectedIndex;
 const field=metric<3?"eval":"kl", col=metric<3?metric+1:metric-2;
 const strength=view===2?"Both":$("strength").value, pick=$("seed").value;
 const pool=pick?[Number(pick)]:data.seeds;
 const runs=sweep?sweepData(data.games[game],field,col,pool):data.games[game];
 const has=(k,s)=>runs[k]?.[s]?.[field]?.[0]?.[col]!=null;
 const keys=Object.keys(runs).filter(k=>active(k)?
    sweep||strength==="Both"||strong(k)===(strength==="0.05"):view!==2&&metric!==4);
 const available=keys.filter(k=>pool.some(s=>has(k,s)));
 let shown=available.filter(k=>selection().has(base(k)));
 if(view===2)shown=shown.filter(k=>shown.includes(strong(k)?base(k):k+"_005"));
 const seeds=pool.filter(s=>shown.every(k=>has(k,s)));
 const title=metric===1?(game==="leduc_poker"?"Chips vs random":"Reward vs random"):metrics[metric];
 $("metric").options[1].textContent=game==="leduc_poker"?"Chips vs random":"Reward vs random";
 $("title").textContent=view===4?name($("magnet").value)+" · "+title:view===2?"Effect of changing α · "+title:title;
 $("note").textContent=notes[metric];
 $("options").style.display=view===1||view===2?"none":"flex";
 $("windowLabel").style.display=view&&view!==4?"flex":"none";
 $("strength").disabled=sweep?view===3:view===2;
 if(sweep){
   $("pair").style.display=view===2?"grid":"none";
   $("strength").parentElement.style.display=view===4?"none":"grid";
   $("magnetField").style.display=view===4?"grid":"none"
 }
 $("models").replaceChildren();
 $("export").disabled=true;
 $("summary").textContent="";
 $("at").textContent="Available seeds";
 const values={};
 for(const k of keys){
   const b=document.createElement("button"), visible=shown.includes(k);
   b.className="item"+(visible?"":" off");
   b.disabled=view!==3&&!available.includes(k);
   b.title=b.disabled?"No data yet":label(k)+" · Double-click to isolate";
   b.innerHTML='<i style="border-color:'+color(k)+';border-top-style:'+(dashed(k)?"dashed":"solid")+'"></i>'+label(k)+'<b></b>';
   values[k]=b.lastChild;
   values[k].textContent=pool.filter(s=>has(k,s)).length+"/"+pool.length;
   b.onclick=e=>{
     const id=base(k), group=selection();
     if(e.detail===2){group.clear();group.add(id)}
     else if(group.has(id))group.delete(id);else group.add(id);
     refresh()
   };
   $("models").append(b)
 }
 function empty(message){$("chart").innerHTML='<div class="empty">'+message+'</div>'}
 if(sweep&&view===2&&$("compare").value===strength)return empty("Choose two different strengths.");
 if(view===3&&!shown.length)return empty("Select models with completed runs. The sweep needs matching seeds.");
 if(!shown.length)return empty(available.length?"Select a model with available data. Strength effects require both α values.":"No results yet for this selection.");
 if(!seeds.length)return empty("No shared seeds yet. Select fewer models or choose a single seed.");
 const raw=shown.map(k=>seeds.map(s=>runs[k][s][field]));
 const common=new Set(raw[0][0].map(r=>r[0]));
 for(const rows of raw.flat()){
   const xs=new Set(rows.map(r=>r[0]));
   for(const x of common)if(!xs.has(x))common.delete(x)
 }
 const xs=[...common].sort((a,b)=>a-b);
 if(!xs.length)return empty("Waiting for a common checkpoint.");
 const end=xs.at(-1);
 const models=shown.map((k,i)=>{
   const lines=raw[i].map(rows=>rows.filter(r=>common.has(r[0])).sort((a,b)=>a[0]-b[0]).map(r=>r[col]));
   const means=xs.map((_,j)=>avg(lines.map(l=>l[j])));
   const spread=xs.map((_,j)=>sd(lines.map(l=>l[j])));
   const start=view===3?0:[xs.findIndex(x=>x>=.9*end),xs.length-1,0][$("period").selectedIndex];
   const samples=lines.map(l=>avg(l.slice(start)));
   return {k,lines,means,spread,samples,score:avg(samples)}
 });
 const gameName=$("game").selectedOptions[0].textContent;
 const summary=seeds.length+" matched seed"+(seeds.length===1?"":"s")+" · "+fmt(view===3?data.target:end)+" games";
 const first=sweep?$("strength").value:"0.01", second=sweep?$("compare").value:"0.05";
 $("summary").textContent=summary;
 $("summary").title=seeds.join(", ");
 if(field==="kl")$("note").textContent+=" · 20-update blocks";
 if(view!==3&&end<data.target)$("summary").textContent+=" · Partial";
 const W=Math.max(640,Math.round($("chart").clientWidth)), H=480, left=view===1||view===2?155:78, right=W-(view===1||view===2?90:38), top=25, bottom=H-52;
 const sx=(x,a,b)=>left+(right-left)*(x-a)/(b-a||1);
 const text=(x,y,t,anchor="middle",fill="#536983",size=12,weight=500)=>
    '<text x="'+x+'" y="'+y+'" text-anchor="'+anchor+'" fill="'+fill+'" font-size="'+size+'" font-weight="'+weight+'">'+t+'</text>';
 const line=(a,b,c,d,stroke="#e2e9f1",width=1)=>'<line x1="'+a+'" y1="'+b+'" x2="'+c+'" y2="'+d+'" stroke="'+stroke+'" stroke-width="'+width+'"/>';
 const dot=(x,y,r,c,opacity=1,t="")=>'<circle cx="'+x+'" cy="'+y+'" r="'+r+'" fill="'+c+'" opacity="'+opacity+'"><title>'+t+'</title></circle>';
 let svg="",hover=null;
 if(view===0||view===3||view===4){
   const axis=view===3?xs.map(Math.log10):xs;
   const caption=i=>view===3?"α = "+xs[i]:fmt(xs[i])+" games";
   let [lo,hi]=range||[0,xs.length-1];
   if(hi>=xs.length){lo=0;hi=xs.length-1;range=null}
   const ix=xs.map((_,i)=>i).slice(lo,hi+1), X=i=>hi===lo?(left+right)/2:sx(axis[i],axis[lo],axis[hi]);
   const bands=$("band").checked&&seeds.length>1, traces=$("traces").checked&&seeds.length>1;
   const bounds=[];
   for(const m of models)for(const i of ix){
     const d=bands?m.spread[i]:0;
     bounds.push(m.means[i]-d,m.means[i]+d);
     if(traces)for(const l of m.lines)bounds.push(l[i])
   }
   const low=Math.min(...bounds), high=Math.max(...bounds), pad=(high-low||Math.abs(high)||1)*.07;
   const a=low-pad,b=high+pad,Y=v=>bottom-(bottom-top)*(v-a)/(b-a);
   for(let j=0;j<=5;j++){
     const v=a+(b-a)*j/5;
     svg+=line(left,Y(v),right,Y(v))+text(left-10,Y(v)+4,num(v),"end")
   }
   const ticks=new Set(Array.from({length:6},(_,j)=>Math.round(lo+j*(hi-lo)/5)));
   for(const i of ticks)svg+=text(X(i),bottom+21,fmt(xs[i]));
   svg+=text((left+right)/2,H-5,view===3?"Magnet strength α (log scale)":"Self-play games");
   const points=(arr,f)=>arr.map(i=>X(i).toFixed(1)+","+Y(f(i)).toFixed(2)).join(" ");
   for(const m of models){
     const c=color(m.k);
     if(bands)svg+='<polygon fill="'+c+'" opacity=".11" points="'+points(ix,i=>m.means[i]+m.spread[i])+' '+points([...ix].reverse(),i=>m.means[i]-m.spread[i])+'"/>';
     if(traces)for(const l of m.lines)svg+='<polyline fill="none" stroke="'+c+'" opacity=".22" points="'+points(ix,i=>l[i])+'"/>'
   }
   for(const m of models){
     svg+='<polyline fill="none" stroke="'+color(m.k)+'" stroke-width="2.4" stroke-linejoin="round" '+(dashed(m.k)?'stroke-dasharray="7 5"':'')+' points="'+points(ix,i=>m.means[i])+'"/>';
     for(const i of view===3?ix:[hi])svg+=dot(X(i),Y(m.means[i]),3.5,color(m.k))
   }
   const nearest=x=>ix.reduce((a,b)=>Math.abs(X(a)-x)<Math.abs(X(b)-x)?a:b);
   const update=i=>{
     $("at").textContent=caption(i)+" · mean";
     for(const m of models)values[m.k].textContent=num(m.means[i])
   };
   update(hi);
   hover=el=>{
     const guide=$("guide"),tip=$("tip");
     const loc=e=>(e.clientX-el.getBoundingClientRect().left)*W/el.getBoundingClientRect().width;
     let start=null;
     el.style.cursor="crosshair";
     el.onpointerdown=e=>{start=nearest(loc(e));el.setPointerCapture(e.pointerId)};
     el.onpointermove=e=>{
       const i=nearest(loc(e)),x=X(i);update(i);
       guide.innerHTML=line(x,top,x,bottom,"#8595a7")+models.map(m=>dot(x,Y(m.means[i]),4,color(m.k))).join("");
       if(start!==null)guide.innerHTML+='<rect x="'+Math.min(x,X(start))+'" width="'+Math.abs(x-X(start))+'" y="'+top+'" height="'+(bottom-top)+'" fill="#457dd2" opacity=".12"/>';
       tip.textContent=caption(i)+models.map(m=>"\n"+label(m.k)+"   "+num(m.means[i])+(seeds.length>1?" ± "+num(m.spread[i]):"")).join("");
       tip.hidden=false;tip.style.top="12px";tip.style.left=(x>W/2?x-tip.offsetWidth-16:x+16)+"px"
     };
     el.onpointerleave=()=>{guide.innerHTML="";tip.hidden=true;update(hi)};
     el.onpointerup=e=>{
       const i=nearest(loc(e));
       if(start!==null&&Math.abs(start-i)>1){range=[Math.min(i,start),Math.max(i,start)];draw()}
       start=null
     };
     el.onpointercancel=()=>{start=null}
   }
 }else{
   let rows=models;
   for(const m of models)values[m.k].textContent=num(m.score);
   $("at").textContent=$("period").value+" · mean";
   if(view===2)rows=models.filter(m=>!strong(m.k)).map(m=>{
     const other=models.find(v=>v.k===m.k+"_005");
     const samples=m.samples.map((x,i)=>other.samples[i]-x);
     return {k:m.k,samples,score:avg(samples)}
   });
   if(metric<2)rows.sort((a,b)=>(metric===0?1:-1)*(a.score-b.score));
   const vals=rows.flatMap(m=>[...m.samples,m.score-sd(m.samples),m.score+sd(m.samples)]);
   if(view===2)vals.push(0);
   const low=Math.min(...vals),high=Math.max(...vals),pad=(high-low||Math.abs(high)||1)*.08;
   const a=low-pad,b=high+pad,X=x=>sx(x,a,b);
   for(let i=0;i<=4;i++){
     const v=a+(b-a)*i/4;
     svg+=line(X(v),top,X(v),bottom)+text(X(v),bottom+22,num(v))
   }
   if(view===2)svg+=line(X(0),top,X(0),bottom,"#64788b",1.8);
   svg+=text((left+right)/2,H-5,view===2?"Change in mean ("+second+" − "+first+")":title);
   rows.forEach((m,i)=>{
     const y=top+(i+.5)*(bottom-top)/rows.length,c=color(m.k),d=sd(m.samples);
     svg+=text(left-10,y+4,view===2?name(m.k):label(m.k),"end",c,13,650);
     svg+=line(X(m.score-d),y,X(m.score+d),y,c,2);
     for(const x of [X(m.score-d),X(m.score+d)])svg+=line(x,y-5,x,y+5,c,1.5);
     m.samples.forEach((v,j)=>svg+=dot(X(v),y+(j-(seeds.length-1)/2)*2.6,3.5,c,.52,"Seed "+seeds[j]+" · "+num(v)));
     svg+=dot(X(m.score),y,7,"white")+dot(X(m.score),y,5.5,c,1,"Mean "+num(m.score)+" · SD "+num(d));
     svg+=text(right+12,y+4,num(m.score),"start","#183050",12,650)
   })
 }
 const open='<svg xmlns="http://www.w3.org/2000/svg" font-family="Arial,sans-serif" ';
 $("chart").innerHTML=open+'viewBox="0 0 '+W+' '+H+'" style="min-width:640px">'+svg+'<g id="guide"></g></svg><div hidden id="tip"></div>';
 if(hover)hover($("chart").firstChild);
 let legend="";
 models.forEach((m,i)=>legend+=text(18+(i%4)*(W/4),H+95+Math.floor(i/4)*23,label(m.k)+(dashed(m.k)?" (dashed)":""),"start",color(m.k),12,650));
 download=open+'width="'+W+'" height="'+(H+200)+'"><rect width="100%" height="100%" fill="white"/>'+
 text(18,25,gameName+" · "+$("title").textContent,"start","#142942",18,700)+text(18,48,summary+" · "+(view===4?"Strength curves":view?$("period").value:"Learning curves"),"start")+
 '<g transform="translate(0 65)">'+svg+'</g>'+legend+'</svg>';
 $("export").disabled=false
}
let timer;window.onresize=()=>{clearTimeout(timer);timer=setTimeout(draw,120)};
reset();
</script></body></html>"""


def main():
    import argparse
    import webbrowser

    parser = argparse.ArgumentParser()
    parser.add_argument("--static", action="store_true", help="Save the original PNG plots")
    args = parser.parse_args()
    if args.static:
        openspiel(0.01)
        openspiel(0.05)
        if INCLUDE_YUGIOH:
            yugioh()
    else:
        webbrowser.open(dashboard().resolve().as_uri())


if __name__ == "__main__":
    main()
