"""Live, matched-checkpoint PPO/MMD benchmark. Run from the repository root.

Requires the existing ataraxos.evaluate module, numpy, torch and rich.
Only reads training directories. Writes compact logs; discards duel replays.
"""
import argparse
import json
import math
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.progress_bar import ProgressBar
from rich.text import Text
from rich import box

from .evaluate import EvaluationAgent, load_checkpoint, outcome, summarize

MATCHES = (
    ('head', 'MMD vs PPO', 'mmd', 'ppo'),
    ('ppo_random', 'PPO vs random', 'ppo', 'random'),
    ('mmd_random', 'MMD vs random', 'mmd', 'random'),
    ('ppo_initial', 'PPO vs own initial', 'ppo', 'ppo_initial'),
    ('mmd_initial', 'MMD vs own initial', 'mmd', 'mmd_initial'),
)
POINTS = {'win': 1., 'draw': .5, 'loss': 0.}


def checkpoints(run):
    result = {}
    for p in (run / 'checkpoints').glob('update_*.pt'):
        m = re.fullmatch(r'update_(\d+)\.pt', p.name)
        if m and int(m[1]) > 0 and p.is_file():
            result[int(m[1])] = p
    return result


def check_config(a, b, seeds):
    for key in ('deck', 'seed', 'updates', 'duels_per_update', 'max_decisions',
                'gamma', 'gae_lambda', 'td_lambda', 'checkpoint_every'):
        if a[key] != b[key]:
            raise ValueError(f'Unmatched training setting {key}: {a[key]} vs {b[key]}')
    for key in ('learning_rate', 'clip_range', 'value_coef', 'epochs', 'minibatch_size',
                'max_grad_norm', 'normalize_advantages', 'verify_rollout'):
        if a['ppo'][key] != b['ppo'][key]:
            raise ValueError(f'Unmatched optimizer setting: {key}')
    for cfg in (a, b):
        lo = cfg['seed']
        hi = lo + cfg['updates'] * cfg['max_attempts_per_update']
        if any(lo <= seed < hi for seed in seeds):
            raise ValueError('Evaluation seeds overlap possible training seeds')


def pair_scores(rows):
    """Only complete, valid two-seat pairs enter paired inference."""
    pairs = {}
    for r in rows:
        by_seat = pairs.setdefault(r['seed'], {})
        if r['candidate_seat'] in by_seat:
            raise ValueError('Duplicate evaluation seed/seat')
        by_seat[r['candidate_seat']] = POINTS.get(r['outcome'])
    return {seed: (v[0] + v[1]) / 2 for seed, v in pairs.items()
            if set(v) == {0, 1} and v[0] is not None and v[1] is not None}


def interval(values, *, lower=0., upper=1., final=False):
    """Descriptive paired-bootstrap CI; simultaneous Hoeffding bound for final.

    Final bound controls six endpoints (five scores + random score difference)
    at familywise 5%, assuming independently sampled seed pairs, conditional on
    frozen policies. Not inference over independent training runs.
    """
    x = np.asarray(list(values), dtype=float)
    n = len(x)
    if not n:
        return {'n_pairs': 0, 'mean': None, 'bootstrap95': None, 'final95': None}
    mean = float(x.mean())
    # Local generator; never alters Torch, engine or training RNG.
    boot = None
    if n >= 10 and np.ptp(x) > 0:
        rng = np.random.default_rng(92341)
        means = x[rng.integers(0, n, size=(2000, n))].mean(axis=1)
        boot = np.quantile(means, [.025, .975]).tolist()
    # Avoid misleading zero-width bootstrap intervals in constant samples.
    radius = (upper - lower) * math.sqrt(math.log(2 * 6 / .05) / (2 * n))
    bound = [max(lower, mean - radius), min(upper, mean + radius)] if final else None
    return {'n_pairs': n, 'mean': mean, 'bootstrap95': boot, 'final95': bound}


def stats_for(rows, final=False):
    p = pair_scores(rows)
    return {**summarize(rows), **interval(p.values(), final=final),
            'by_seat': {str(s): summarize([r for r in rows if r['candidate_seat'] == s]) for s in (0, 1)}}


def random_delta(rows, final=False):
    p = pair_scores(rows['ppo_random'])
    m = pair_scores(rows['mmd_random'])
    return interval((m[s] - p[s] for s in sorted(p.keys() & m.keys())),
                    lower=-1., upper=1., final=final)


def pct(v):
    return '—' if v is None else f'{v:.1%}'


def ci_text(v, signed=False):
    if v is None:
        return '—'
    return ' … '.join(f'{100*x:+.1f}' if signed else f'{100*x:.1f}' for x in v) + '%'


def clock(s):
    h, r = divmod(max(0, int(s)), 3600)
    m, s = divmod(r, 60)
    return f'{h:02}:{m:02}:{s:02}'


def spark(values):
    return ''.join('▁▂▃▄▅▆▇█'[min(7, max(0, int(v*8)))] for v in values if v is not None) or '—'


def atomic_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


class Dashboard:
    def __init__(self, args, cfg):
        self.args, self.cfg = args, cfg
        self.console = Console()
        self.start = time.perf_counter()
        self.state = {'ppo': 0, 'mmd': 0, 'shared': 0, 'update': 0,
                      'phase': 'Waiting for checkpoints', 'final': False,
                      'duels': args.duels, 'done': 0, 'round_start': self.start,
                      'stats': {}, 'delta': {}, 'history': (), 'recent': ()}
        self.live = Live(console=self.console, get_renderable=self.render,
                         refresh_per_second=2, transient=False) if self.console.is_terminal and not self.console.is_dumb_terminal else None

    def set(self, **kw):
        # Replace snapshot, don't mutate objects read by the refresh thread.
        self.state = {**self.state, **kw}
        if self.live and self.live.is_started:
            self.live.refresh()

    def __enter__(self):
        if self.live:
            self.live.start(refresh=True)
        return self

    def __exit__(self, *exc):
        if self.live:
            self.live.stop()
        return False

    def render(self):
        s = self.state
        target = self.cfg['updates']
        progress = Table.grid(expand=True, padding=(0, 1))
        progress.add_column(width=14)
        progress.add_column(ratio=1)
        progress.add_column(justify='right', no_wrap=True)
        for label, n, total, style in [('PPO saved', s['ppo'], target, 'blue'),
                                        ('MMD saved', s['mmd'], target, 'cyan'),
                                        ('Round duels', s['done'], s['duels'] * len(MATCHES), 'green')]:
            progress.add_row(label, ProgressBar(total=total, completed=n, complete_style=style), f'{n}/{total}')
        elapsed = time.perf_counter() - s['round_start']
        remaining = clock(elapsed / s['done'] * (s['duels'] * len(MATCHES) - s['done'])) if s['done'] else '—'
        if not s['phase'].startswith('Playing'):
            remaining = '—'
        header = Text(f"{s['phase']}  |  matched update {s['update']:04d}  |  latest common {s['shared']:04d}", style='bold cyan')
        mode = 'FINAL · fresh seeds' if s['final'] else 'LIVE · exploratory, fixed development seeds'
        timing = Text(f"{mode}  ·  {s['update'] * self.cfg['duels_per_update']:,} training games/model  ·  elapsed {clock(time.perf_counter()-self.start)}  ·  round ETA {remaining}", style='dim')
        table = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False)
        for label, j in [('Matchup (first policy)', 'left'), ('W/D/L', 'right'), ('Games', 'right'), ('Pairs', 'right'), ('Score', 'right'), ('95% pair CI', 'right'), ('Seat 0 / 1', 'right'), ('Bad', 'right'), ('Trend', 'left')]:
            table.add_column(label, justify=j, no_wrap=True)
        for key, name, _, _ in MATCHES:
            r = s['stats'].get(key, {})
            score = r.get('mean')
            history = [x['matchups'][key]['mean'] for x in s['history'][-12:]]
            if s['done'] and s['phase'].startswith('Playing'):
                history.append(score)
            ci = r.get('final95') if s['final'] else r.get('bootstrap95')
            seat = r.get('by_seat', {})
            table.add_row(name, f"{r.get('win',0)}/{r.get('draw',0)}/{r.get('loss',0)}",
                          f"{r.get('scheduled',0)}/{s['duels']}", str(r.get('n_pairs',0)),
                          Text(pct(score), style='bold cyan'), ci_text(ci),
                          f"{pct(seat.get('0',{}).get('score'))} / {pct(seat.get('1',{}).get('score'))}",
                          str(r.get('invalid',0)+r.get('incomplete',0)), Text(spark(history), style='cyan'))
        delta = s['delta']
        d = delta.get('mean')
        diff = '—' if d is None else f'{100*d:+.1f} pp'
        bounds = delta.get('final95') if s['final'] else delta.get('bootstrap95')
        head = s['stats'].get('head', {}).get('mean')
        cards = Table.grid(expand=True, padding=(0, 2))
        cards.add_column(ratio=1); cards.add_column(ratio=1); cards.add_column(ratio=1)
        cards.add_row(Text(f'MMD head-to-head: {pct(head)}', style='bold cyan'),
                      Text(f'PPO head-to-head: {pct(None if head is None else 1-head)}', style='bold blue'),
                      Text(f'MMD − PPO vs random: {diff}', style='bold'))
        parts = [header, progress, timing, cards, table,
                 Text(f'Paired random-score difference CI: {ci_text(bounds, signed=True)} · {delta.get("n_pairs",0)} seed pairs', style='dim')]
        if self.console.height >= 30 and s['history']:
            hist = Table(box=box.SIMPLE_HEAD, expand=True, pad_edge=False)
            for label in ('Update', 'Games/model', 'MMD vs PPO', 'PPO vs random', 'MMD vs random', 'PPO vs init', 'MMD vs init'):
                hist.add_column(label, justify='right')
            for x in s['history'][-5:]:
                hist.add_row(f"{x['update']:04d}" + (' F' if x['final'] else ''), str(x['training_duels_each']), *(pct(x['matchups'][k]['mean']) for k, *_ in MATCHES))
            parts.append(hist)
        if self.console.height >= 38 and s['recent']:
            recent = Table.grid(expand=True)
            for _ in range(4): recent.add_column()
            for name, seed, seat, result in s['recent']:
                recent.add_row(name, f'seed {seed}', f'seat {seat}', result)
            parts.append(recent)
        parts.append(Text('Score = wins + ½ draws, averaged over valid two-seat pairs. W/D/L and seat scores use valid individual games. Bad = invalid + incomplete.', style='dim'))
        parts.append(Text('Live CIs: approximate paired bootstrap from 10 nonconstant pairs. Final CIs: conservative simultaneous bounds, shown after completion. One training seed only.', style='dim'))
        parts.append(Text(f'Logs: {self.args.output_dir}  ·  Ctrl+C stops evaluation only', style='dim'))
        return Panel(Group(*parts), title='[bold cyan] ATARAXOS / LIVE BENCHMARK [/]', border_style='cyan')


def evaluate_round(update, paths, seeds, final, out, dashboard, run_duel, initial, cfg):
    from ygobench.agents.random_agent import RandomAgent
    models = dict(initial)
    for name in ('ppo', 'mmd'):
        models[name] = load_checkpoint(paths[name])
        ck = models[name][2]
        if ck['algorithm'] != name or ck['update'] != update:
            raise ValueError(f'Wrong checkpoint metadata: {paths[name]}')
        if models[name][1] != models[name + '_initial'][1]:
            raise ValueError('Vocabulary changed during training')
    check_config(models['ppo'][2]['config'], models['mmd'][2]['config'], seeds)
    deck = Path(cfg['deck'])
    rows = {k: [] for k, *_ in MATCHES}
    stats = {}
    total = 2 * len(seeds) * len(MATCHES)
    done = 0
    recent = ()
    start = time.perf_counter()
    dashboard.set(update=update, final=final, duels=2*len(seeds), done=0, stats={}, delta={}, recent=(), round_start=start, phase='Preparing evaluation')
    gamefile = out / f'update_{update:04d}_games.jsonl'
    def make(name, seed):
        if name == 'random':
            return RandomAgent(seed=seed)
        model, vocab, _ = models[name]
        return EvaluationAgent(model, vocab, seed)
    # Interleave matchups by seed. Complete a seat pair before moving on.
    with gamefile.open('x') as f:
        for seed in seeds:
            # Refresh availability without switching the frozen models mid-round.
            p, m = checkpoints(dashboard.args.ppo), checkpoints(dashboard.args.mmd)
            dashboard.set(ppo=max(p, default=0), mmd=max(m, default=0),
                          shared=max(p.keys() & m.keys(), default=0))
            for key, label, candidate, opponent in MATCHES:
                for seat in (0, 1):
                    dashboard.set(phase=f'Playing {label} · seat {seat}')
                    a, b = make(candidate, 2*seed), make(opponent, 2*seed+1)
                    agents = (a,b) if seat == 0 else (b,a)
                    t = time.perf_counter()
                    with tempfile.TemporaryDirectory(prefix='duel_', dir=out) as tmp:
                        r = run_duel(deck, deck, agent1=agents[0], agent2=agents[1], seed=seed,
                                     max_decisions=cfg['max_decisions'], output_dir=Path(tmp))
                        row = dict(update=update, matchup=key, seed=seed, candidate_seat=seat,
                                   winner=r.winner, outcome=outcome(r, seat), termination=r.termination,
                                   illegal_actions=list(r.illegal_actions), decisions=r.decisions,
                                   seconds=time.perf_counter()-t)
                    f.write(json.dumps(row, allow_nan=False)+'\n'); f.flush()
                    rows[key].append(row)
                    done += 1
                    # Calculate the final familywise bound only after the full round.
                    stats = {**stats, key: stats_for(rows[key])}
                    recent = (recent + ((label, seed, seat, row['outcome']),))[-4:]
                    dashboard.set(done=done, stats=stats, delta=random_delta(rows), recent=recent)
                    if not dashboard.live:
                        print(f'{update:04d} | {done}/{total} | {label} | seed {seed} seat {seat} | {row["outcome"]} | paired score {pct(stats[key]["mean"])}', flush=True)
    stats = {k: stats_for(v, final=final) for k, v in rows.items()}
    report = dict(update=update, final=final, training_duels_each=update*cfg['duels_per_update'],
                  checkpoints={k: str(v) for k,v in paths.items()}, seed_pairs=seeds,
                  seconds=time.perf_counter()-start, matchups=stats, random_difference=random_delta(rows, final=final))
    atomic_json(out / f'update_{update:04d}.json', report)
    dashboard.set(stats=stats, delta=report['random_difference'], phase='Round complete',
                  history=dashboard.state['history'] + (report,))
    return report


def watch(args):
    from ygobench.engine.full_duel import run_duel
    if any(n < 2 or n % 2 for n in (args.duels, args.final_duels)) or args.poll <= 0 or args.seed < 0 or args.final_seed < 0:
        raise ValueError('Duel counts must be positive even numbers; seeds nonnegative; poll positive')
    # Randomly sample disjoint held-out engine seeds using reproducible local RNGs.
    # Sampling with replacement makes seed-pair observations iid conditional on policies.
    # Reject collisions instead of silently treating repeated seed pairs as independent.
    dev = np.random.default_rng(args.seed).integers(1_000_000, 1_000_000_000, size=args.duels//2).tolist()
    final_seeds = np.random.default_rng(args.final_seed).integers(1_000_000, 1_000_000_000, size=args.final_duels//2).tolist()
    if len(set(dev+final_seeds)) != len(dev+final_seeds):
        raise ValueError('Seed collision; choose different --seed / --final-seed')
    a = json.loads((args.ppo/'config.json').read_text())
    b = json.loads((args.mmd/'config.json').read_text())
    check_config(a,b,dev+final_seeds)
    if not Path(a['deck']).is_file():
        raise FileNotFoundError(a['deck'])
    torch.set_num_threads(1)
    initial = {k+'_initial': load_checkpoint(p/'checkpoints/initial.pt') for k,p in (('ppo',args.ppo),('mmd',args.mmd))}
    for k in ('ppo','mmd'):
        ck = initial[k+'_initial'][2]
        if ck['algorithm'] != k or ck['update'] != 0:
            raise ValueError(f'Wrong initial checkpoint: {k}')
    p, m = initial['ppo_initial'], initial['mmd_initial']
    if p[1] != m[1] or set(p[2]['model_state_dict']) != set(m[2]['model_state_dict']) or any(not torch.equal(v,m[2]['model_state_dict'][k]) for k,v in p[2]['model_state_dict'].items()):
        raise ValueError('Initial weights/vocabularies differ; not a controlled comparison')
    args.output_dir.mkdir(parents=True, exist_ok=False)
    atomic_json(args.output_dir/'config.json', {'ppo_run':str(args.ppo),'mmd_run':str(args.mmd),'development_seeds':dev,'final_seeds':final_seeds,
                'duels_per_matchup':args.duels,'final_duels_per_matchup':args.final_duels,'matchups':MATCHES,
                'replays_retained':False,'sampling':'categorical','selection':'latest shared checkpoint at start of each round',
                'confidence':'seed-pair bootstrap exploratory; final simultaneous Hoeffding over six endpoints'})
    last = 0
    with Dashboard(args,a) as d:
        while True:
            p, m = checkpoints(args.ppo), checkpoints(args.mmd)
            common = max(p.keys() & m.keys(), default=0)
            d.set(ppo=max(p,default=0), mmd=max(m,default=0), shared=common)
            if common > last:
                final = common == a['updates']
                evaluate_round(common, {'ppo':p[common],'mmd':m[common]}, final_seeds if final else dev,
                               final,args.output_dir,d,run_duel,initial,a)
                last = common
                if final:
                    d.set(phase='Final evaluation complete')
                    break
            else:
                d.set(phase='Waiting for next shared checkpoint')
                time.sleep(args.poll)
    print(f'Results: {args.output_dir}',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ppo',type=Path,default=Path('runs/ppo_long'))
    p.add_argument('--mmd',type=Path,default=Path('runs/mmd_long'))
    p.add_argument('--output-dir',type=Path,default=Path('runs/live_benchmark'))
    p.add_argument('--duels',type=int,default=100,help='Games per matchup per live round (even)')
    p.add_argument('--final-duels',type=int,default=200,help='Games per matchup on fresh final seeds (even)')
    p.add_argument('--seed',type=int,default=200000,help='Development seed generator seed')
    p.add_argument('--final-seed',type=int,default=912345,help='Independent final seed generator seed')
    p.add_argument('--poll',type=float,default=15)
    try:
        watch(p.parse_args())
    except KeyboardInterrupt:
        print('\nEvaluation stopped. Training unaffected; completed reports and partial game logs retained.',flush=True)


if __name__ == '__main__':
    main()
