"""Evaluate completed PPO/MMD experiments, then analyze in memory.
Run from YGO-Bench root: uv run python -m ataraxos.benchmark
No permanent evaluation output. One temporary replay per game is deleted.
"""
import argparse
import itertools
import json
import random
import re
import tempfile
from pathlib import Path

import torch
from rich.console import Console
from rich.progress import Progress, BarColumn, TextColumn, TimeElapsedColumn, TimeRemainingColumn

from .evaluate import EvaluationAgent, load_checkpoint, outcome
from . import analyze


def discover(run):
    paths={0:run/'checkpoints/initial.pt'}
    for p in (run/'checkpoints').glob('update_*.pt'):
        m=re.fullmatch(r'update_(\d+)\.pt',p.name)
        if m and int(m[1])>0: paths[int(m[1])]=p
    if not paths[0].is_file(): raise FileNotFoundError(paths[0])
    return paths


def setup(args):
    paths={k:discover(p) for k,p in [('ppo',args.ppo),('mmd',args.mmd)]}
    cfg={k:json.loads((p/'config.json').read_text()) for k,p in [('ppo',args.ppo),('mmd',args.mmd)]}
    a,b=cfg['ppo'],cfg['mmd']
    for key in ('deck','seed','updates','duels_per_update','max_decisions','max_attempts_per_update','gamma','gae_lambda','td_lambda','checkpoint_every','device','torch_threads'):
        if a[key]!=b[key]: raise ValueError(f'Unmatched training setting {key}')
    for key in ('learning_rate','clip_range','value_coef','epochs','minibatch_size','max_grad_norm','normalize_advantages','verify_rollout'):
        if a['ppo'][key]!=b['ppo'][key]: raise ValueError(f'Unmatched optimizer setting {key}')
    if b['ppo'].get('magnet_coef')!=a['ppo']['entropy_coef'] or b['ppo'].get('entropy_coef')!=0:
        raise ValueError('Magnetic coefficient does not match PPO entropy coefficient')
    expected={0,a['updates'],*range(a['checkpoint_every'],a['updates']+1,a['checkpoint_every'])}
    if any(not expected.issubset(v) for v in paths.values()): raise ValueError('Wait for both training runs to finish with all expected checkpoints.')
    metrics={}
    for k,p in [('ppo',args.ppo),('mmd',args.mmd)]:
        metrics[k]=[json.loads(line) for line in (p/'metrics.jsonl').read_text().splitlines() if line.strip()]
        if not metrics[k] or metrics[k][-1]['update']!=a['updates']: raise ValueError(f'{k} training metrics are not complete')
    if not Path(a['deck']).is_file(): raise FileNotFoundError(a['deck'])
    torch.set_num_threads(1)
    models={}
    for k in paths:
        for u,p in paths[k].items():
            if u not in expected: continue
            model,vocab,ck=load_checkpoint(p)
            if ck['algorithm']!=k or ck['update']!=u or ck['config']!=cfg[k]: raise ValueError(f'Checkpoint metadata mismatch: {p}')
            # Retain only weights and vocabulary, not optimizer states.
            models[k,u]=(model,vocab)
    p,m=models['ppo',0],models['mmd',0]
    if p[1]!=m[1] or any(not torch.equal(v,m[0].state_dict()[k]) for k,v in p[0].state_dict().items()): raise ValueError('Initial weights or vocabulary differ')
    if any(v!=p[1] for _,v in models.values()): raise ValueError('Checkpoint vocabulary mismatch')
    return a,sorted(expected),models,metrics


def seed_sets(args,cfg):
    # Disjoint from the previous watch_eval default range (<1e9).
    rng=random.Random(args.seed)
    n=(args.duels+args.cross_duels+args.final_duels)//2
    seeds=rng.sample(range(1_000_000_000,2_000_000_000),n)
    lo=cfg['seed']; hi=lo+cfg['updates']*cfg['max_attempts_per_update']
    if any(lo<=s<hi for s in seeds): raise ValueError('Seed overlap with training')
    a,b=args.duels//2,args.cross_duels//2
    return seeds[:a],seeds[a:a+b],seeds[a+b:]


def win_reason(path):
    # MSG_WIN appears in tool_result events, near the end of the JSONL.
    # Stream one line at a time, never retain a replay in memory.
    reason='unknown'
    with Path(path).open('rb') as f:
        for line in f:
            if b'MSG_WIN' not in line: continue
            row=json.loads(line)
            for e in row.get('events',[]):
                if e.get('msg_name')=='MSG_WIN': reason=str(e.get('win_reason',e.get('reason','unknown')))
    return reason


def run_matchups(spec, seeds, models, cfg, progress, task, *, run_duel, random_agent):
    rows={k:[] for k in spec}
    deck=Path(cfg['deck'])
    def agent(key,seed):
        if key=='random': return random_agent(seed=seed)
        model,vocab=models[key]; return EvaluationAgent(model,vocab,seed)
    for seed in seeds:
        for key,(a,b) in spec.items():
            for seat in (0,1):
                progress.update(task,description=f'{key} | seat {seat}')
                first,second=agent(a,2*seed),agent(b,2*seed+1)
                players=(first,second) if seat==0 else (second,first)
                with tempfile.TemporaryDirectory(prefix='ataraxos_eval_') as tmp:
                    r=run_duel(deck,deck,agent1=players[0],agent2=players[1],seed=seed,
                               max_decisions=cfg['max_decisions'],output_dir=Path(tmp))
                    result=outcome(r,seat)
                    reason=win_reason(r.replay_path) if result in analyze.POINTS else result
                    rows[key].append(dict(seed=seed,seat=seat,outcome=result,reason=reason,
                                          turns=r.turn_count,decisions=r.decisions))
                progress.advance(task)
    return rows


def spec(p,m):
    mapping={'ppo':('ppo',p),'mmd':('mmd',m),'ppo_initial':('ppo',0),'mmd_initial':('mmd',0),'random':'random'}
    return {k:(mapping[a],mapping[b]) for k,(_,a,b) in analyze.MATCHES.items()}


def benchmark(args):
    from ygobench.engine.full_duel import run_duel
    from ygobench.agents.random_agent import RandomAgent
    if any(n<2 or n%2 for n in (args.duels,args.cross_duels,args.final_duels)) or args.every<1:
        raise ValueError('Even positive game counts and positive --every required')
    cfg,all_updates,models,metrics=setup(args)
    updates=sorted(set(all_updates[::args.every]+[all_updates[-1]]))
    dev_seeds,cross_seeds,final_seeds=seed_sets(args,cfg)
    # Fixed anchors: nearest saved evaluated update to 20%,50%,100% of budget.
    anchors=sorted({min(updates,key=lambda u:abs(u-cfg['updates']*x)) for x in (.2,.5,1.)})
    names={f'{a.upper()} {u}':(a,u) for a in ('ppo','mmd') for u in anchors}
    cross_spec={(a,b):(names[a],names[b]) for a,b in itertools.combinations(names,2)}
    total=len(updates)*5*args.duels+len(cross_spec)*args.cross_duels+2*5*args.final_duels
    console=Console(); console.print(f'[bold cyan]ATARAXOS / CHECKPOINT BENCHMARK[/] · {total:,} scheduled games · no persistent results')
    console.print(f'Validation {len(updates)} matched checkpoints × 5 × {args.duels}; cross-play {len(cross_spec)} matchups × {args.cross_duels}; held-out best/final 2 × 5 × {args.final_duels}.')
    console.print(f'Evaluation seed generator {args.seed}; {len(dev_seeds)} validation, {len(cross_seeds)} cross-play, {len(final_seeds)} held-out seed pairs. One training seed.')
    development={}; cross={}; final={}
    with Progress(TextColumn('[bold cyan]{task.description}'),BarColumn(),TextColumn('{task.completed:.0f}/{task.total:.0f}'),TimeElapsedColumn(),TimeRemainingColumn(),console=console) as progress:
        total_task=progress.add_task('All stages',total=total)
        def stage(label,s,seed):
            console.print(f'[bold]{label}[/]')
            result=run_matchups(s,seed,models,cfg,progress,total_task,run_duel=run_duel,random_agent=RandomAgent)
            progress.update(total_task,description='Stage complete')
            return result
        for u in updates:
            development[u]=stage(f'Validation checkpoint {u:04d}',spec(u,u),dev_seeds)
            console.print('  '+' · '.join(f'{k}: {analyze.pct(analyze.stats(r)["score"])}' for k,r in development[u].items()))
        chosen=analyze.select_best(development)
        console.print(f'Frozen validation selections: PPO {chosen["ppo"][0]}, MMD {chosen["mmd"][0]}')
        if cross_spec: cross=stage('Cross-play tournament',cross_spec,cross_seeds)
        p,m=chosen['ppo'][0],chosen['mmd'][0]; end=all_updates[-1]
        final[f'Best selected: PPO {p} / MMD {m}']=stage('Held-out selected checkpoints',spec(p,m),final_seeds)
        final[f'Final matched checkpoints: {end}']=stage('Held-out final checkpoints',spec(end,end),final_seeds)
    analyze.report(development,chosen,cross,final,cfg,metrics,plot=args.plot,console=console)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--ppo',type=Path,default=Path('runs/ppo_long'))
    p.add_argument('--mmd',type=Path,default=Path('runs/mmd_long'))
    p.add_argument('--duels',type=int,default=40,help='Even games per validation matchup')
    p.add_argument('--cross-duels',type=int,default=20,help='Even games per cross-play matchup')
    p.add_argument('--final-duels',type=int,default=200,help='Even games per held-out matchup')
    p.add_argument('--every',type=int,default=1,help='Evaluate every Nth saved checkpoint, always include initial and final')
    p.add_argument('--seed',type=int,default=760291,help='Evaluation seed generator; use fresh value after inspecting held-out results')
    p.add_argument('--plot',action='store_true',help='Display interactive matplotlib figures; no saved plots')
    try: benchmark(p.parse_args())
    except KeyboardInterrupt: print('\nStopped. In-memory evaluation results discarded; training runs untouched.')

if __name__=='__main__': main()
