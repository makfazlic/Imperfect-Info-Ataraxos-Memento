"""In-memory statistical analysis for ataraxos.benchmark (no output files)."""
from collections import Counter
from math import sqrt, log

import numpy as np
from rich import box
from rich.console import Console
from rich.table import Table
from rich.text import Text

MATCHES = {
    'head': ('MMD vs PPO', 'mmd', 'ppo'),
    'ppo_random': ('PPO vs random', 'ppo', 'random'),
    'mmd_random': ('MMD vs random', 'mmd', 'random'),
    'ppo_initial': ('PPO vs initial', 'ppo', 'ppo_initial'),
    'mmd_initial': ('MMD vs initial', 'mmd', 'mmd_initial'),
}
POINTS = {'win': 1., 'draw': .5, 'loss': 0.}


def pairs(rows):
    by_seed = {}
    for row in rows:
        seat = row['seat']
        by_seat = by_seed.setdefault(row['seed'], {})
        if seat in by_seat or seat not in (0, 1):
            raise ValueError('Duplicate or invalid seat in seed pair')
        by_seat[seat] = POINTS.get(row['outcome'])
    return {s: (v[0]+v[1])/2 for s,v in by_seed.items()
            if set(v) == {0,1} and None not in v.values()}


def interval(values, *, final=False, lower=0., upper=1.):
    x = np.array(list(values), dtype=float)
    n = len(x)
    if not n:
        return None, None
    mean = float(x.mean())
    if final:
        # 12 endpoints: 5 scores and paired random delta for each of best/final.
        r = (upper-lower)*sqrt(log(2*12/.05)/(2*n))
        return mean, (max(lower, mean-r), min(upper, mean+r))
    if n < 10 or np.ptp(x) == 0:
        return mean, None
    rng = np.random.default_rng(12019)
    boot = x[rng.integers(n, size=(2000,n))].mean(axis=1)
    return mean, tuple(float(v) for v in np.quantile(boot,[.025,.975]))


def stats(rows, final=False):
    p = pairs(rows)
    mean, ci = interval(p.values(), final=final)
    counts = Counter(r['outcome'] for r in rows)
    seat_scores = []
    for seat in (0,1):
        vals = [POINTS[r['outcome']] for r in rows if r['seat']==seat and r['outcome'] in POINTS]
        seat_scores.append(sum(vals)/len(vals) if vals else None)
    valid = [r for r in rows if r['outcome'] in POINTS]
    reasons = Counter(r['reason'] for r in valid)
    return dict(score=mean, ci=ci, pairs=len(p), counts=counts,
                bad=len(rows)-len(valid), seats=seat_scores, reasons=reasons,
                turns=float(np.mean([r['turns'] for r in valid])) if valid else None)


def delta(matchups, final=False):
    p, m = pairs(matchups['ppo_random']), pairs(matchups['mmd_random'])
    return interval((m[s]-p[s] for s in sorted(p.keys() & m.keys())),
                    final=final, lower=-1., upper=1.)


def pct(x):
    return '—' if x is None else f'{x:.1%}'


def ci_text(ci):
    return '—' if ci is None else f'{ci[0]:.1%} … {ci[1]:.1%}'


def select_best(development):
    """Predeclared equal-weight random + own-initial score; earliest tie wins.
    Ineligible if either benchmark has missing/invalid pairs. Update 0 included.
    """
    chosen = {}
    for alg in ('ppo','mmd'):
        ranking = []
        for update, matches in development.items():
            rows = [matches[alg+'_random'], matches[alg+'_initial']]
            if any(not r or len(pairs(r))*2 != len(r) for r in rows):
                continue
            scores = [stats(r)['score'] for r in rows]
            ranking.append((sum(scores)/2,-update))
        if not ranking:
            raise RuntimeError(f'No complete validation checkpoint for {alg}')
        score, neg = max(ranking)
        chosen[alg] = (-neg,score)
    return chosen


def learning_table(development, games_per_update):
    t=Table(title='Validation learning curves', box=box.SIMPLE_HEAD)
    for h in ('Update','Games/model','MMD vs PPO','PPO vs random','MMD vs random','PPO vs init','MMD vs init','Bad games'):
        t.add_column(h,justify='right')
    for u, m in sorted(development.items()):
        s={k:stats(r) for k,r in m.items()}
        t.add_row(str(u),str(u*games_per_update),*(pct(s[k]['score']) for k in MATCHES),str(sum(v['bad'] for v in s.values())))
    return t


def final_table(label, matchups):
    t=Table(title=label, box=box.SIMPLE_HEAD)
    for h in ('Matchup','W/D/L','Pairs','Score','Simultaneous 95% bounds*','Seat 0 / 1','Bad','Deck-out / valid','Mean turns'):
        t.add_column(h,justify='left' if h=='Matchup' else 'right')
    for k,(name,*_) in MATCHES.items():
        s=stats(matchups[k],final=True); c=s['counts']; total=c['win']+c['draw']+c['loss']
        t.add_row(name,f"{c['win']}/{c['draw']}/{c['loss']}",str(s['pairs']),pct(s['score']),ci_text(s['ci']),
                  ' / '.join(map(pct,s['seats'])),str(s['bad']),f"{s['reasons']['deck_out']}/{total}",
                  '—' if s['turns'] is None else f"{s['turns']:.1f}")
    return t


def matrix_table(names, cross):
    t=Table(title='Cross-play: row policy score vs column (validation seeds)',box=box.SIMPLE_HEAD)
    t.add_column('Policy')
    for n in names: t.add_column(n,justify='right')
    for a in names:
        cells=[]
        for b in names:
            if a==b: cells.append(Text('—',style='dim')); continue
            if (a,b) in cross: s=stats(cross[a,b])['score']
            else:
                s=stats(cross[b,a])['score']; s=None if s is None else 1-s
            cells.append(Text(pct(s),style='green' if s is not None and s>.5 else 'red' if s is not None and s<.5 else 'dim'))
        t.add_row(a,*cells)
    return t


def report(development, chosen, cross, final, cfg, training_metrics, *, plot=False, console=None):
    c=console or Console()
    g=cfg['duels_per_update']; last=max(development)
    c.rule('[bold cyan] ATARAXOS / FINAL ANALYSIS [/bold cyan]')
    c.print(learning_table(development,g))
    for alg,(u,v) in chosen.items():
        c.print(f'{alg.upper()} selected update {u:04d}: validation composite {pct(v)}; {u*g} games.')
    names=list(dict.fromkeys(n for pair in cross for n in pair))
    if names: c.print(matrix_table(names,cross))
    for label,matches in final.items():
        c.print(final_table(label,matches)); d,ci=delta(matches,final=True)
        c.print(f'MMD − PPO vs random: {pct(d)}; simultaneous bounds {ci_text(ci)}')
        h=stats(matches['head'],final=True); lohi=h['ci']
        if any(stats(r)['bad'] for r in matches.values()):
            c.print('[yellow]Invalid/incomplete games: inference conditional on valid pairs; do not claim overall superiority.[/]')
        elif lohi and lohi[0]>.5: c.print('Head-to-head bounds favor MMD for these frozen policies.')
        elif lohi and lohi[1]<.5: c.print('Head-to-head bounds favor PPO for these frozen policies.')
        else: c.print('Head-to-head bounds do not distinguish the policies from 50%.')
    c.print('* Conservative Hoeffding bounds with familywise 95% coverage across 12 prespecified held-out endpoints, conditional on frozen policies and random seed pairs. Validation curves and cross-play are exploratory. One training seed per algorithm; no unseen-deck test. Scores are not proof of algorithm-wide superiority.')
    for alg in ('ppo','mmd'):
        rows=training_metrics.get(alg,[])
        if rows:
            r=rows[-1]; c.print(f'{alg.upper()} training: {r["update"]} updates; {r["total_transitions"]:,} transitions; final KL {r["kl_new_old"]:.5g}; final entropy {r["entropy"]:.4f}')
    if plot:
        import matplotlib.pyplot as plt
        x=sorted(development)
        fig, ax=plt.subplots()
        for k in MATCHES:
            ax.plot([u*g for u in x],[stats(development[u][k])['score'] for u in x],marker='.',label=MATCHES[k][0])
        ax.axhline(.5,ls='--',color='gray'); ax.set(xlabel='Accepted training games per model',ylabel='Validation score',ylim=(0,1),title='Checkpoint learning curves'); ax.legend(); fig.tight_layout()
        if names:
            matrix=np.full((len(names),len(names)),np.nan)
            for (a,b),rows in cross.items():
                v=stats(rows)['score']
                if v is not None: i,j=names.index(a),names.index(b); matrix[i,j]=v; matrix[j,i]=1-v
            fig,ax=plt.subplots(); im=ax.imshow(matrix,vmin=0,vmax=1,cmap='RdYlGn'); ax.set_xticks(range(len(names)),names,rotation=45,ha='right'); ax.set_yticks(range(len(names)),names); ax.set_title('Validation cross-play'); fig.colorbar(im,ax=ax)
            for i,j in np.ndindex(matrix.shape):
                if np.isfinite(matrix[i,j]): ax.text(j,i,f'{matrix[i,j]:.0%}',ha='center',va='center')
            fig.tight_layout()
        for key,label in [('kl_new_old','Policy KL (new || old)'),('entropy','Policy entropy (nats)'),('value_loss','Value loss'),('clip_fraction','Clipped action ratio fraction')]:
            fig,ax=plt.subplots()
            for alg,rs in training_metrics.items():
                ax.plot([r['update']*g for r in rs if key in r],[r[key] for r in rs if key in r],label=alg.upper())
            ax.set(xlabel='Training games',ylabel=label,title=label); ax.legend(); fig.tight_layout()
        plt.show()
