"""Plot the printed 1,750-game benchmark report. No duels or file writes."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

PPO = '#6366b3'
MMD = '#008b8b'
updates = np.array([0, 20, 40, 60, 80, 100])
games = updates * 8
ppo_random = [50, 95, 90, 100, 75, 70]
mmd_random = [50, 60, 95, 95, 80, 95]
ppo_initial = [45, 85, 95, 75, 55, 75]
mmd_initial = [45, 50, 100, 90, 90, 90]
head = np.array([45, 15, 70, 55, 70, 50])  # MMD vs PPO

fig, axes = plt.subplots(1, 3, figsize=(13, 4.4), layout='constrained')
for ax, p, m, title in zip(axes,
        [ppo_random, ppo_initial, 100-head],
        [mmd_random, mmd_initial, head],
        ['Against random', 'Against own initialization', 'Head-to-head']):
    ax.plot(games, p, 'o-', color=PPO, label='PPO')
    ax.plot(games, m, 's-', color=MMD, label='MMD-inspired PPO')
    ax.axhline(50, color='gray', linestyle='--', linewidth=1)
    ax.axvline(320, color='gray', linestyle=':', linewidth=1)
    ax.set(title=title, xlabel='Training games per model', ylim=(0, 105), xticks=games)
    ax.grid(alpha=.2)
axes[0].set_ylabel('Score (%)')
axes[0].legend(fontsize=8, loc='lower right')
fig.suptitle('Validation learning curves | 20 duels per matchup; one training seed')

labels = ['PPO 20', 'PPO 40', 'PPO 100', 'MMD 20', 'MMD 40', 'MMD 100']
cross = np.array([
    [np.nan,50,40,70,50,50],
    [50,np.nan,60,60,40,50],
    [60,40,np.nan,50,50,70],
    [30,40,50,np.nan,20,20],
    [50,60,50,80,np.nan,60],
    [50,50,30,80,40,np.nan],
])
fig, ax = plt.subplots(figsize=(7, 6), layout='constrained')
cmap = plt.get_cmap('RdBu').copy()
cmap.set_bad('#eeeeee')
im = ax.imshow(cross, cmap=cmap, norm=TwoSlopeNorm(vmin=0, vcenter=50, vmax=100))
ax.set_xticks(range(6), labels, rotation=35, ha='right')
ax.set_yticks(range(6), labels)
for i in range(6):
    for j in range(6):
        v = cross[i,j]
        ax.text(j, i, '—' if np.isnan(v) else f'{v:.0f}%', ha='center', va='center',
                color='white' if not np.isnan(v) and abs(v-50)>=30 else '#222222')
ax.set(title='Cross-play: 10 duels per matchup (exploratory)', xlabel='Opponent', ylabel='Row policy')
fig.colorbar(im, ax=ax, label='Row policy score (%)')

# Each entry is score, lower, upper from the printed simultaneous 95% bounds.
# PPO head-to-head bounds are the complement of the MMD bounds.
heldout = {
    'Selected checkpoints (40)': {
        'PPO': [(39,14.2,63.8),(81,56.2,100),(81,56.2,100)],
        'MMD': [(61,36.2,85.8),(88,63.2,100),(93,68.2,100)]},
    'Final checkpoints (100)': {
        'PPO': [(58,33.2,82.8),(83,58.2,100),(77,52.2,100)],
        'MMD': [(42,17.2,66.8),(85,60.2,100),(87,62.2,100)]},
}
fig, axes = plt.subplots(1,2,figsize=(11,5),sharey=True,layout='constrained')
x = np.arange(3)
for ax, (title, d) in zip(axes, heldout.items()):
    for key, color, dx in [('PPO',PPO,-.18),('MMD',MMD,.18)]:
        v, lo, hi = np.array(d[key]).T
        ax.bar(x+dx,v,.34,color=color,label=key,zorder=2)
        ax.errorbar(x+dx,v,yerr=[v-lo,hi-v],fmt='none',ecolor='#333333',capsize=4,zorder=3)
        for px, val in zip(x+dx,v):
            ax.text(px,val-7,f'{val:.0f}%',ha='center',va='center',color='white',fontsize=9)
    ax.set(title=title, ylim=(0,105), xticks=x, xticklabels=['Head-to-head','vs random','vs own init'])
    ax.axhline(50,color='gray',ls='--',lw=1)
    ax.grid(axis='y',alpha=.2)
axes[0].set_ylabel('Score (%)')
axes[0].legend(loc='lower right')
fig.suptitle('Held-out performance | 100 duels per matchup; simultaneous 95% bounds')

matchups = ['MMD vs PPO','PPO vs random','MMD vs random','PPO vs initial','MMD vs initial']
selected_deckout = [98,94,98,98,98]
final_deckout = [60,60,89,68,95]
fig, ax = plt.subplots(figsize=(9,4.5),layout='constrained')
x = np.arange(5)
ax.bar(x-.18,selected_deckout,.34,label='Selected (40)',color='#777777')
ax.bar(x+.18,final_deckout,.34,label='Final (100)',color=MMD)
ax.set(xticks=x,xticklabels=matchups,ylim=(0,105),ylabel='Games ending by deck-out (%)',title='Termination mode | Held-out evaluation')
ax.tick_params(axis='x',labelrotation=20)
ax.grid(axis='y',alpha=.2)
ax.legend(loc='lower right')

plt.show()
