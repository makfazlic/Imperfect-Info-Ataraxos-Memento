"""Evaluate frozen policies on paired, held-out YGO-Bench duels."""
import argparse
import json
import time
from pathlib import Path

import torch

from ygobench.agents.passive_agent import PassiveAgent
from ygobench.agents.random_agent import RandomAgent
from .agent import AtaraxosAgent
from .model import ActorCritic


class EvaluationAgent(AtaraxosAgent):
    """Use the same sampling policy as training, without retaining rollouts."""
    def __init__(self, model, vocab, seed):
        super().__init__(seed=seed, model=model, vocab=vocab, record_raw=False)

    def predict(self, decision):
        if not decision.legal_actions:
            raise ValueError('No legal actions available')
        index, _ = self._neural_step(decision)
        return decision.legal_actions[index]


def load_checkpoint(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    # Use the saved mapping, not a vocabulary rebuilt from today's deck files.
    vocab = checkpoint['vocab']
    if set(vocab.values()) != set(range(3, len(vocab) + 3)):
        raise ValueError(f'Invalid card vocabulary: {path}')
    model = ActorCritic(len(vocab) + 3)
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval().requires_grad_(False)
    return model, vocab, checkpoint


def latest_checkpoint(run):
    paths = list((run / 'checkpoints').glob('update_*.pt'))
    if not paths:
        raise FileNotFoundError(f'No trained checkpoints in {run}')
    return max(paths, key=lambda p: int(p.stem.split('_')[-1]))


def outcome(result, seat):
    # Do not turn an illegal action or a decision-budget cutoff into a draw.
    if any(result.illegal_actions) or result.termination == 'illegal_action_forfeit':
        return 'invalid'
    if not result.game_over or result.termination != 'game_over':
        return 'incomplete'
    if result.winner is None:
        return 'draw'
    if result.winner not in (0, 1):
        raise ValueError(f'Unexpected winner: {result.winner}')
    return 'win' if result.winner == seat else 'loss'


def summarize(rows):
    counts = {k: sum(r['outcome'] == k for r in rows)
              for k in ('win', 'draw', 'loss', 'invalid', 'incomplete')}
    completed = counts['win'] + counts['draw'] + counts['loss']
    return {
        **counts, 'scheduled': len(rows), 'valid_completed': completed,
        'win_rate': counts['win'] / completed if completed else None,
        'score': (counts['win'] + 0.5 * counts['draw']) / completed if completed else None,
        'completion_rate': completed / len(rows) if rows else None,
        'illegal_actions': sum(sum(r['illegal_actions']) for r in rows),
    }


def check_seeds(checkpoint, seeds):
    start = checkpoint['config']['seed']
    stop = start + checkpoint['attempts']
    if any(start <= seed < stop for seed in seeds):
        raise ValueError('Evaluation seeds overlap training attempts. Choose --seed outside that range.')


def evaluate(run, *, checkpoint=None, opponents=('random', 'passive', 'initial'),
             opponent_checkpoint=None, compare_initial=False, duels=None,
             seed=None, max_decisions=None, output_dir=None):
    from ygobench.engine.full_duel import run_duel

    run = Path(run)
    trained_path = Path(checkpoint) if checkpoint else latest_checkpoint(run)
    initial_path = run / 'checkpoints/initial.pt'
    trained = load_checkpoint(trained_path)
    cfg = trained[2]['config']
    duels = cfg['eval_duels'] if duels is None else duels
    seed = cfg['eval_seed'] if seed is None else seed
    max_decisions = cfg['max_decisions'] if max_decisions is None else max_decisions
    if duels < 2 or duels % 2 or seed < 0 or max_decisions < 1:
        raise ValueError('Use a positive even duel count, nonnegative seed and positive decision limit.')
    if not opponents or len(set(opponents)) != len(opponents):
        raise ValueError('Choose distinct opponents')
    if set(opponents) - {'random', 'passive', 'initial', 'checkpoint'}:
        raise ValueError('Unknown opponent')
    if ('checkpoint' in opponents) != (opponent_checkpoint is not None):
        raise ValueError('Use --opponents checkpoint with --opponent-checkpoint PATH')
    deck = Path(cfg['deck'])
    if not deck.is_file():
        raise FileNotFoundError(f'Deck not found: {deck}. Run from YGO-Bench root.')
    torch.set_num_threads(cfg.get('torch_threads', 1))
    seeds = list(range(seed, seed + duels // 2))
    check_seeds(trained[2], seeds)
    initial = load_checkpoint(initial_path) if compare_initial or 'initial' in opponents else None
    other = load_checkpoint(Path(opponent_checkpoint)) if opponent_checkpoint else None
    for frozen in (initial, other):
        if frozen is not None:
            check_seeds(frozen[2], seeds)
            if frozen[2]['vocab'] != trained[2]['vocab']:
                raise ValueError('Checkpoint vocabularies differ; use matched experiments.')
    candidates = [('trained', trained, trained_path)]
    if compare_initial:
        candidates.insert(0, ('initial', initial, initial_path))

    output = Path(output_dir) if output_dir else run / 'evaluation' / trained_path.stem
    output.mkdir(parents=True, exist_ok=False)
    metadata = {
        'candidate_checkpoint': str(trained_path), 'candidate_update': trained[2]['update'],
        'initial_checkpoint': str(initial_path) if initial else None,
        'opponent_checkpoint': str(opponent_checkpoint) if other else None,
        'opponents': list(opponents), 'compare_initial': compare_initial,
        'deck': str(deck), 'seed_pairs': seeds, 'duels_per_matchup': duels,
        'max_decisions': max_decisions, 'sampling': 'categorical', 'device': 'cpu',
        'score_definition': '(wins + 0.5 * draws) / valid completed duels',
    }
    (output / 'config.json').write_text(json.dumps(metadata, indent=2) + '\n')
    report = {}
    for name, candidate, path in candidates:
        report[name] = {}
        for opponent in opponents:
            rows = []
            for engine_seed in seeds:
                for seat in (0, 1):
                    # Keep role RNG seeds fixed across the seat-swapped pair.
                    agent = EvaluationAgent(candidate[0], candidate[1], 2 * engine_seed)
                    opp_seed = 2 * engine_seed + 1
                    if opponent == 'random':
                        rival = RandomAgent(seed=opp_seed)
                    elif opponent == 'passive':
                        rival = PassiveAgent()
                    else:
                        frozen = initial if opponent == 'initial' else other
                        rival = EvaluationAgent(frozen[0], frozen[1], opp_seed)
                    agents = [agent, rival] if seat == 0 else [rival, agent]
                    folder = output / 'duels' / name / opponent / f'{engine_seed}_seat{seat}'
                    start = time.perf_counter()
                    result = run_duel(deck, deck, agent1=agents[0], agent2=agents[1],
                                      seed=engine_seed, max_decisions=max_decisions,
                                      output_dir=folder)
                    row = {
                        'candidate': name, 'checkpoint': str(path), 'opponent': opponent,
                        'seed': engine_seed, 'candidate_seat': seat, 'winner': result.winner,
                        'outcome': outcome(result, seat), 'termination': result.termination,
                        'illegal_actions': list(result.illegal_actions), 'decisions': result.decisions,
                        'seconds': time.perf_counter() - start,
                        'replay_path': str(result.replay_path),
                    }
                    rows.append(row)
                    with (output / 'games.jsonl').open('a') as f:
                        f.write(json.dumps(row, allow_nan=False) + '\n')
                    print(f'{name} vs {opponent} | {len(rows)}/{duels} | '
                          f'seed={engine_seed} seat={seat} | {row["outcome"]}', flush=True)
            stats = summarize(rows)
            stats['by_seat'] = {str(s): summarize([r for r in rows if r['candidate_seat'] == s])
                                for s in (0, 1)}
            report[name][opponent] = stats
            score = 'n/a' if stats['score'] is None else f'{stats["score"]:.1%}'
            print(f'  {name} vs {opponent}: W/D/L={stats["win"]}/{stats["draw"]}/{stats["loss"]} | '
                  f'score={score} | invalid={stats["invalid"]} incomplete={stats["incomplete"]}', flush=True)
            # Keep completed matchups on disk even if a later matchup fails.
            (output / 'summary.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Evaluation complete: {output}', flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', default='runs/ppo_test')
    parser.add_argument('--checkpoint', help='Path to candidate .pt (default: latest checkpoint in run)')
    parser.add_argument('--opponents', nargs='+', choices=('random', 'passive', 'initial', 'checkpoint'),
                        default=['random', 'passive', 'initial'])
    parser.add_argument('--opponent-checkpoint', help='Path to a frozen opponent .pt')
    parser.add_argument('--compare-initial', action='store_true', help='Also evaluate initial weights against the same opponents')
    parser.add_argument('--duels', type=int, help='Even number of duels per candidate/opponent matchup')
    parser.add_argument('--seed', type=int, help='First held-out engine seed')
    parser.add_argument('--max-decisions', type=int)
    parser.add_argument('--output-dir')
    evaluate(**vars(parser.parse_args()))


if __name__ == '__main__':
    main()
