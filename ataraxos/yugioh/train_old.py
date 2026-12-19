"""Train the PPO baseline with fresh full-duel self-play rollouts."""
import argparse
import json
import random
import time
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .agent import AtaraxosAgent
from .buffer import RolloutBuffer
from .config import TrainConfig
from .encoder import build_card_vocab
from .model import ActorCritic
from .ppo import PPOTrainer


def save_checkpoint(path, model, trainer, vocab, config, update, attempts):
    """Save a completed update atomically; preserve the exact vocabulary."""
    tmp = path.with_suffix('.tmp')
    torch.save({
        'algorithm': 'ppo',
        'update': update,
        'attempts': attempts,
        'config': asdict(config),
        'vocab': vocab,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': trainer.optimizer.state_dict(),
        'shuffle_rng_state': trainer.generator.get_state(),
        'torch_rng_state': torch.get_rng_state(),
    }, tmp)
    tmp.replace(path)


def train(config: TrainConfig):
    from ygobench.engine.full_duel import run_duel

    deck = Path(config.deck)
    if not deck.is_file():
        raise FileNotFoundError(f'Deck not found: {deck}. Run from YGO-Bench root.')
    if config.device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS is unavailable; use --device cpu.')
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    torch.set_num_threads(config.torch_threads)
    vocab = build_card_vocab()
    model = ActorCritic(len(vocab) + 3).to(config.device)
    trainer = PPOTrainer(model, config.ppo, seed=config.seed)
    buffer = RolloutBuffer(gamma=config.gamma, gae_lambda=config.gae_lambda,
                           td_lambda=config.td_lambda)

    # A run is an independent experiment. Never overwrite previous results.
    output = Path(config.output_dir)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'checkpoints').mkdir()
    (output / 'duels').mkdir()
    (output / 'config.json').write_text(json.dumps(asdict(config), indent=2) + '\n')
    attempts = total_transitions = total_policy = total_accepted = 0
    save_checkpoint(output / 'checkpoints/initial.pt', model, trainer, vocab,
                    config, 0, attempts)
    print(f'PPO | device={config.device} | deck={deck.name} | '
          f'parameters={sum(p.numel() for p in model.parameters()):,}', flush=True)

    for update in range(1, config.updates + 1):
        buffer.clear()
        model.eval()
        start = time.perf_counter()
        wins = [0, 0]
        draws = 0
        attempted_decisions = 0
        illegal_actions = 0
        attempt_count = 0

        # No optimizer steps until the entire rollout is collected.
        while (buffer.accepted_duels < config.duels_per_update
               and attempt_count < config.max_attempts_per_update):
            seed = config.seed + attempts
            # Keep training engine seeds separate from the reserved evaluation range.
            if config.eval_seed <= seed < config.eval_seed + config.eval_duels:
                raise RuntimeError('Training seed overlaps reserved evaluation seeds.')
            agents = [AtaraxosAgent(seed=2 * seed + seat, model=model,
                                    vocab=vocab, record_raw=False)
                      for seat in (0, 1)]
            attempts += 1
            attempt_count += 1
            result = run_duel(deck, deck, agent1=agents[0], agent2=agents[1],
                              seed=seed, max_decisions=config.max_decisions,
                              output_dir=output / 'duels' / f'{attempts:06d}')
            attempted_decisions += result.decisions
            illegal_actions += sum(result.illegal_actions)
            accepted = buffer.add_duel(result, agents[0].trajectory, agents[1].trajectory)
            for agent in agents:
                agent.trajectory.clear()  # buffer owns the accepted tensor references
            if accepted:
                if result.winner is None:
                    draws += 1
                else:
                    wins[result.winner] += 1
            print(f'Update {update}/{config.updates} | duel {attempt_count} | '
                  f'{result.termination} | decisions={result.decisions} | '
                  f'accepted={accepted}', flush=True)

        if buffer.accepted_duels != config.duels_per_update or not buffer.policy_count:
            raise RuntimeError(f'Insufficient usable rollout: {buffer.accepted_duels} '
                               f'accepted, {buffer.policy_count} policy decisions, '
                               f'rejected={dict(buffer.rejected_duels)}. '
                               'No optimization performed for this update.')

        rollout_seconds = time.perf_counter() - start
        start = time.perf_counter()
        metrics = trainer.update(buffer)
        optimization_seconds = time.perf_counter() - start
        total_transitions += len(buffer)
        total_policy += buffer.policy_count
        total_accepted += buffer.accepted_duels
        row = {
            'update': update, 'attempts': attempt_count, 'total_attempts': attempts,
            'accepted_duels': buffer.accepted_duels, 'total_accepted_duels': total_accepted,
            'rejected_duels': dict(buffer.rejected_duels), 'wins_by_seat': wins,
            'draws': draws, 'attempted_decisions': attempted_decisions,
            'illegal_actions': illegal_actions, 'total_transitions': total_transitions,
            'total_policy_decisions': total_policy, 'rollout_seconds': rollout_seconds,
            'optimization_seconds': optimization_seconds, **metrics,
        }
        # Checkpoint before recording completion at scheduled boundaries.
        if update % config.checkpoint_every == 0 or update == config.updates:
            save_checkpoint(output / 'checkpoints' / f'update_{update:04d}.pt',
                            model, trainer, vocab, config, update, attempts)
        with (output / 'metrics.jsonl').open('a') as file:
            file.write(json.dumps(row, allow_nan=False) + '\n')
        print(f'  PPO: policy={metrics["policy_loss"]:.5f} '
              f'value={metrics["value_loss"]:.5f} KL={metrics["kl_new_old"]:.6g} '
              f'clip={metrics["clip_fraction"]:.3f} '
              f'rollout={rollout_seconds:.1f}s optimize={optimization_seconds:.1f}s',
              flush=True)
        buffer.clear()  # never reuse data from the previous policy

    print(f'Training complete. Results: {output}', flush=True)
    return output


def main():
    defaults = TrainConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--updates', type=int, default=defaults.updates)
    parser.add_argument('--duels-per-update', type=int, default=defaults.duels_per_update)
    parser.add_argument('--max-attempts-per-update', type=int)
    parser.add_argument('--max-decisions', type=int, default=defaults.max_decisions)
    parser.add_argument('--checkpoint-every', type=int, default=defaults.checkpoint_every)
    parser.add_argument('--epochs', type=int, default=defaults.ppo.epochs)
    parser.add_argument('--seed', type=int, default=defaults.seed)
    parser.add_argument('--deck', default=defaults.deck)
    parser.add_argument('--device', choices=('cpu', 'mps'), default=defaults.device)
    parser.add_argument('--output-dir', default=defaults.output_dir)
    args = parser.parse_args()
    attempt_limit = (args.max_attempts_per_update if args.max_attempts_per_update is not None
                     else max(defaults.max_attempts_per_update, args.duels_per_update * 4))
    config = replace(defaults, updates=args.updates, duels_per_update=args.duels_per_update,
                     max_attempts_per_update=attempt_limit, max_decisions=args.max_decisions,
                     checkpoint_every=args.checkpoint_every, seed=args.seed, deck=args.deck,
                     device=args.device, output_dir=args.output_dir,
                     ppo=replace(defaults.ppo, epochs=args.epochs))
    train(config)


if __name__ == '__main__':
    main()
