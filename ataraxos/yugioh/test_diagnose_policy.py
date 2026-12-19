"""Compare the initial and trained PPO policies on identical real observations."""
import argparse
from pathlib import Path

import torch

from .agent import AtaraxosAgent
from .buffer import RolloutBuffer
from .model import ActorCritic
from ygobench.engine.full_duel import run_duel


def load(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = ActorCritic(len(checkpoint['vocab']) + 3)
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.eval(), checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', nargs='?', default='runs/ppo_test')
    parser.add_argument('--checkpoint', default='update_0002.pt')
    parser.add_argument('--seed', type=int, default=200000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    folder = Path(args.run)
    initial, old = load(folder / 'checkpoints/initial.pt')
    trained, new = load(folder / 'checkpoints' / args.checkpoint)
    if old['vocab'] != new['vocab']:
        raise ValueError('Checkpoint vocabularies differ')
    for name in ('actor', 'critic', 'card_embedding', 'action_encoder', 'state_encoder'):
        before = dict(getattr(initial, name).named_parameters())
        after = dict(getattr(trained, name).named_parameters())
        delta = sum((after[k].detach() - p.detach()).double().square().sum().item()
                    for k, p in before.items()) ** 0.5
        norm = sum(p.detach().double().square().sum().item() for p in before.values()) ** 0.5
        print(f'{name}: parameter L2 change={delta:.6g}, relative={delta/max(norm, 1e-12):.6g}')

    cfg = old['config']
    deck = Path(cfg['deck'])
    agents = [AtaraxosAgent(seed=2*args.seed+i, model=initial, vocab=old['vocab'],
                            record_raw=False) for i in (0, 1)]
    result = run_duel(deck, deck, agent1=agents[0], agent2=agents[1],
                      seed=args.seed, max_decisions=cfg['max_decisions'],
                      output_dir=folder / 'diagnostics' / f'seed_{args.seed}')
    buffer = RolloutBuffer(gamma=cfg['gamma'], gae_lambda=cfg['gae_lambda'],
                           td_lambda=cfg['td_lambda'])
    if not buffer.add_duel(result, agents[0].trajectory, agents[1].trajectory):
        raise RuntimeError(f'Unusable diagnostic duel: {dict(buffer.rejected_duels)}; try another seed')
    kl, tv, top_change, value_change, advantages = [], [], [], [], []
    with torch.no_grad():
        for row in buffer.transitions:
            logits, value = trained(row.encoded)
            value_change.append(abs(value.item() - row.value))
            if not row.has_choice:
                continue
            p = logits.double().log_softmax(-1)
            q = row.old_logits.double().log_softmax(-1)
            kl.append((p.exp() * (p-q)).sum().item())
            tv.append((p.exp()-q.exp()).abs().sum().item()/2)
            top_change.append(int(p.argmax() != q.argmax()))
            advantages.append(abs(row.advantage))
    if not kl:
        raise RuntimeError('No genuine choices in diagnostic duel')
    mean = lambda x: sum(x)/len(x)
    print(f'Choices: {len(kl)} / {len(buffer)}')
    print(f'Mean KL(trained || initial): {mean(kl):.8g}')
    print(f'Mean total variation: {mean(tv):.6g}; max: {max(tv):.6g}')
    print(f'Argmax changed: {mean(top_change):.2%}')
    print(f'Mean absolute value change: {mean(value_change):.6g}')
    print(f'Raw |GAE| mean: {mean(advantages):.6g}; median: {torch.tensor(advantages).median().item():.6g}')


if __name__ == '__main__':
    main()
