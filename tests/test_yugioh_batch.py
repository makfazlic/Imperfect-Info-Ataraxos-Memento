from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from ataraxos.yugioh.batch import log_policy, pack, terms
from ataraxos.yugioh.config import TrainConfig
from ataraxos.yugioh.model import ACTION_DIM, CARD_DIM, GLOBAL_DIM, ActorCritic
from ataraxos.yugioh.ppo import policy_terms
from ataraxos.yugioh.train import train


def sample(n, a, r):
    shape = (a, r)
    return dict(card_ids=torch.randint(0, 5, (n,)), card_features=torch.rand(n, CARD_DIM),
                global_features=torch.rand(GLOBAL_DIM), action_features=torch.rand(a, ACTION_DIM),
                action_card_refs=torch.randint(-1, n, shape), action_card_ids=torch.randint(0, 5, shape),
                action_card_roles=torch.randint(0, 6, shape), action_card_amounts=torch.rand(shape),
                action_card_mask=torch.rand(shape) > .3, action_card_features=torch.rand(*shape, CARD_DIM))


def test_gradient_equivalence():
    torch.manual_seed(42)
    model = ActorCritic(5)
    batched = deepcopy(model)
    sizes = [1, 5, 2, 1]
    rows = [SimpleNamespace(encoded=sample(i, a, i+1), old_logits=torch.randn(a))
            for i, a in enumerate(sizes)]
    adv = torch.tensor([0., 1., -1., 0.])
    loss = 0.
    for i, row in enumerate(rows):
        logits, v = model(row.encoded)
        loss = loss + (v - 1).square() / len(rows)
        if sizes[i] > 1:
            p, h, k, _ = policy_terms(logits, row.old_logits, 1, adv[i], .2)
            loss = loss + (p - .01*h + .1*k) / 2
    loss.backward()
    logits, values = batched.forward_batch(pack(rows, 'cpu'))
    old = log_policy(torch.cat([row.old_logits for row in rows]), sizes)
    p, h, k, _ = terms(log_policy(logits, sizes), old, torch.tensor([0,1,1,0]), adv, .2)
    total = (values - 1).square().mean() + (p - .01*h + .1*k)[1:3].mean()
    total.backward()
    torch.testing.assert_close(loss, total)
    for x, y in zip(model.parameters(), batched.parameters(), strict=True):
        torch.testing.assert_close(x.grad, y.grad, atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize("name", ["ppo", "uniform", "initial", "ema", "lagged"])
def test_resume(tmp_path, monkeypatch, name):
    def duel(*args, agent1, agent2, seed, **kwargs):
        torch.manual_seed(seed)
        for i, agent in enumerate((agent1, agent2)):
            x = sample(3, i+2, 2)
            with torch.no_grad():
                l, v = agent.model(x)
            agent.trajectory.append(dict(encoded=x, old_logits=l, action_index=i,
                                         old_log_prob=l.log_softmax(0)[i].item(), player=i,
                                         decision_type='test', value=v.item()))
        return SimpleNamespace(game_over=True, termination='game_over', decisions=2,
                               winner=seed % 2, illegal_actions=(0,0))

    monkeypatch.setattr('ygobench.engine.full_duel.run_duel', duel)
    options = {} if name == "ppo" else dict(algorithm='mmd', magnet_settings=dict(magnet=name, magnet_interval=2))
    def run(folder, stop):
        cfg = TrainConfig(output_dir=str(tmp_path / folder), updates=stop, min_free_disk_gb=0,
                          checkpoint_every=1)
        train(cfg, resume=True, **options)
        return torch.load(tmp_path / folder / 'checkpoints' / f'update_{stop:04d}.pt', weights_only=True)

    expected = run('full', 3)
    run('split', 1)
    with (tmp_path / 'split' / 'metrics.jsonl').open('a') as f:
        f.write('{"update":2')
    actual = run('split', 3)
    for key in ('model_state_dict', 'shuffle_rng_state', 'optimizer_state_dict', 'torch_rng_state'):
        torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
    if name != 'ppo':
        assert actual['magnet_state']['steps'] == 3
        torch.testing.assert_close(actual['magnet_state']['reference'],
                                   expected['magnet_state']['reference'], rtol=0, atol=0)
