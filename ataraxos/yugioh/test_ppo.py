"""Run with python -m ataraxos.test_ppo [--live]."""
import sys
import unittest
from dataclasses import replace
from math import log, isfinite

import torch

from .buffer import RolloutBuffer, process_trajectory
from .model import ActorCritic
from .ppo import PPOConfig, PPOTrainer, policy_terms, normalized_advantages
from .test_action_encoder import VOCAB, encode, ref


def rollout(model, forced=False):
    menu = encode(0, 'select_chain', {'cards': [ref(0)]},
                  {'index': None}, {'index': 0})
    if forced:
        menu = encode(0, 'select_yesno', {}, {'accept': True})
    with torch.no_grad():
        logits, value = model(menu)
    row = dict(encoded=menu, player=0, decision_type='test', action_index=0,
               old_logits=logits, old_log_prob=logits.log_softmax(-1)[0].item(),
               value=value.item())
    buffer = RolloutBuffer(gae_lambda=1)
    buffer.transitions.extend(process_trajectory([row] * 4, player=0, outcome=1,
                                                 gae_lambda=1))
    return buffer


class PPOTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = ActorCritic(len(VOCAB) + 3)
        self.config = PPOConfig(epochs=2, minibatch_size=2,
                                normalize_advantages=False)

    def test_policy_ratio_and_kl(self):
        logits = torch.tensor([0., 0.], requires_grad=True)
        old = logits.detach().clone()
        loss, entropy, kl, clip = policy_terms(logits, old, 0, 1., .2)
        self.assertAlmostEqual(loss.item(), -1.)
        self.assertAlmostEqual(entropy.item(), log(2), places=6)
        self.assertAlmostEqual(kl.item(), 0.)
        self.assertEqual(clip.item(), 0.)
        loss.backward()
        self.assertLess(logits.grad[0].item(), 0.)
        self.assertGreater(logits.grad[1].item(), 0.)

    def test_clipping_both_advantage_signs(self):
        old = torch.zeros(2)
        high = torch.tensor([log(.9), log(.1)])  # ratio 1.8
        low = high.flip(0)                      # ratio 0.2
        for logits, advantage, expected in ((high, 1., -1.2), (low, -1., .8),
                                             (high, -1., 1.8), (low, 1., -.2)):
            loss, _, _, clip = policy_terms(logits, old, 0, advantage, .2)
            self.assertAlmostEqual(loss.item(), expected, places=6)
            self.assertEqual(clip.item(), 1.)
        _, _, kl, _ = policy_terms(high, old, 0, 1., .2)
        self.assertAlmostEqual(kl.item(), .9*log(1.8)+.1*log(.2), places=6)

    def test_normalization_excludes_forced(self):
        rows = rollout(self.model).transitions
        forced = rollout(self.model, forced=True).transitions[0]
        rows = [replace(rows[0], advantage=1.), replace(rows[1], advantage=3.),
                replace(forced, advantage=100.)]
        self.assertEqual(normalized_advantages(rows), [-1., 1., 0.])
        self.assertEqual(normalized_advantages(rows, False), [1., 3., 0.])
        self.assertEqual(normalized_advantages(rows[:1]), [1.])

    def test_update_increases_rewarded_action(self):
        b = rollout(self.model)
        row = b.transitions[0]
        before = row.old_log_prob
        saved = row.old_logits.clone()
        trainer = PPOTrainer(self.model, self.config)
        metrics = trainer.update(b)
        with torch.no_grad():
            logits, _ = self.model(row.encoded)
        self.assertGreater(logits.log_softmax(-1)[0].item(), before)
        self.assertTrue(all(isfinite(v) for v in metrics.values()))
        self.assertEqual(metrics['optimizer_steps'], 4)
        torch.testing.assert_close(saved, row.old_logits)
        self.assertEqual(len(b), 4)

    def test_forced_critic_only(self):
        b = rollout(self.model, forced=True)
        before = [p.detach().clone() for p in self.model.actor.parameters()]
        critic_before = [p.detach().clone() for p in self.model.critic.parameters()]
        metrics = PPOTrainer(self.model, self.config).update(b)
        self.assertEqual(metrics['policy_decisions'], 0)
        self.assertEqual(metrics['policy_loss'], 0.)
        for p, old in zip(self.model.actor.parameters(), before):
            torch.testing.assert_close(p, old, rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(p, old) for p, old in
                            zip(self.model.critic.parameters(), critic_before)))

    def test_empty_and_stale_rollout_rejected(self):
        trainer = PPOTrainer(self.model, self.config)
        with self.assertRaises(ValueError):
            trainer.update(RolloutBuffer())
        b = rollout(self.model)
        b.transitions[-1] = replace(b.transitions[-1], value=.99)
        before = [p.detach().clone() for p in self.model.parameters()]
        with self.assertRaises(ValueError):
            trainer.update(b)
        for p, old in zip(self.model.parameters(), before):
            torch.testing.assert_close(p, old, rtol=0, atol=0)


def live_test():
    from pathlib import Path
    from .agent import AtaraxosAgent
    from .encoder import build_card_vocab
    from ygobench.engine.full_duel import run_duel

    torch.manual_seed(42)
    vocab = build_card_vocab()
    model = ActorCritic(len(vocab) + 3)
    agents = [AtaraxosAgent(seed=s, model=model, vocab=vocab, record_raw=False)
              for s in (42, 43)]
    b = RolloutBuffer()
    deck = Path('resources/decks/YK_VB.ydk')
    for seed in (42, 43):
        r = run_duel(deck, deck, agent1=agents[0], agent2=agents[1], seed=seed,
                     max_decisions=2000)
        accepted = b.add_duel(r, agents[0].trajectory, agents[1].trajectory)
        print(f'Duel {seed}: {r.termination}, accepted={accepted}', flush=True)
    assert b.accepted_duels > 0 and b.policy_count > 0, 'No usable policy data'
    before = [p.detach().clone() for p in model.parameters()]
    trainer = PPOTrainer(model, PPOConfig(epochs=1))
    metrics = trainer.update(b)
    assert all(isfinite(v) for v in metrics.values())
    assert any(not torch.equal(p, old) for p, old in zip(model.parameters(), before))
    for key, value in metrics.items():
        print(f'{key}: {value:.6g}')
    b.clear()
    print('Live PPO update passed.')


if __name__ == '__main__':
    torch.set_num_threads(1)
    live = '--live' in sys.argv
    if live:
        sys.argv.remove('--live')
    suite = unittest.main(exit=False)
    if not suite.result.wasSuccessful():
        sys.exit(1)
    if live:
        live_test()
