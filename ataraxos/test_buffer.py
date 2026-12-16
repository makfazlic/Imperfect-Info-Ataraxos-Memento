"""Deterministic rollout tests; add --live to test real neural self-play."""
import sys
import unittest
from types import SimpleNamespace

import torch

from .buffer import RolloutBuffer, process_trajectory


def row(player=0, value=0.0, actions=2):
    logits = torch.arange(actions, dtype=torch.float32) / 10
    return dict(player=player, decision_type='test', action_index=0,
                encoded={'action_features': torch.zeros(actions, 3)},
                old_logits=logits, old_log_prob=logits.log_softmax(-1)[0].item(),
                value=value)


def result(winner=0, n=4, termination='game_over', illegal=(0, 0)):
    return SimpleNamespace(winner=winner, decisions=n, termination=termination,
                           game_over=termination == 'game_over', illegal_actions=illegal)


class BufferTests(unittest.TestCase):
    def test_terminal_rewards_and_seat_separation(self):
        b = RolloutBuffer(gae_lambda=1)
        self.assertTrue(b.add_duel(result(), [row(), row()], [row(1), row(1)]))
        self.assertEqual([x.reward for x in b.transitions], [0, 1, 0, -1])
        self.assertEqual([x.done for x in b.transitions], [False, True, False, True])
        self.assertEqual([x.return_ for x in b.transitions], [1, 1, -1, -1])
        self.assertEqual([x.advantage for x in b.transitions], [1, 1, -1, -1])

    def test_gae_and_independent_value_target(self):
        # deltas = [0.4 - 0.2, 1 - 0.4] = [0.2, 0.6]
        rows = process_trajectory([row(value=.2), row(value=.4)], player=0,
                                  outcome=1, gae_lambda=.5, td_lambda=.8)
        self.assertAlmostEqual(rows[0].advantage, .5)
        self.assertAlmostEqual(rows[0].return_, .88)
        self.assertAlmostEqual(rows[1].advantage, .6)
        self.assertAlmostEqual(rows[1].return_, 1.)

    def test_gamma(self):
        rows = process_trajectory([row(), row()], player=0, outcome=1,
                                  gamma=.9, gae_lambda=1, td_lambda=1)
        self.assertAlmostEqual(rows[0].return_, .9)
        self.assertAlmostEqual(rows[0].advantage, .9)

    def test_forced_and_draw(self):
        b = RolloutBuffer(gae_lambda=1)
        b.add_duel(result(winner=None, n=2), [row(actions=1, value=.3)], [row(1)])
        self.assertEqual(len(b), 2)
        self.assertEqual(b.policy_count, 1)
        self.assertAlmostEqual(b.transitions[0].advantage, -.3)
        self.assertEqual([r.return_ for r in b.transitions], [0., 0.])

    def test_reject_bad_duels(self):
        b = RolloutBuffer()
        t0, t1 = [row()], [row(1)]
        self.assertFalse(b.add_duel(result(n=2, termination='decision_budget_exhausted'), t0, t1))
        self.assertFalse(b.add_duel(result(n=2, illegal=(1, 0)), t0, t1))
        self.assertFalse(b.add_duel(result(n=3), t0, t1))
        self.assertEqual(len(b), 0)
        self.assertEqual(sum(b.rejected_duels.values()), 3)

    def test_atomic_validation(self):
        b = RolloutBuffer()
        with self.assertRaises(ValueError):
            b.add_duel(result(n=2), [row()], [row()])
        bad = row(1)
        bad['old_log_prob'] = 42.
        with self.assertRaises(ValueError):
            b.add_duel(result(n=2), [row()], [bad])
        self.assertEqual(len(b), 0)

    def test_multiple_duels_reset_and_logits(self):
        b = RolloutBuffer()
        t0, t1 = [row()], [row(1)]
        b.add_duel(result(n=2), t0, t1)
        torch.testing.assert_close(b.transitions[0].old_logits, t0[0]['old_logits'])
        t0.clear(); t1.clear()
        self.assertEqual(len(b), 2)
        b.add_duel(result(n=2, winner=1), [row()], [row(1)])
        self.assertEqual(b.accepted_duels, 2)
        self.assertEqual([r.return_ for r in b.transitions], [1, -1, -1, 1])
        b.clear()
        self.assertEqual(len(b), 0)
        self.assertEqual(b.accepted_duels, 0)


def live_test():
    from pathlib import Path
    from .agent import AtaraxosAgent
    from .encoder import build_card_vocab
    from .model import ActorCritic
    from ygobench.engine.full_duel import run_duel

    torch.manual_seed(42)
    torch.set_num_threads(1)
    vocab = build_card_vocab()
    model = ActorCritic(len(vocab) + 3)
    agents = [AtaraxosAgent(seed=s, model=model, vocab=vocab, record_raw=False)
              for s in (42, 43)]
    deck = Path('resources/decks/YK_VB.ydk')
    b = RolloutBuffer()
    for seed in (42, 43):
        r = run_duel(deck, deck, agent1=agents[0], agent2=agents[1],
                     seed=seed, max_decisions=2000)
        accepted = b.add_duel(r, agents[0].trajectory, agents[1].trajectory)
        print(f'Duel {seed}: {r.termination}, illegal={r.illegal_actions}, accepted={accepted}')
    assert b.accepted_duels > 0, 'No clean terminal duels collected'
    assert all(-1.00001 <= t.return_ <= 1.00001 for t in b.transitions)
    assert all(torch.isfinite(torch.tensor(t.advantage)) for t in b.transitions)
    print('Accepted duels:', b.accepted_duels)
    print('Rejected duels:', dict(b.rejected_duels))
    print('Transitions:', len(b), '| Policy decisions:', b.policy_count)
    print('Live buffer checks passed.')


if __name__ == '__main__':
    live = '--live' in sys.argv
    if live:
        sys.argv.remove('--live')
    suite = unittest.main(exit=False)
    if not suite.result.wasSuccessful():
        sys.exit(1)
    if live:
        live_test()
