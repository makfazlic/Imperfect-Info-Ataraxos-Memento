import copy
import math
import unittest
from dataclasses import replace

import torch

from .buffer import RolloutBuffer
from .model import ActorCritic
from .mmd import MMDConfig, MMDTrainer, magnetic_policy_terms
from .ppo import PPOConfig, PPOTrainer, policy_terms
from .test_action_encoder import VOCAB
from .test_ppo import rollout


class MagneticTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = ActorCritic(len(VOCAB) + 3)
        self.cfg = MMDConfig(epochs=2, minibatch_size=2,
                             normalize_advantages=False)

    def test_exact_kl_and_detached_behavior(self):
        new = torch.tensor([math.log(.8), math.log(.2)], requires_grad=True)
        old = torch.tensor([math.log(.3), math.log(.7)], requires_grad=True)
        _, _, kl, magnet, _ = magnetic_policy_terms(new, old, 0, 1., .2)
        self.assertAlmostEqual(kl.item(), .8*math.log(.8/.3)+.2*math.log(.2/.7), places=6)
        self.assertAlmostEqual(magnet.item(), .8*math.log(1.6)+.2*math.log(.4), places=6)
        (kl + magnet).backward()
        self.assertIsNone(old.grad)
        self.assertTrue(torch.isfinite(new.grad).all())

    def test_uniform_and_forced(self):
        for n in (1, 2, 3, 17):
            logits = torch.zeros(n, requires_grad=True)
            _, _, kl, magnet, _ = magnetic_policy_terms(logits, logits, 0, 1., .2)
            self.assertAlmostEqual(kl.item(), 0., places=6)
            self.assertAlmostEqual(magnet.item(), 0., places=6)

    def test_uniform_magnet_gradient_equals_entropy_bonus(self):
        logits = torch.tensor([-.4, .7, .1], dtype=torch.float64, requires_grad=True)
        old = torch.zeros_like(logits)
        policy, entropy, _, _ = policy_terms(logits, old, 0, .8, .2)
        g1, = torch.autograd.grad(policy - .01*entropy, logits)
        policy, _, _, magnet, _ = magnetic_policy_terms(logits, old, 0, .8, .2)
        g2, = torch.autograd.grad(policy + .01*magnet, logits)
        torch.testing.assert_close(g1, g2, rtol=1e-12, atol=1e-12)

    def test_behavior_penalty_restores_old_distribution(self):
        logits = torch.tensor([1., -1.], requires_grad=True)
        old = torch.zeros(2)
        _, _, kl, _, _ = magnetic_policy_terms(logits, old, 0, 0., .2)
        kl.backward()
        self.assertGreater(logits.grad[0].item(), 0.)
        self.assertLess(logits.grad[1].item(), 0.)

    def test_zero_coefficients_identical_to_ppo_without_entropy(self):
        baseline = copy.deepcopy(self.model)
        buffer = rollout(self.model)
        a = PPOTrainer(baseline, PPOConfig(epochs=2, minibatch_size=2,
                         normalize_advantages=False, entropy_coef=0.))
        b = MMDTrainer(self.model, replace(self.cfg, magnet_coef=0., behavior_kl_coef=0.))
        ma, mb = a.update(buffer), b.update(buffer)
        for key, param in baseline.state_dict().items():
            torch.testing.assert_close(param, self.model.state_dict()[key], rtol=0, atol=0)
        for key in ma:
            self.assertEqual(ma[key], mb[key])
        for key, state in a.optimizer.state_dict()['state'].items():
            for field, value in state.items():
                torch.testing.assert_close(value, b.optimizer.state_dict()['state'][key][field], rtol=0, atol=0)
        self.assertTrue(torch.equal(a.generator.get_state(), b.generator.get_state()))

    def test_update(self):
        buffer = rollout(self.model)
        row = buffer.transitions[0]
        old = row.old_logits.clone()
        metrics = MMDTrainer(self.model, self.cfg).update(buffer)
        self.assertTrue(all(math.isfinite(v) for v in metrics.values()))
        self.assertEqual(metrics['optimizer_steps'], 4)
        with torch.no_grad():
            new, _ = self.model(row.encoded)
        self.assertGreater(new.log_softmax(-1)[0].item(), row.old_log_prob)
        torch.testing.assert_close(old, row.old_logits, rtol=0, atol=0)

    def test_forced_critic_only(self):
        b = rollout(self.model, forced=True)
        before = copy.deepcopy(self.model.actor.state_dict())
        m = MMDTrainer(self.model, self.cfg).update(b)
        self.assertEqual(m['policy_decisions'], 0)
        self.assertEqual(m['magnet_kl'], 0.)
        self.assertEqual(m['behavior_kl_during_update'], 0.)
        for key, value in before.items():
            torch.testing.assert_close(value, self.model.actor.state_dict()[key], rtol=0, atol=0)

    def test_invalid_configuration_and_rollout(self):
        for kwargs in ({'magnet_coef': -1.}, {'behavior_kl_coef': float('nan')}, {'entropy_coef': .01}):
            with self.assertRaises(ValueError):
                MMDConfig(**kwargs)
        trainer = MMDTrainer(self.model, self.cfg)
        with self.assertRaises(ValueError):
            trainer.update(RolloutBuffer())
        b = rollout(self.model)
        b.transitions[-1] = replace(b.transitions[-1], value=.99)
        with self.assertRaises(ValueError):
            trainer.update(b)


if __name__ == '__main__':
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
