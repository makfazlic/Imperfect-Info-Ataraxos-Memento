"""Run: uv run python -m ataraxos.test_model"""
import unittest
import torch
from torch.distributions import Categorical

from .model import ActorCritic
from .test_action_encoder import VOCAB, encode, ref


class TestModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = ActorCritic(len(VOCAB) + 3)
        c = ref(0)
        self.data = encode(0, 'select_chain', {'cards': [c]}, {'index': None}, {'index': 0})

    def test_outputs_and_gradients(self):
        logits, value = self.model(self.data)
        self.assertEqual(logits.shape, (2,))
        self.assertEqual(value.shape, ())
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(-1 <= value.item() <= 1)
        policy = Categorical(logits=logits)
        torch.testing.assert_close(policy.probs.sum(), torch.tensor(1.))
        loss = -policy.log_prob(torch.tensor(1)) + (value - 1).square()
        loss.backward()
        for p in self.model.parameters():
            self.assertIsNotNone(p.grad)
            self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(self.model.card_embedding.weight.grad.abs().sum().item(), 0)

    def test_action_permutation(self):
        perm = torch.tensor([1, 0])
        shuffled = {k: v[perm] if k.startswith('action_') else v for k, v in self.data.items()}
        logits, value = self.model(self.data)
        other_logits, other_value = self.model(shuffled)
        torch.testing.assert_close(other_logits, logits[perm])
        torch.testing.assert_close(other_value, value)

    def test_single_action_empty_board(self):
        data = encode(0, 'select_yesno', {}, {'accept': True})
        data['card_ids'] = data['card_ids'][:0]
        data['card_features'] = data['card_features'][:0]
        logits, value = self.model(data)
        self.assertEqual(logits.shape, (1,))
        self.assertTrue(torch.isfinite(value))
        torch.testing.assert_close(logits.softmax(dim=-1), torch.ones(1))

    def test_off_board_reference(self):
        data = encode(0, 'announce_card', {}, {'card_code': 101}, {'card_code': 102})
        logits, value = self.model(data)
        self.assertTrue(torch.isfinite(logits).all())
        self.assertTrue(torch.isfinite(value))
        self.assertTrue((data['action_card_refs'] == -1).all())


if __name__ == '__main__':
    unittest.main()
