import pyspiel
import torch

from .environment import GAME, SCORE, game_table
from .model import ActorCritic


@torch.no_grad()
def evaluate(model: ActorCritic):
    indices, info, legal = game_table()
    logits, _ = model.batch(info, legal)
    logp = logits.double().log_softmax(-1)
    probs = logp.exp()
    entropy = -(probs * logp).sum().item()
    table = {key: [(a, p) for a, p in zip(actions, weights) if a >= 0]
             for key, actions, weights in zip(indices, legal.tolist(), probs.tolist(), strict=True)}

    policy = pyspiel.TabularPolicy(table)
    random_policy = pyspiel.UniformRandomPolicy(GAME)
    root = GAME.new_initial_state()
    first = pyspiel.expected_returns(root, [policy, random_policy], -1, True)[0]
    second = pyspiel.expected_returns(root, [random_policy, policy], -1, True)[1]
    return {
        f"{SCORE}_vs_random": (first + second) / 2,
        "entropy": entropy / len(table),
        "exploitability": pyspiel.exploitability(GAME, policy),
    }
