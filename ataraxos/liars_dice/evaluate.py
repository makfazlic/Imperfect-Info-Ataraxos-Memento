"""Exact evaluation of stochastic policies over the full Liar's Dice game tree."""

from functools import cache

import pyspiel
import torch

from .encoder import encode
from .environment import GAME
from .model import ActorCritic


@cache
def information_sets():
    states = {}

    def visit(state):
        if state.is_terminal():
            return
        if not state.is_chance_node():
            key = state.information_state_string()
            if key not in states:
                states[key] = encode(state)
        for action in state.legal_actions():
            visit(state.child(action))

    visit(GAME.new_initial_state())
    return states


@torch.no_grad()
def evaluate(model: ActorCritic):
    table = {}
    entropy = 0.0
    for key, encoded in information_sets().items():
        logits, _ = model(encoded)
        logp = logits.double().log_softmax(0)
        probs = logp.exp()
        entropy -= (probs * logp).sum().item()
        table[key] = list(zip(encoded["legal"].tolist(), probs.tolist(), strict=True))

    policy = pyspiel.TabularPolicy(table)
    random_policy = pyspiel.UniformRandomPolicy(GAME)
    root = GAME.new_initial_state()
    first = pyspiel.expected_returns(root, [policy, random_policy], -1, True)[0]
    second = pyspiel.expected_returns(root, [random_policy, policy], -1, True)[1]
    return {
        "reward_vs_random": (first + second) / 2,
        "entropy": entropy / len(table),
        "exploitability": pyspiel.exploitability(GAME, policy),
    }
