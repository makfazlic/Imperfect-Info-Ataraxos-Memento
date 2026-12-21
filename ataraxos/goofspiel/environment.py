"""Two-seat self-play with a frozen behavior policy."""

import random

import pyspiel
import torch

from .buffer import RolloutBuffer, Transition
from .encoder import encode
from .model import ActorCritic

PARAMETERS = dict(players=2, num_cards=4, imp_info=True, points_order="random",
                  returns_type="win_loss")
# OpenSpiel buffers both bids privately before resolving the simultaneous move.
GAME = pyspiel.convert_to_turn_based(pyspiel.load_game("goofspiel", PARAMETERS))
ACTIONS = tuple(f"bid_{i + 1}" for i in range(GAME.num_distinct_actions()))


def decision_groups(legal):
    """Group by remaining hand size. OpenSpiel plays the forced last bid."""
    bids = [(slice(i, i + 1), str(i + 1)) for i in range(len(ACTIONS))]
    remaining = legal.sum(axis=1)
    return [(f"Round {i + 1}", remaining == len(ACTIONS) - i, bids)
            for i in range(len(ACTIONS) - 1)]


@torch.no_grad()
def play_hand(model: ActorCritic, buffer: RolloutBuffer, seed: int, hand: int):
    chance = random.Random(f"{seed}:deal:{hand}")
    actions = random.Random(f"{seed}:actions:{hand}")
    state = GAME.new_initial_state()
    histories = [[], []]
    while not state.is_terminal():
        if state.is_chance_node():
            prizes, weights = zip(*state.chance_outcomes(), strict=True)
            state.apply_action(chance.choices(prizes, weights)[0])
            continue

        encoded = encode(state)
        logits, value = model(encoded)
        index = actions.choices(range(len(logits)), logits.softmax(0).tolist())[0]
        histories[state.current_player()].append(Transition(encoded, index, logits, value.item()))
        state.apply_action(encoded["legal"][index].item())

    for decisions, payoff in zip(histories, state.returns(), strict=True):
        buffer.add_player(decisions, payoff)
