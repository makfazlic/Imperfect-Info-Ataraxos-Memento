"""Two-seat self-play with a frozen behavior policy."""

import random

import pyspiel
import torch

from .buffer import RolloutBuffer, Transition
from .encoder import encode
from .model import ActorCritic

GAME = pyspiel.load_game("liars_dice")
# OpenSpiel's default reset-face order: quantity first, then face, then Liar.
ACTIONS = tuple(f"bid_{n}_{f}" for n in (1, 2) for f in range(1, 7)) + ("liar",)


def decision_groups(legal):
    """Masks and bid categories for the default one-die-per-player game."""
    one = (slice(0, 6), "One")
    two = (slice(6, 12), "Two")
    liar = (slice(12, 13), "Liar")
    return [
        ("Opening", ~legal[:, 12], [one, two]),
        ("Facing one", legal[:, 12] & legal[:, 6], [one, two, liar]),
        ("Facing two", ~legal[:, 6] & legal[:, 11], [two, liar]),
    ]


@torch.no_grad()
def play_hand(model: ActorCritic, buffer: RolloutBuffer, seed: int, hand: int):
    chance = random.Random(f"{seed}:deal:{hand}")
    actions = random.Random(f"{seed}:actions:{hand}")
    state = GAME.new_initial_state()
    histories = [[], []]
    while not state.is_terminal():
        if state.is_chance_node():
            rolls, weights = zip(*state.chance_outcomes(), strict=True)
            state.apply_action(chance.choices(rolls, weights)[0])
            continue

        encoded = encode(state)
        logits, value = model(encoded)
        index = actions.choices(range(len(logits)), logits.softmax(0).tolist())[0]
        histories[state.current_player()].append(Transition(encoded, index, logits, value.item()))
        state.apply_action(encoded["legal"][index].item())

    for decisions, payoff in zip(histories, state.returns(), strict=True):
        buffer.add_player(decisions, payoff)
