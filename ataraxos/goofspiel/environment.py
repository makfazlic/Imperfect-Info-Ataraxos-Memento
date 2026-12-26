from functools import cache
import random

import pyspiel
import torch

from .buffer import RolloutBuffer, Transition
from .encoder import encode
from .model import ActorCritic

PARAMETERS = dict(players=2, num_cards=4, imp_info=True, points_order="random",
                  returns_type="win_loss")
GAME = pyspiel.convert_to_turn_based(pyspiel.load_game("goofspiel", PARAMETERS))
SCORE = "reward"
RUN_DIR = "goofspiel"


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


@cache
def game_table():
    states = information_sets()
    indices = {key: i for i, key in enumerate(states)}
    info = torch.stack([x["info"] for x in states.values()])
    legal = torch.nn.utils.rnn.pad_sequence([x["legal"] for x in states.values()],
                                           batch_first=True, padding_value=-1)
    return indices, info, legal


@torch.no_grad()
def rollout(model: ActorCritic, buffer: RolloutBuffer, seed: int, start: int, end: int):
    indices, info, legal = game_table()
    logits, values = model.batch(info, legal)
    probabilities = logits.softmax(-1)
    for hand in range(start, end):
        chance = random.Random(f"{seed}:deal:{hand}")
        actions = random.Random(f"{seed}:actions:{hand}")
        state = GAME.new_initial_state()
        histories = [[], []]
        while not state.is_terminal():
            if state.is_chance_node():
                outcomes, weights = zip(*state.chance_outcomes(), strict=True)
                state.apply_action(chance.choices(outcomes, weights)[0])
                continue
            i = indices[state.information_state_string()]
            count = len(state.legal_actions())
            index = actions.choices(range(count), probabilities[i, :count].tolist())[0]
            histories[state.current_player()].append(
                Transition(i, index, logits[i, :count].clone(), values[i].item()))
            state.apply_action(legal[i, index].item())
        for decisions, payoff in zip(histories, state.returns(), strict=True):
            buffer.add_player(decisions, payoff)
