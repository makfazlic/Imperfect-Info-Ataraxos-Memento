"""Undiscounted terminal chip returns and per-player generalized advantages."""

from dataclasses import dataclass, field

import torch


@dataclass
class Transition:
    encoded: dict[str, torch.Tensor]
    action_index: int
    old_logits: torch.Tensor
    value: float
    advantage: float = 0.0
    return_: float = 0.0

    @property
    def has_choice(self):
        return self.old_logits.numel() > 1


@dataclass
class RolloutBuffer:
    gae_lambda: float = 0.95
    transitions: list[Transition] = field(default_factory=list)

    @property
    def policy_count(self):
        return sum(row.has_choice for row in self.transitions)

    def add_player(self, decisions: list[Transition], payoff: float):
        # gamma = 1. Only the last decision receives the terminal payoff.
        target = payoff
        advantage = 0.0
        for row in reversed(decisions):
            advantage = target - row.value + self.gae_lambda * advantage
            row.advantage = advantage
            row.return_ = payoff
            target = row.value
        self.transitions.extend(decisions)
