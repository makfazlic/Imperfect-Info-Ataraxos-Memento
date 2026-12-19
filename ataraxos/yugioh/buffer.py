from collections import Counter
from dataclasses import dataclass
from math import isfinite
from typing import Sequence

import torch


@dataclass(frozen=True)
class Transition:
    encoded: dict[str, torch.Tensor]
    action_index: int
    old_logits: torch.Tensor
    old_log_prob: float
    value: float
    player: int
    decision_type: str
    reward: float
    done: bool
    advantage: float
    return_: float

    @property
    def has_choice(self) -> bool:
        return self.old_logits.numel() > 1


def process_trajectory(trajectory: Sequence[dict], *, player: int,
                       outcome: float, gamma: float = 1.0,
                       gae_lambda: float = 0.95,
                       td_lambda: float = 1.0) -> list[Transition]:
    """One seat's decisions in chronological order; terminal outcome at its last row.

    Discounting counts own decisions, not engine messages or alternating turns.
    Advantage and scalar TD(lambda) target can use different trace lengths.
    """
    if player not in (0, 1) or outcome not in (-1.0, 0.0, 1.0):
        raise ValueError("Invalid seat or terminal outcome")
    if not all(0 <= x <= 1 for x in (gamma, gae_lambda, td_lambda)):
        raise ValueError("gamma and lambdas must be in [0, 1]")

    rows = []
    next_value = advantage = value_trace = 0.0
    for i in range(len(trajectory) - 1, -1, -1):
        e = trajectory[i]
        if e['player'] != player:
            raise ValueError("A trajectory must contain only one seat")
        if not all(k in e for k in ('encoded', 'old_logits', 'old_log_prob', 'value')):
            raise ValueError("Training requires a neural-agent rollout")
        logits = e['old_logits']
        action = e['action_index']
        value = float(e['value'])
        log_prob = float(e['old_log_prob'])
        if (logits.ndim != 1 or logits.requires_grad or not logits.numel()
                or not 0 <= action < logits.numel()
                or logits.numel() != len(e['encoded']['action_features'])
                or not torch.isfinite(logits).all()
                or not isfinite(value) or not isfinite(log_prob)
                or any(t.requires_grad for t in e['encoded'].values())):
            raise ValueError("Invalid rollout transition")
        if not -1.000001 <= value <= 1.000001:
            raise ValueError("Critic value outside expected range")
        expected = logits.log_softmax(-1)[action].item()
        if abs(expected - log_prob) > 1e-5:
            raise ValueError("Stored log probability disagrees with behavior logits")

        done = i == len(trajectory) - 1
        reward = float(outcome) if done else 0.0
        delta = reward + gamma * next_value - value
        advantage = delta + gamma * gae_lambda * advantage
        value_trace = delta + gamma * td_lambda * value_trace
        rows.append(Transition(
            encoded=e['encoded'], action_index=action, old_logits=logits,
            old_log_prob=log_prob, value=value, player=player,
            decision_type=e['decision_type'], reward=reward, done=done,
            advantage=advantage, return_=value + value_trace,
        ))
        next_value = value
    return rows[::-1]


class RolloutBuffer:
    """Collect clean completed duels under one frozen behavior policy.

    Do not add trajectories from different policy versions. Consume the rows
    for a PPO/MMD update, then clear before collecting the next rollout batch.
    Agent reset clears its list, not the tensors retained here.
    """
    def __init__(self, *, gamma: float = 1.0, gae_lambda: float = 0.95,
                 td_lambda: float = 1.0):
        if not all(0 <= x <= 1 for x in (gamma, gae_lambda, td_lambda)):
            raise ValueError("gamma and lambdas must be in [0, 1]")
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.td_lambda = td_lambda
        self.clear()

    def clear(self) -> None:
        self.transitions: list[Transition] = []
        self.accepted_duels = 0
        self.rejected_duels: Counter = Counter()

    def __len__(self) -> int:
        return len(self.transitions)

    @property
    def policy_count(self) -> int:
        return sum(row.has_choice for row in self.transitions)

    def add_duel(self, result, trajectory0: Sequence[dict],
                 trajectory1: Sequence[dict]) -> bool:
        """Reject incomplete/invalid duels; never treat truncation as a draw."""
        if any(result.illegal_actions):
            self.rejected_duels['illegal_actions'] += 1
            return False
        if not result.game_over or result.termination != 'game_over':
            self.rejected_duels[result.termination] += 1
            return False
        if result.winner not in (0, 1, None):
            raise ValueError("Unrecognized duel winner")
        if len(trajectory0) + len(trajectory1) != result.decisions:
            self.rejected_duels['decision_count_mismatch'] += 1
            return False
        if not trajectory0 and not trajectory1:
            self.rejected_duels['empty_duel'] += 1
            return False

        # Build both seats before committing anything to the buffer.
        rows = []
        for player, trajectory in enumerate((trajectory0, trajectory1)):
            outcome = (0.0 if result.winner is None else
                       1.0 if result.winner == player else -1.0)
            rows.extend(process_trajectory(
                trajectory, player=player, outcome=outcome,
                gamma=self.gamma, gae_lambda=self.gae_lambda,
                td_lambda=self.td_lambda,
            ))
        self.transitions.extend(rows)
        self.accepted_duels += 1
        return True
