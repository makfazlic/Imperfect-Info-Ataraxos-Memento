"""Shared settings for paired Goofspiel self-play experiments."""

from dataclasses import dataclass, field

from .ppo import PPOConfig


@dataclass(frozen=True)
class TrainConfig:
    games: int = 50_000
    games_per_update: int = 256
    eval_every: int = 20  # updates
    gae_lambda: float = 0.95
    ppo: PPOConfig = field(default_factory=PPOConfig)
