"""Experiment settings for the lightweight PPO baseline."""
from dataclasses import dataclass, field

from .ppo import PPOConfig


@dataclass(frozen=True)
class TrainConfig:
    # Reproducibility and execution
    seed: int = 42
    device: str = "cpu"
    torch_threads: int = 1

    # Self-play (paths relative to the YGO-Bench root)
    deck: str = "resources/decks/YK_VB.ydk"
    updates: int = 10
    duels_per_update: int = 2
    max_attempts_per_update: int = 8
    max_decisions: int = 2000

    # Rollout buffer
    gamma: float = 1.0
    gae_lambda: float = 0.95
    td_lambda: float = 1.0

    # Reuse the existing PPO configuration and its validation.
    ppo: PPOConfig = field(default_factory=PPOConfig)

    # Checkpoints and independent evaluation
    output_dir: str = "runs/ppo_baseline"
    checkpoint_every: int = 5
    eval_seed: int = 100_000
    eval_duels: int = 20  # balanced seats against each fixed opponent

    # Storage management
    save_replays: bool = False
    min_free_disk_gb: float = 10.0

    def __post_init__(self):
        positive_ints = (
            self.torch_threads, self.updates, self.duels_per_update,
            self.max_attempts_per_update, self.max_decisions,
            self.checkpoint_every, self.eval_duels,
        )
        if any(type(n) is not int or n < 1 for n in positive_ints):
            raise ValueError("Training counts must be positive integers")
        if self.max_attempts_per_update < self.duels_per_update:
            raise ValueError("Attempt limit must cover the rollout target")
        if not all(0 <= x <= 1 for x in (
            self.gamma, self.gae_lambda, self.td_lambda
        )):
            raise ValueError("Discount and trace factors must be in [0, 1]")
        if self.device not in ("cpu", "mps"):
            raise ValueError("Choose cpu or mps")
        if self.eval_duels % 2:
            raise ValueError("Use an even evaluation count for balanced seats")
        if any(type(s) is not int or s < 0 for s in (self.seed, self.eval_seed)):
            raise ValueError("Seeds must be nonnegative integers")
        if self.eval_seed == self.seed:
            raise ValueError("Use a separate evaluation seed")
        if type(self.save_replays) is not bool:
            raise ValueError("save_replays must be a boolean")
        if not 0 <= self.min_free_disk_gb < float("inf"):
            raise ValueError("Minimum free disk space must be finite and nonnegative")
