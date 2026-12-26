from dataclasses import dataclass
from math import isfinite

from torch import nn

from ..magnets import Magnet
from .buffer import RolloutBuffer
from .ppo import PPOConfig, PPOTrainer


@dataclass(frozen=True)
class MMDConfig(PPOConfig):
    # The magnet replaces the baseline's entropy bonus, not adds to it.
    entropy_coef: float = 0.0
    magnet: str = "uniform"
    magnet_decay: float = 0.99
    magnet_interval: int = 20
    magnet_coef: float = 0.01
    behavior_kl_coef: float = 0.1

    def __post_init__(self):
        super().__post_init__()
        if self.entropy_coef != 0.0:
            raise ValueError('Use magnet_coef instead of entropy_coef for magnetic PPO')
        if not all(isfinite(x) and x >= 0 for x in
                   (self.magnet_coef, self.behavior_kl_coef)):
            raise ValueError('Magnetic coefficients must be finite and nonnegative')


class MMDTrainer(PPOTrainer):
    """Same rollout and optimizer mechanics as PPO with magnetic loss terms."""
    def __init__(self, model: nn.Module, config: MMDConfig | None = None,
                 *, seed: int = 42):
        if config is not None and not isinstance(config, MMDConfig):
            raise TypeError('MMDTrainer requires MMDConfig')
        super().__init__(model, config if config is not None else MMDConfig(), seed=seed)
        cfg = self.config
        self.magnet = Magnet(model, cfg.magnet, cfg.magnet_decay, cfg.magnet_interval)
