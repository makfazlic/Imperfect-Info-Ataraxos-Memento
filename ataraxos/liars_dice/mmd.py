from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn

from ..magnets import DISTRIBUTIONS, Magnet, PolicyAverage
from .environment import game_table
from .ppo import PPOConfig, PPOTrainer


@dataclass(frozen=True)
class MMDConfig(PPOConfig):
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
    def __init__(self, model: nn.Module, config: MMDConfig | None = None,
                 *, seed: int = 42):
        if config is not None and not isinstance(config, MMDConfig):
            raise TypeError('MMDTrainer requires MMDConfig')
        super().__init__(model, config if config is not None else MMDConfig(), seed=seed)
        cfg = self.config
        if cfg.magnet == "none":
            if cfg.magnet_coef:
                raise ValueError("No magnet requires magnet_coef=0")
        elif cfg.magnet in DISTRIBUTIONS:
            _, info, legal = game_table()
            self.magnet = PolicyAverage(model, cfg.magnet, cfg.magnet_decay, info, legal)
        else:
            self.magnet = Magnet(model, cfg.magnet, cfg.magnet_decay, cfg.magnet_interval)

    @torch.no_grad()
    def reference_policy(self, indices, info, legal):
        if self.magnet is None:
            return None
        if isinstance(self.magnet, PolicyAverage):
            return self.magnet.log_probs[indices]
        if self.magnet.name == "uniform":
            return -(legal >= 0).sum(1, keepdim=True).float().log()
        return self.magnet.reference.batch(info, legal)[0].log_softmax(-1)
