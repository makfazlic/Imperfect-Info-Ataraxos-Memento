from dataclasses import dataclass
from math import isfinite, log

import torch
from torch import nn

from .buffer import RolloutBuffer
from .ppo import PPOConfig, PPOTrainer, policy_terms, normalized_advantages


@dataclass(frozen=True)
class MMDConfig(PPOConfig):
    # The magnet replaces the baseline's entropy bonus, not adds to it.
    entropy_coef: float = 0.0
    magnet_coef: float = 0.01
    behavior_kl_coef: float = 0.1

    def __post_init__(self):
        super().__post_init__()
        if self.entropy_coef != 0.0:
            raise ValueError('Use magnet_coef instead of entropy_coef for magnetic PPO')
        if not all(isfinite(x) and x >= 0 for x in
                   (self.magnet_coef, self.behavior_kl_coef)):
            raise ValueError('Magnetic coefficients must be finite and nonnegative')


def magnetic_policy_terms(logits: torch.Tensor, old_logits: torch.Tensor,
                          action: int, advantage: float, clip_range: float):
    """Return PPO surrogate, entropy, behavior KL, uniform magnet KL, clip flag.

    All entries of logits correspond to available actions. The behavior policy
    is detached by policy_terms. The magnet is fixed for this decision.
    """
    policy, entropy, behavior_kl, clipped = policy_terms(
        logits, old_logits, action, advantage, clip_range)
    magnet_kl = log(logits.numel()) - entropy
    return policy, entropy, behavior_kl, magnet_kl, clipped


class MMDTrainer(PPOTrainer):
    """Same rollout and optimizer mechanics as PPO with magnetic loss terms."""
    def __init__(self, model: nn.Module, config: MMDConfig | None = None,
                 *, seed: int = 42):
        if config is not None and not isinstance(config, MMDConfig):
            raise TypeError('MMDTrainer requires MMDConfig')
        super().__init__(model, config if config is not None else MMDConfig(), seed=seed)

    def update(self, buffer: RolloutBuffer) -> dict:
        """Optimize one fresh rollout with magnetic regularization. Caller must clear it after success.

        Accumulate one decision's gradient at a time: no padded action menus,
        no retained minibatch graphs. Optimizer steps once per minibatch.
        Policy/entropy means use only non-forced decisions; critic uses all.
        """
        rows = buffer.transitions
        if not rows:
            raise ValueError('Cannot update PPO with an empty rollout')
        cfg = self.config
        advantages = normalized_advantages(rows, cfg.normalize_advantages)
        if not all(isfinite(r.return_) for r in rows):
            raise ValueError('Non-finite value targets')
        # Current model has no dropout or batch norm. Keep eval mode, as in
        # rollout collection, to ensure identical behavior (autograd is on).
        self.model.eval()
        if cfg.verify_rollout:
            self._check_behavior(rows)
        sums = dict(policy_loss=0., value_loss=0., entropy=0., clip_fraction=0.,
                    grad_norm=0., loss=0., magnet_kl=0., behavior_kl=0.)
        policy_seen = value_seen = steps = 0
        for _ in range(cfg.epochs):
            order = torch.randperm(len(rows), generator=self.generator).tolist()
            for start in range(0, len(rows), cfg.minibatch_size):
                indices = order[start:start + cfg.minibatch_size]
                n = len(indices)
                choices = sum(rows[i].has_choice for i in indices)
                self.optimizer.zero_grad(set_to_none=True)
                batch_loss = 0.
                for i in indices:
                    row = rows[i]
                    logits, value = self._forward(row)
                    value_loss = (value - row.return_).square()
                    loss = cfg.value_coef * value_loss / n
                    sums['value_loss'] += value_loss.detach().item()
                    value_seen += 1
                    if row.has_choice:
                        policy, entropy, behavior_kl, magnet_kl, clipped = magnetic_policy_terms(
                            logits, row.old_logits, row.action_index,
                            advantages[i], cfg.clip_range)
                        loss = loss + (policy + cfg.magnet_coef * magnet_kl
                                       + cfg.behavior_kl_coef * behavior_kl) / choices
                        sums['magnet_kl'] += magnet_kl.detach().item()
                        sums['behavior_kl'] += behavior_kl.detach().item()
                        sums['policy_loss'] += policy.detach().item()
                        sums['entropy'] += entropy.detach().item()
                        sums['clip_fraction'] += clipped.detach().item()
                        policy_seen += 1
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Non-finite PPO loss')
                    batch_loss += loss.detach().item()
                    loss.backward()
                norm = nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm,
                                               error_if_nonfinite=True)
                self.optimizer.step()
                sums['grad_norm'] += norm.item()
                sums['loss'] += batch_loss
                steps += 1
        return {
            'transitions': len(rows), 'policy_decisions': buffer.policy_count,
            'optimizer_steps': steps,
            'policy_loss': sums['policy_loss'] / max(policy_seen, 1),
            'value_loss': sums['value_loss'] / value_seen,
            'entropy': sums['entropy'] / max(policy_seen, 1),
            'clip_fraction': sums['clip_fraction'] / max(policy_seen, 1),
            'grad_norm': sums['grad_norm'] / steps,
            'loss': sums['loss'] / steps,
            'kl_new_old': self._final_kl(rows),
            'magnet_kl': sums['magnet_kl'] / max(policy_seen, 1),
            'behavior_kl_during_update': sums['behavior_kl'] / max(policy_seen, 1),
            'magnet_coef': cfg.magnet_coef,
            'behavior_kl_coef': cfg.behavior_kl_coef,
        }
