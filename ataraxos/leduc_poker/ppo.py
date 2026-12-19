"""Clipped PPO baseline for variable-sized legal action menus.

One rollout is collected with a frozen model, updated here, then cleared by
 the trainer. No MMD terms yet; the old distribution is retained for exact KL.
"""
from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn

from .buffer import RolloutBuffer, Transition


@dataclass(frozen=True)
class PPOConfig:
    learning_rate: float = 3e-4
    clip_range: float = 0.2
    value_coef: float = 0.5
    entropy_coef: float = 0.01
    epochs: int = 4
    minibatch_size: int = 64
    max_grad_norm: float = 0.5
    normalize_advantages: bool = True
    verify_rollout: bool = True

    def __post_init__(self):
        numbers = (self.learning_rate, self.clip_range, self.value_coef,
                   self.entropy_coef, self.max_grad_norm)
        if (not all(isfinite(x) for x in numbers)
                or self.learning_rate <= 0 or not 0 < self.clip_range < 1
                or min(self.value_coef, self.entropy_coef) < 0
                or self.max_grad_norm <= 0 or self.epochs < 1
                or self.minibatch_size < 1):
            raise ValueError('Invalid PPO configuration')


def policy_terms(logits: torch.Tensor, old_logits: torch.Tensor,
                 action: int, advantage: float, clip_range: float):
    """One decision: clipped policy loss, entropy, exact KL(new || old), clip flag."""
    logp = logits.log_softmax(dim=-1)
    old_logp = old_logits.detach().to(logits.device).log_softmax(dim=-1)
    log_ratio = logp[action] - old_logp[action]
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - clip_range, 1 + clip_range)
    policy_loss = -torch.minimum(ratio * advantage, clipped * advantage)
    probs = logp.exp()
    entropy = -(probs * logp).sum()
    kl = (probs * (logp - old_logp)).sum()
    clip_fraction = ((ratio - 1).abs() > clip_range).float()
    return policy_loss, entropy, kl, clip_fraction


def normalized_advantages(rows: list[Transition], enabled: bool = True):
    """Normalize once over the rollout's genuine policy decisions only."""
    advantages = torch.tensor([r.advantage for r in rows], dtype=torch.float32)
    mask = torch.tensor([r.has_choice for r in rows], dtype=torch.bool)
    if not torch.isfinite(advantages).all():
        raise ValueError('Non-finite advantages')
    if enabled and mask.sum() > 1:
        selected = advantages[mask]
        std = selected.std(unbiased=False)
        if std > 1e-8:
            advantages[mask] = (selected - selected.mean()) / std
    advantages[~mask] = 0.0
    return advantages.tolist()


class PPOTrainer:
    """Owns the optimizer; reuse this instance across rollout updates."""
    def __init__(self, model: nn.Module, config: PPOConfig | None = None,
                 *, seed: int = 42):
        self.model = model
        self.config = config or PPOConfig()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate,
                                          eps=1e-5)
        self.generator = torch.Generator(device='cpu').manual_seed(seed)

    def _forward(self, row: Transition):
        device = next(self.model.parameters()).device
        logits, value = self.model({k: v.to(device) for k, v in row.encoded.items()})
        if logits.shape != row.old_logits.shape or value.ndim != 0:
            raise ValueError('Model output does not match rollout')
        if not torch.isfinite(logits).all() or not torch.isfinite(value):
            raise FloatingPointError('Non-finite model output')
        return logits, value

    @torch.no_grad()
    def _check_behavior(self, rows):
        # Catch stale/mixed-policy rollouts before changing any parameters.
        for row in rows:
            logits, value = self._forward(row)
            old = row.old_logits.to(logits.device).log_softmax(-1)
            if (not torch.allclose(logits.log_softmax(-1), old, atol=1e-5, rtol=1e-5)
                    or abs(value.item() - row.value) > 1e-5):
                raise ValueError('Rollout does not match the current behavior model')

    @torch.no_grad()
    def _final_kl(self, rows):
        total = count = 0
        for row in rows:
            if row.has_choice:
                logits, _ = self._forward(row)
                lp = logits.log_softmax(-1)
                old = row.old_logits.to(logits.device).log_softmax(-1)
                total += (lp.exp() * (lp - old)).sum().item()
                count += 1
        return total / max(count, 1)

    def update(self, buffer: RolloutBuffer) -> dict:
        """Optimize one fresh rollout. Caller must clear it after success.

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
                    grad_norm=0., loss=0.)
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
                        policy, entropy, _, clipped = policy_terms(
                            logits, row.old_logits, row.action_index,
                            advantages[i], cfg.clip_range)
                        loss = loss + (policy - cfg.entropy_coef * entropy) / choices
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
        }
