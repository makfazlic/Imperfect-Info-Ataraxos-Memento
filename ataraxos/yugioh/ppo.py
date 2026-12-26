"""Batched PPO and magnetic PPO for variable-sized legal action menus."""
from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn

from .batch import log_policy, pack, terms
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

    magnet = None

    def update(self, buffer: RolloutBuffer) -> dict:
        rows = buffer.transitions
        if not rows:
            raise ValueError('Cannot update PPO with an empty rollout')
        cfg = self.config
        device = next(self.model.parameters()).device
        advantages = normalized_advantages(rows, cfg.normalize_advantages)
        if not all(isfinite(r.return_) for r in rows):
            raise ValueError('Non-finite value targets')
        self.model.eval()
        n = len(rows)
        reference = self.magnet.reference if self.magnet else None
        refs = []
        size = cfg.minibatch_size
        if cfg.verify_rollout or reference is not None:
            with torch.no_grad():
                for start in range(0, n, size):
                    group = rows[start:start + size]
                    batch = pack(group, device)
                    sizes = [r.old_logits.numel() for r in group]
                    if cfg.verify_rollout:
                        logits, values = self.model.forward_batch(batch)
                        old = torch.cat([r.old_logits for r in group]).to(device)
                        expected = values.new_tensor([r.value for r in group])
                        if (not torch.allclose(log_policy(logits, sizes), log_policy(old, sizes),
                                               atol=1e-5, rtol=1e-5)
                                or not torch.allclose(values, expected, atol=1e-5, rtol=0)):
                            raise ValueError('Rollout does not match the current behavior model')
                    if reference is not None:
                        logits, _ = reference.forward_batch(batch)
                        refs.extend(logits.split(sizes))

        sums = dict(policy_loss=0., value_loss=0., entropy=0., clip_fraction=0.,
                    grad_norm=0., loss=0., magnet_kl=0., behavior_kl=0.)
        steps = 0
        for _ in range(cfg.epochs):
            order = torch.randperm(n, generator=self.generator).tolist()
            for start in range(0, n, size):
                indices = order[start:start + size]
                group = [rows[i] for i in indices]
                batch = pack(group, device)
                sizes = [r.old_logits.numel() for r in group]
                self.optimizer.zero_grad(set_to_none=True)
                logits, values = self.model.forward_batch(batch)
                value_loss = (values - values.new_tensor([r.return_ for r in group])).square()
                loss = cfg.value_coef * value_loss.mean()
                sums['value_loss'] += value_loss.detach().sum().item()
                if max(sizes) > 1:
                    choices = batch['counts'] > 1
                    logp = log_policy(logits, sizes)
                    old = log_policy(torch.cat([r.old_logits for r in group]).to(device), sizes)
                    actions = torch.tensor([r.action_index for r in group], device=device)
                    adv = values.new_tensor([advantages[i] for i in indices])
                    policy, entropy, kl, clipped = terms(logp, old, actions, adv, cfg.clip_range)
                    objective = policy - cfg.entropy_coef * entropy
                    if self.magnet:
                        if reference is None:
                            magnetic = batch['counts'].float().log() - entropy
                        else:
                            rho = log_policy(torch.cat([refs[i] for i in indices]), sizes)
                            magnetic = (logp.exp() * (logp - rho)).sum(-1)
                        objective = objective + cfg.magnet_coef * magnetic + cfg.behavior_kl_coef * kl
                        sums['magnet_kl'] += magnetic[choices].detach().sum().item()
                        sums['behavior_kl'] += kl[choices].detach().sum().item()
                    loss = loss + objective[choices].mean()
                    sums['policy_loss'] += policy[choices].detach().sum().item()
                    sums['entropy'] += entropy[choices].detach().sum().item()
                    sums['clip_fraction'] += clipped[choices].sum().item()
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite PPO loss')
                loss.backward()
                norm = nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm,
                                                error_if_nonfinite=True)
                self.optimizer.step()
                sums['grad_norm'] += norm.item()
                sums['loss'] += loss.item()
                steps += 1

        decisions = [r for r in rows if r.has_choice]
        total = 0.
        with torch.no_grad():
            for start in range(0, len(decisions), size):
                group = decisions[start:start + size]
                sizes = [r.old_logits.numel() for r in group]
                logits, _ = self.model.forward_batch(pack(group, device))
                lp = log_policy(logits, sizes)
                old = log_policy(torch.cat([r.old_logits for r in group]).to(device), sizes)
                total += (lp.exp() * (lp - old)).sum().item()
        count = max(1, len(decisions) * cfg.epochs)
        metrics = dict(transitions=n, policy_decisions=len(decisions), optimizer_steps=steps,
                       policy_loss=sums['policy_loss'] / count, value_loss=sums['value_loss'] / (n * cfg.epochs),
                       entropy=sums['entropy'] / count, clip_fraction=sums['clip_fraction'] / count,
                       grad_norm=sums['grad_norm'] / steps, loss=sums['loss'] / steps,
                       kl_new_old=total / max(1, len(decisions)))
        if self.magnet:
            self.magnet.update(self.model)
            metrics.update(magnet_kl=sums['magnet_kl'] / count,
                           behavior_kl_during_update=sums['behavior_kl'] / count,
                           magnet_coef=cfg.magnet_coef, behavior_kl_coef=cfg.behavior_kl_coef)
        return metrics
