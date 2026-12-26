from dataclasses import dataclass
from math import isfinite

import torch
from torch import nn

from .buffer import RolloutBuffer, Transition
from .environment import game_table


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


def normalized_advantages(rows: list[Transition], enabled: bool = True):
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
    return advantages


class PPOTrainer:
    def __init__(self, model: nn.Module, config: PPOConfig | None = None,
                 *, seed: int = 42):
        self.model = model
        self.config = config or PPOConfig()
        self.optimizer = torch.optim.Adam(model.parameters(), lr=self.config.learning_rate,
                                          eps=1e-5)
        self.generator = torch.Generator(device='cpu').manual_seed(seed)

    magnet = None

    def reference_policy(self, indices, info, legal):
        return None

    def update(self, buffer: RolloutBuffer) -> dict:
        rows = buffer.transitions
        if not rows:
            raise ValueError("Empty rollout")
        cfg = self.config
        self.model.eval()
        _, states, menus = game_table()
        indices = torch.tensor([r.info_index for r in rows])
        info, legal = states[indices], menus[indices]
        choices = (legal >= 0).sum(1) > 1
        actions = torch.tensor([r.action_index for r in rows])
        targets = torch.tensor([r.return_ for r in rows])
        advantages = normalized_advantages(rows, cfg.normalize_advantages)
        with torch.no_grad():
            old = info.new_full(legal.shape, torch.finfo(info.dtype).min)
            old[legal >= 0] = torch.cat([r.old_logits for r in rows])
            old = old.log_softmax(-1)
            if cfg.verify_rollout:
                logits, values = self.model.batch(info, legal)
                if (not torch.allclose(logits.log_softmax(-1), old, atol=1e-5)
                        or not torch.allclose(values, torch.tensor([r.value for r in rows]), atol=1e-5)):
                    raise ValueError("Rollout does not match the current policy")
            rho = self.reference_policy(indices, info, legal)

        beta = getattr(cfg, "behavior_kl_coef", None)
        totals = dict(policy_loss=0., entropy=0., clip_fraction=0.)
        if beta is not None:
            totals.update(behavior_kl_during_update=0., magnet_kl=0.)
        value_sum = loss_sum = norm_sum = 0.
        steps = 0
        for _ in range(cfg.epochs):
            for ix in torch.randperm(len(rows), generator=self.generator).split(cfg.minibatch_size):
                logits, values = self.model.batch(info[ix], legal[ix])
                errors = (values - targets[ix]).square()
                loss = cfg.value_coef * errors.mean()
                value_sum += errors.detach().sum().item()
                mask = choices[ix]
                if mask.any():
                    j = ix[mask]
                    lp = logits[mask].log_softmax(-1)
                    probs = lp.exp()
                    change = lp - old[j]
                    ratio = change.gather(1, actions[j, None]).squeeze(1).exp()
                    clipped = ratio.clamp(1 - cfg.clip_range, 1 + cfg.clip_range)
                    adv = advantages[j]
                    policy = -torch.minimum(ratio * adv, clipped * adv)
                    entropy = -(probs * lp).sum(1)
                    objective = policy - cfg.entropy_coef * entropy
                    if beta is not None:
                        behavior = (probs * change).sum(1)
                        objective = objective + beta * behavior
                        totals["behavior_kl_during_update"] += behavior.detach().sum().item()
                        if rho is not None:
                            magnetic = (probs * (lp - rho[j])).sum(1)
                            objective = objective + cfg.magnet_coef * magnetic
                            totals["magnet_kl"] += magnetic.detach().sum().item()
                    loss = loss + objective.mean()
                    totals["policy_loss"] += policy.detach().sum().item()
                    totals["entropy"] += entropy.detach().sum().item()
                    totals["clip_fraction"] += ((ratio - 1).abs() > cfg.clip_range).sum().item()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite loss")
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                norm = nn.utils.clip_grad_norm_(self.model.parameters(), cfg.max_grad_norm,
                                               error_if_nonfinite=True)
                self.optimizer.step()
                norm_sum += norm.item()
                loss_sum += loss.item()
                steps += 1

        if self.magnet is not None:
            self.magnet.update(self.model)
        count = buffer.policy_count
        with torch.no_grad():
            final = self.model.batch(info, legal)[0].log_softmax(-1)
            kl = (final.exp() * (final - old)).sum().item() / max(count, 1)
        metrics = {k: v / max(count * cfg.epochs, 1) for k, v in totals.items()}
        metrics.update(transitions=len(rows), policy_decisions=count, optimizer_steps=steps,
                       value_loss=value_sum / (len(rows) * cfg.epochs), grad_norm=norm_sum / steps,
                       loss=loss_sum / steps, kl_new_old=kl)
        if beta is not None:
            metrics.update(magnet_coef=cfg.magnet_coef, behavior_kl_coef=beta)
        return metrics
