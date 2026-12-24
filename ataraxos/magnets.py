from copy import deepcopy
from math import log

import torch


class Magnet:
    def __init__(self, model, name, decay=0.99, interval=20):
        if name not in {"uniform", "initial", "ema", "lagged"}:
            raise ValueError(f"Unknown magnet: {name}")

        self.name = name
        self.decay = decay
        self.interval = interval
        self.steps = 0
        self.reference = None

        if name != "uniform":
            self.reference = deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def log_probs(self, encoded):
        device = next(self.reference.parameters()).device
        inputs = {k: v.to(device) for k, v in encoded.items()}
        logits, _ = self.reference(inputs)
        return logits.log_softmax(dim=-1)

    def kl(self, logits, entropy, encoded):
        if self.name == "uniform":
            return log(logits.numel()) - entropy

        log_pi = logits.log_softmax(dim=-1)
        log_rho = self.log_probs(encoded)

        return (log_pi.exp() * (log_pi - log_rho)).sum()

    @torch.no_grad()
    def update(self, model):
        self.steps += 1

        if self.name == "ema":
            for ref, current in zip(
                self.reference.parameters(), model.parameters(), strict=True
            ):
                ref.lerp_(current, 1 - self.decay)

        elif self.name == "lagged" and self.steps % self.interval == 0:
            self.reference.load_state_dict(model.state_dict())