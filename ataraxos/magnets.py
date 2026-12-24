from copy import deepcopy
from math import log

import torch


NAMES = ("uniform", "initial", "ema", "lagged")


def add_magnet_arguments(parser):
    parser.add_argument("--magnet", choices=NAMES)
    parser.add_argument("--magnet-decay", type=float)
    parser.add_argument("--magnet-interval", type=int)


def magnet_options(args):
    return {k: v for k, v in vars(args).items()
            if k in ("magnet", "magnet_decay", "magnet_interval") and v is not None}


class Magnet:
    def __init__(self, model, name, decay=0.99, interval=20):
        if name not in NAMES:
            raise ValueError(f"Unknown magnet: {name}")

        if not 0 <= decay < 1 or type(interval) is not int or interval < 1:
            raise ValueError("Require 0 <= magnet decay < 1 and a positive integer interval")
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

    def state_dict(self):
        return dict(name=self.name, steps=self.steps,
                    reference=None if self.reference is None else self.reference.state_dict())

    def kl(self, logits, entropy, encoded, cache=None, index=None):
        if self.name == "uniform":
            return log(logits.numel()) - entropy

        log_pi = logits.log_softmax(dim=-1)
        if cache is None:
            cache = {}
        if index not in cache:
            cache[index] = self.log_probs(encoded)
        log_rho = cache[index]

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
