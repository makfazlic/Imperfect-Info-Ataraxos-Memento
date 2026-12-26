from copy import deepcopy
from math import log

import torch


NAMES = ("uniform", "initial", "ema", "lagged")
DISTRIBUTIONS = ("arithmetic", "geometric")


def add_magnet_arguments(parser, *, openspiel=False):
    names = NAMES + DISTRIBUTIONS + ("none",) if openspiel else NAMES
    parser.add_argument("--magnet", choices=names)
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

    def state_dict(self):
        return dict(name=self.name, steps=self.steps,
                    reference=None if self.reference is None else self.reference.state_dict())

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


class PolicyAverage:
    def __init__(self, model, name, decay, info, legal):
        if name not in DISTRIBUTIONS or not 0 <= decay < 1:
            raise ValueError("Invalid distribution magnet")
        self.name = name
        self.decay = decay
        self.info, self.legal = info, legal
        self.steps = 0
        with torch.no_grad():
            self.log_probs = model.batch(info, legal)[0].log_softmax(-1)

    @torch.no_grad()
    def update(self, model):
        current = model.batch(self.info, self.legal)[0].log_softmax(-1)
        if self.decay == 0:
            self.log_probs = current
        elif self.name == "arithmetic":
            self.log_probs = torch.logaddexp(self.log_probs + log(self.decay),
                                             current + log(1 - self.decay))
        else:
            self.log_probs.lerp_(current, 1 - self.decay)
        self.log_probs = self.log_probs.log_softmax(-1)
        self.steps += 1

    def state_dict(self):
        return dict(name=self.name, steps=self.steps, log_probs=self.log_probs)
