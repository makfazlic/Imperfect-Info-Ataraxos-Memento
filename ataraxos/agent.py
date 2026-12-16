import random
from copy import deepcopy

import torch
from ygobench.agents.base import BaseAgent
from ygobench.engine.protocol import DecisionRequest, ActionChoice

from .encoder import encode_decision
from .model import ActorCritic


class AtaraxosAgent(BaseAgent):
    name = "ataraxos"

    def __init__(self, seed: int = 42, *, model: ActorCritic | None = None,
                 vocab: dict | None = None, record_raw: bool = True):
        if (model is None) != (vocab is None):
            raise ValueError("Provide both model and vocab, or neither for random play")
        self.model = model
        self.vocab = dict(vocab) if vocab is not None else None
        self.record_raw = record_raw
        self.rng = random.Random(seed)
        self.generator = torch.Generator(device="cpu").manual_seed(seed)
        self.trajectory = []

    def reset(self) -> None:
        self.trajectory.clear()
        # Keep independent RNG streams across duels.
        if self.model is not None:
            self.model.eval()

    @torch.no_grad()
    def _neural_step(self, decision):
        encoded = encode_decision(decision, self.vocab)
        device = next(self.model.parameters()).device
        logits, value = self.model({k: v.to(device) for k, v in encoded.items()})
        logits = logits.detach().cpu().clone()
        if logits.shape != (len(decision.legal_actions),) or value.ndim != 0:
            raise ValueError("Invalid actor-critic output shape")
        if not torch.isfinite(logits).all() or not torch.isfinite(value):
            raise ValueError("Non-finite actor-critic output")

        log_probs = logits.log_softmax(dim=-1)
        index = torch.multinomial(log_probs.exp(), 1, generator=self.generator).item()
        return index, {
            "encoded": encoded,
            "old_logits": logits,
            "old_log_prob": log_probs[index].item(),
            "value": value.item(),
        }

    def predict(self, decision: DecisionRequest) -> ActionChoice:
        actions = decision.legal_actions
        if not actions:
            raise ValueError("No legal actions available")

        if self.model is None:
            index = self.rng.randrange(len(actions))
            record = {}
        else:
            index, record = self._neural_step(decision)

        record.update(player=decision.player, decision_type=decision.decision_type,
                      action_index=index)
        if self.record_raw:
            record.update(observation=deepcopy(decision.observation),
                          legal_actions=deepcopy(actions))
        self.trajectory.append(record)
        return actions[index]