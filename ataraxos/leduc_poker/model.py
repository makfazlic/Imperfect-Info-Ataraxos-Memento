import pyspiel
import torch
from torch import nn


class ActorCritic(nn.Module):
    def __init__(self, game: pyspiel.Game):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(game.information_state_tensor_size(), 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.actor = nn.Linear(128, game.num_distinct_actions())
        self.critic = nn.Linear(128, 1)

    def forward(self, encoded):
        hidden = self.body(encoded["info"])
        logits = self.actor(hidden)[encoded["legal"]]
        return logits, self.critic(hidden).squeeze(-1)

    def batch(self, info, legal):
        hidden = self.body(info)
        logits = self.actor(hidden).gather(1, legal.clamp_min(0))
        return logits.masked_fill(legal < 0, torch.finfo(logits.dtype).min), self.critic(hidden).squeeze(-1)
