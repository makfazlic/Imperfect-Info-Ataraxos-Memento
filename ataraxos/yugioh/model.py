"""Small, variable-action actor-critic for the Ataraxos proof of concept."""
import torch
from torch import nn

from .encoder import ACTION_DIM, CARD_DIM, GLOBAL_DIM, PAD_CARD, SIDES, ZONES


class ActorCritic(nn.Module):
    def __init__(self, num_cards: int):
        super().__init__()
        self.card_embedding = nn.Embedding(num_cards, 32, padding_idx=PAD_CARD)
        self.card_encoder = nn.Sequential(nn.Linear(32 + CARD_DIM, 64), nn.GELU())

        # Compress before pooling to keep the state MLP small.
        self.zone_projection = nn.Linear(64, 32)
        self.state_encoder = nn.Sequential(
            nn.Linear(len(SIDES) * len(ZONES) * 32 + GLOBAL_DIM, 128),
            nn.LayerNorm(128), nn.GELU(),
        )
        # Encoder roles: 0 = padding; 1..5 = actual reference roles.
        self.role_embedding = nn.Embedding(6, 8, padding_idx=0)
        self.reference_encoder = nn.Sequential(nn.Linear(64 + 8 + 1, 64), nn.GELU())
        self.action_encoder = nn.Sequential(nn.Linear(ACTION_DIM + 64, 64), nn.GELU())
        self.actor = nn.Sequential(nn.Linear(128 + 64, 64), nn.GELU(), nn.Linear(64, 1))
        self.critic = nn.Sequential(nn.Linear(128 + 64, 64), nn.GELU(), nn.Linear(64, 1), nn.Tanh())

        # Start near uniform, but do not block gradients to earlier layers.
        nn.init.orthogonal_(self.actor[-1].weight, gain=0.01)
        nn.init.zeros_(self.actor[-1].bias)

    def _card_tokens(self, ids, features):
        tokens = self.card_encoder(torch.cat((self.card_embedding(ids), features), dim=-1))
        return tokens * (ids != PAD_CARD).unsqueeze(-1)

    def forward(self, encoded: dict):
        """One decision in, (logits [A], scalar value) out. No action padding."""
        ids, features = encoded['card_ids'], encoded['card_features']
        cards = self._card_tokens(ids, features)  # [N, 64]

        # The encoder begins each card row with side and zone one-hots.
        sides = features[:, :len(SIDES)]
        zones = features[:, len(SIDES):len(SIDES) + len(ZONES)]
        membership = (sides.unsqueeze(2) * zones.unsqueeze(1)).flatten(1)
        membership = membership * (ids != PAD_CARD).unsqueeze(-1)
        pooled = membership.T @ self.zone_projection(cards)  # [16, 32]
        state = self.state_encoder(torch.cat((pooled.flatten() / 10, encoded['global_features'])))

        actions = self._actions(encoded, cards)
        logits = self.actor(torch.cat((state.expand(actions.shape[0], -1), actions), dim=-1)).squeeze(-1)
        value = self.critic(torch.cat((state, actions.mean(dim=0)))).squeeze(-1)
        return logits, value

    def _actions(self, encoded, cards):
        # Resolve board references; use standalone features for off-board cards.
        refs = encoded['action_card_refs']
        mask = encoded['action_card_mask']
        # Row zero is a dummy, so -1 references work even on an empty board.
        table = torch.cat((cards.new_zeros(1, 64), cards), dim=0)
        board_tokens = table[refs + 1]
        fallback = self._card_tokens(encoded['action_card_ids'], encoded['action_card_features'])
        referenced = torch.where((refs >= 0).unsqueeze(-1), board_tokens, fallback)
        roles = self.role_embedding(encoded['action_card_roles'])
        amounts = encoded['action_card_amounts'].unsqueeze(-1)
        reference_tokens = self.reference_encoder(torch.cat((referenced, roles, amounts), dim=-1))
        reference_summary = (reference_tokens * mask.unsqueeze(-1)).sum(dim=1)

        return self.action_encoder(torch.cat((encoded['action_features'], reference_summary), dim=-1))

    def forward_batch(self, batch):
        ids = batch['card_ids']
        features = batch['card_features']
        cards = self._card_tokens(ids, features)
        sides = features[..., :len(SIDES)]
        zones = features[..., len(SIDES):len(SIDES) + len(ZONES)]
        membership = (sides.unsqueeze(-1) * zones.unsqueeze(-2)).flatten(2)
        membership = membership * (ids != PAD_CARD).unsqueeze(-1)
        pooled = membership.transpose(1, 2) @ self.zone_projection(cards)
        state = self.state_encoder(torch.cat((pooled.flatten(1) / 10, batch['global_features']), -1))
        actions = self._actions(batch, cards.flatten(0, 1))
        owner = batch['owner']
        logits = self.actor(torch.cat((state[owner], actions), -1)).squeeze(-1)
        means = actions.new_zeros(len(state), actions.size(1)).index_add_(0, owner, actions)
        means = means / batch['counts'][:, None]
        values = self.critic(torch.cat((state, means), -1)).squeeze(-1)
        return logits, values
