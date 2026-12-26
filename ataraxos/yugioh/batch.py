import torch
from torch.nn.functional import pad
from torch.nn.utils.rnn import pad_sequence


def pack(rows, device):
    inputs = [row.encoded for row in rows]
    counts = torch.tensor([len(x['action_features']) for x in inputs])
    if counts.tolist() != [r.old_logits.numel() for r in rows]:
        raise ValueError('Model output does not match rollout')
    owner = torch.arange(len(rows)).repeat_interleave(counts)
    batch = dict(counts=counts, owner=owner,
                 global_features=torch.stack([x['global_features'] for x in inputs]),
                 action_features=torch.cat([x['action_features'] for x in inputs]))
    for key in ('card_ids', 'card_features'):
        batch[key] = pad_sequence([x[key] for x in inputs], batch_first=True)
    width = max(x['action_card_refs'].size(1) for x in inputs)
    for key in inputs[0]:
        if key.startswith('action_card_'):
            parts = []
            for x in inputs:
                part = x[key]
                missing = width - part.size(1)
                if missing:
                    part = pad(part, (0, 0) * (part.ndim - 2) + (0, missing))
                parts.append(part)
            batch[key] = torch.cat(parts)
    refs = batch['action_card_refs']
    offsets = owner[:, None] * batch['card_ids'].size(1)
    batch['action_card_refs'] = torch.where(batch['action_card_mask'] & (refs >= 0),
                                            refs + offsets, -1)
    return {k: v.to(device) for k, v in batch.items()}


def log_policy(logits, sizes):
    padded = pad_sequence(logits.split(sizes), batch_first=True,
                          padding_value=torch.finfo(logits.dtype).min)
    return padded.log_softmax(-1)


def terms(logp, old, actions, advantages, clip_range):
    ratio = (logp - old).gather(1, actions[:, None]).squeeze(1).exp()
    clipped = ratio.clamp(1 - clip_range, 1 + clip_range)
    policy = -torch.minimum(ratio * advantages, clipped * advantages)
    probs = logp.exp()
    entropy = -(probs * logp).sum(-1)
    kl = (probs * (logp - old)).sum(-1)
    return policy, entropy, kl, ((ratio - 1).abs() > clip_range).float()
