import json
from pathlib import Path
from collections import Counter
from dataclasses import asdict

import torch

from ataraxos.yugioh.agent import AtaraxosAgent
from ataraxos.yugioh.encoder import (
    build_card_vocab,
    encode_state,
    encode_actions,
    ACTION_DIM,
)
from ygobench.engine.full_duel import run_duel


deck = Path("resources/decks/YK_VB.ydk")
vocab = build_card_vocab()

counts = Counter()
terminations = Counter()
samples = {}
total = 0
illegal_actions = 0

NUM_DUELS = 10

for seed in range(NUM_DUELS):

    agent1 = AtaraxosAgent(seed=2 * seed)
    agent2 = AtaraxosAgent(seed=2 * seed + 1)

    result = run_duel(
        deck,
        deck,
        agent1=agent1,
        agent2=agent2,
        seed=seed,
        max_decisions=2000,
    )

    experiences = agent1.trajectory + agent2.trajectory

    for e in experiences:

        state = encode_state(e["observation"], vocab)

        actions = encode_actions(
            e["observation"],
            e["legal_actions"],
            vocab,
        )

        assert state["global_features"].shape == (25,)
        assert state["card_features"].shape == (
            len(state["card_ids"]), 30
        )

        assert actions["action_features"].shape == (
            len(e["legal_actions"]), ACTION_DIM
        )

        for tensor in {**state, **actions}.values():
            assert torch.isfinite(tensor).all()

        counts[e["decision_type"]] += 1
        total += 1

        key = (e["decision_type"], e["player"])

        if key not in samples or len(e["legal_actions"]) > len(
            samples[key]["legal_actions"]
        ):
            samples[key] = e

    terminations[result.termination] += 1
    illegal_actions += sum(result.illegal_actions)

    print(
        f"Duel {seed + 1}/{NUM_DUELS}: "
        f"{len(experiences)} decisions, "
        f"{result.termination}, "
        f"illegal: {result.illegal_actions}"
    )


print("\nVocabulary size:", len(vocab))
print("Total observations:", total)
print("Total illegal actions:", illegal_actions)
print("Terminations:", dict(terminations))

print("\nDecision types:")
for decision_type, count in counts.most_common():
    print(f"{decision_type}: {count}")


data = [
    {
        "player": e["player"],
        "decision_type": e["decision_type"],
        "observation": e["observation"],
        "legal_actions": [asdict(a) for a in e["legal_actions"]],
    }
    for e in samples.values()
]

with open("encoder_inspection.json", "w") as f:
    json.dump(data, f, indent=2)

print("\nInspection samples:", len(data))
print("All encoder integration checks passed.")