import json
from pathlib import Path

from ygobench.agents.passive_agent import PassiveAgent
from ygobench.engine.full_duel import run_duel


def get_starting_hands(seed):
    deck = Path("resources/decks/YK_VB.ydk")

    result = run_duel(
        deck, deck,
        agent1=PassiveAgent(),
        agent2=PassiveAgent(),
        seed=seed,
        max_decisions=1,
    )

    with open(result.replay_path) as f:
        for line in f:
            row = json.loads(line)

            if row["type"] == "start":
                return {
                    e["player"]: [c["code"] for c in e["cards"]]
                    for e in row["events"]
                    if e["msg_name"] == "MSG_DRAW"
                }

    raise RuntimeError("Starting hands not found")


hands1 = get_starting_hands(42)
hands2 = get_starting_hands(42)
hands3 = get_starting_hands(43)

print("Seed 42:", hands1)
print("Seed 42 repeated:", hands2)
print("Seed 43:", hands3)

assert hands1 == hands2, "Reproducibility failed"
assert hands1 != hands3, "Seed variation failed"
assert hands1[0] != hands1[1], "Identical starting hands"

print("Shuffle checks passed.")