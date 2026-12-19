


    
  
"""Live neural-policy integration test. Run from the YGO-Bench root."""
from pathlib import Path

import torch

from ataraxos.yugioh.agent import AtaraxosAgent
from ataraxos.yugioh.encoder import build_card_vocab
from ataraxos.yugioh.model import ActorCritic
from ygobench.engine.full_duel import run_duel


def main():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    vocab = build_card_vocab()
    model = ActorCritic(len(vocab) + 3)
    agents = [AtaraxosAgent(seed=s, model=model, vocab=vocab, record_raw=False)
              for s in (42, 43)]
    deck = Path("resources/decks/YK_VB.ydk")
    result = run_duel(deck, deck, agent1=agents[0], agent2=agents[1], seed=42,
                      max_decisions=2000)
    print("Termination:", result.termination)
    print("Illegal actions:", result.illegal_actions)
    print("Recorded decisions:", [len(a.trajectory) for a in agents])
    assert sum(result.illegal_actions) == 0, "Engine rejected an action or agent failed"
    assert all(a.trajectory for a in agents)

    total = meaningful = 0
    for player, agent in enumerate(agents):
        for e in agent.trajectory:
            logits = e["old_logits"]
            i = e["action_index"]
            assert e["player"] == player
            assert logits.ndim == 1 and 0 <= i < len(logits)
            assert len(logits) == len(e["encoded"]["action_features"])
            assert not logits.requires_grad
            assert torch.isfinite(logits).all()
            assert -1 <= e["value"] <= 1
            torch.testing.assert_close(logits.log_softmax(-1)[i],
                                       torch.tensor(e["old_log_prob"]))
            total += 1
            meaningful += int(len(logits) > 1)
        # Recompute a sample under the unchanged behavior model.
        with torch.no_grad():
            for e in agent.trajectory[:5]:
                logits, value = model(e["encoded"])
                torch.testing.assert_close(logits, e["old_logits"])
                torch.testing.assert_close(value, torch.tensor(e["value"]))
    print(f"Decisions with a choice: {meaningful}/{total}")
    print("Neural agent integration checks passed.")


if __name__ == "__main__":
    main()