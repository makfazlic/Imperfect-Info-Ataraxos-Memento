"""Schema-based tests; run with uv run python -m ataraxos.test_action_encoder."""
import unittest
from types import SimpleNamespace

import torch

from . import encoder as enc

VOCAB = {101: 3, 102: 4, 103: 5}


def observation(player):
    def side():
        return {**{z: [] for z in enc.ZONES}, "field_zone": None,
                "lp": 8000, "hand_count": 0, "deck_count": 40,
                "grave_count": 0, "banished_count": 0, "extra_deck_count": 0}
    obs = {"you": side(), "opponent": side(), "perspective_player": player,
           "phase": "main1", "turn": 1, "turn_player": "you", "chain": []}
    obs["you"]["hand"] = [{"code": 101}, {"code": 101}]
    obs["you"]["hand_count"] = 2
    obs["you"]["monster_zone"] = [{"empty": True, "zone_index": 0},
                                   {"code": 102, "zone_index": 1, "attack": 1500}]
    obs["opponent"]["monster_zone"] = [{"face_down": True, "zone_index": 0}]
    return obs


def ref(player, code=101, seq=0, zone="hand", opponent=False):
    return {"controller": enc.SIDES[1-player if opponent else player],
            "code": code, "location": zone, "sequence": seq}


def encode(player, tool, prompt, *arguments):
    obs = observation(player)
    obs["decision"] = {"player": player, "responder": tool, **prompt}
    actions = tuple(SimpleNamespace(tool=tool, arguments=a) for a in arguments)
    decision = SimpleNamespace(observation=obs, player=player, legal_actions=actions)
    return enc.encode_decision(decision, VOCAB)


class TestActionEncoder(unittest.TestCase):
    def test_all_responders_both_seats(self):
        for p in (0, 1):
            c, d = ref(p), ref(p, seq=1)
            desc = {"strcode": 1617, "code": 101, "stringid": 1}
            cases = {
                "select_idlecmd": ({"choices": [{"command": "summon", "index": 0, "card": c},
                                                  {"command": "set_monster", "index": 0, "card": d},
                                                  {"command": "to_end_phase"}]},
                                   [{"command": "summon", "index": 0}, {"command": "set_monster", "index": 0}, {"command": "to_end_phase"}]),
                "select_battlecmd": ({"choices": [{"command": "attack", "index": 0, "card": ref(p, 102, 1, "monster_zone"), "direct_attackable": True}]}, [{"command": "attack", "index": 0}]),
                "select_effectyn": ({"about": c, "description": desc}, [{"accept": True}, {"accept": False}]),
                "select_yesno": ({"description": desc}, [{"accept": True}, {"accept": False}]),
                "select_option": ({"options": [desc, {"strcode": 1618}]}, [{"index": 0}, {"index": 1}]),
                "select_card": ({"cards": [c, d], "min": 0, "max": 2, "cancelable": True}, [{"indices": [0, 1], "cancel": False}, {"indices": [], "cancel": True}]),
                "select_tribute": ({"cards": [c, d]}, [{"indices": [1], "cancel": False}]),
                "select_chain": ({"cards": [{**c, "description": desc}]}, [{"index": None}, {"index": 0}]),
                "select_position": ({"about_code": 101}, [{"position": 1}, {"position": 4}]),
                "select_place": ({"count": 1}, [{"places": [{"player": p, "location": "spell_zone", "sequence": 0}]}, {"places": [{"player": 1-p, "location": "monster_zone", "sequence": 0}]}]),
                "select_sum": ({"mandatory_cards": [c], "optional_cards": [d], "acc": 4, "mode": "exact"}, [{"indices": [0]}]),
                "select_unselect_card": ({"selectable_cards": [c], "selected_cards": [d], "finishable": True}, [{"index": 0}, {"index": 1}, {"index": None}]),
                "announce_number": ({"numbers": [2, 5]}, [{"index": 0}, {"index": 1}]),
                "announce_card": ({}, [{"card_code": 101}, {"card_code": 102}]),
                "rock_paper_scissors": ({}, [{"hand": 1}, {"hand": 2}, {"hand": 3}]),
                "select_counter": ({"cards": [c, d], "total_needed": 2}, [{"counts": [2, 0]}, {"counts": [0, 2]}]),
                "sort_card": ({"cards": [c, d]}, [{"ordering": [1, 0]}, {"ordering": [0, 1]}]),
                "announce_race": ({}, [{"races_mask": 1 << 40}, {"races_mask": 1}]),
                "announce_attribute": ({}, [{"attribs_mask": 1}, {"attribs_mask": 2}]),
            }
            self.assertEqual(set(cases), set(enc.TOOLS))
            for tool, (prompt, actions) in cases.items():
                with self.subTest(player=p, tool=tool):
                    q = encode(p, tool, prompt, *actions)
                    self.assertEqual(q["action_features"].shape, (len(actions), enc.ACTION_DIM))
                    self.assertTrue(torch.isfinite(q["action_features"]).all())
                    r = q["action_card_refs"]
                    mask = r >= 0
                    self.assertTrue(torch.equal(q["action_card_ids"][mask], q["card_ids"][r[mask]]))
                    self.assertTrue(torch.equal(q["action_card_features"][mask], q["card_features"][r[mask]]))
                    self.assertTrue(torch.equal(q["action_card_mask"], q["action_card_roles"] != 0))
                    # Every synthetic alternative must differ in at least one encoded tensor.
                    for i in range(len(actions)):
                        for j in range(i):
                            self.assertTrue(any(not torch.equal(v[i], v[j]) for k, v in q.items() if k.startswith("action_")))

    def test_card_instance_and_hidden_identity(self):
        for p in (0, 1):
            cards = [ref(p), ref(p, seq=1), ref(p, 103, 0, "monster_zone", opponent=True)]
            q = encode(p, "select_card", {"cards": cards}, *[{"indices": [i]} for i in range(3)])
            self.assertEqual(q["action_card_refs"][:, 0].tolist(), [0, 1, 3])
            self.assertEqual(q["action_card_ids"][:, 0].tolist(), [3, 3, enc.HIDDEN_CARD])
            # Unmatched opponent deck references must not reveal an identity.
            q = encode(p, "select_card", {"cards": [ref(p, 103, 0, "deck", opponent=True)]}, {"indices": [0]})
            self.assertEqual(q["action_card_refs"].item(), -1)
            self.assertEqual(q["action_card_ids"].item(), enc.HIDDEN_CARD)

    def test_malformed_index_fails(self):
        with self.assertRaises(ValueError):
            encode(0, "select_card", {"cards": [ref(0)]}, {"indices": [5]})


if __name__ == "__main__":
    unittest.main()
