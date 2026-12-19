from pathlib import Path

import torch

PAD_CARD, HIDDEN_CARD, UNKNOWN_CARD = 0, 1, 2
SIDES = ("you", "opponent")
ZONES = ("hand", "monster_zone", "spell_trap_zone", "field_zone",
         "pendulum_zone", "graveyard", "banished", "extra_deck")
POSITIONS = ("face_up_attack", "face_down_attack",
             "face_up_defense", "face_down_defense")
PHASES = ("draw", "standby", "main1", "battle_start", "battle_step",
          "damage", "damage_calculation", "battle", "main2", "end")
CARD_DIM = 2 + len(ZONES) + len(POSITIONS) + 8 + 8
GLOBAL_DIM = 2 * 6 + len(PHASES) + 3


def build_card_vocab(deck_dir=None):
    if deck_dir is None:
        deck_dir = Path(__file__).resolve().parents[2] / "resources/decks"
    codes = {int(line.strip()) for path in Path(deck_dir).glob("*.ydk")
             for line in path.read_text().splitlines() if line.strip().isdigit()}
    codes.discard(0)
    if not codes:
        raise ValueError(f"No card IDs found in {deck_dir}")
    return {code: i for i, code in enumerate(sorted(codes), start=3)}


def one_hot(value, choices):
    return [float(value == choice) for choice in choices]


def encode_card(card, side, zone, vocab):
    code = card.get("code", 0) if not card.get("face_down") else 0
    card_id = vocab.get(code, UNKNOWN_CARD) if code else HIDDEN_CARD
    # No private statistics are used for a card with hidden identity.
    visible = card if code else {}
    features = (
        one_hot(side, SIDES) + one_hot(zone, ZONES)
        + one_hot(card.get("position"), POSITIONS)
        + one_hot(card.get("zone_index"), range(8))
        + [visible.get("attack", 0) / 4000, visible.get("defense", 0) / 4000,
           visible.get("level", 0) / 12, visible.get("rank", 0) / 12,
           visible.get("link", 0) / 8, float("attack" in visible),
           float("defense" in visible),
           float("disabled" in visible.get("status_flags", []))]
    )
    return card_id, features


def encode_state(obs, vocab):
    global_features, card_ids, card_features = [], [], []
    for side in SIDES:
        player = obs[side]
        global_features += [player["lp"] / 8000, player["hand_count"] / 10,
                            player["deck_count"] / 60, player["grave_count"] / 60,
                            player["banished_count"] / 60,
                            player["extra_deck_count"] / 15]
        for zone in ZONES:
            cards = player[zone]
            if zone == "field_zone":
                cards = [cards] if cards is not None else []
            for card in cards:
                if card.get("empty"):
                    continue
                card_id, features = encode_card(card, side, zone, vocab)
                card_ids.append(card_id)
                card_features.append(features)
    global_features += one_hot(obs.get("phase"), PHASES)
    global_features += [float(obs.get("turn_player") == "you"),
                        obs.get("turn", 0) / 30, len(obs["chain"]) / 8]
    return {
        "global_features": torch.tensor(global_features, dtype=torch.float32),
        "card_ids": torch.tensor(card_ids, dtype=torch.long),
        "card_features": torch.tensor(card_features, dtype=torch.float32).reshape(-1, CARD_DIM),
    }

# Action encoding: one row per ActionChoice, in the engine's original order.
TOOLS = ("select_idlecmd", "select_battlecmd", "select_effectyn", "select_yesno",
         "select_option", "select_card", "select_tribute", "select_chain",
         "select_position", "select_place", "select_sum", "select_unselect_card",
         "announce_number", "announce_card", "rock_paper_scissors",
         "select_counter", "sort_card", "announce_race", "announce_attribute")
COMMANDS = ("summon", "sp_summon", "repos", "set_monster", "set_spell",
            "activate", "attack", "to_battle_phase", "to_main_phase_2",
            "to_end_phase", "shuffle_hand")
# Distinguish selected targets, context, removed selections, ordering and counters.
SELECTED, CONTEXT, UNSELECTED, ORDERED, COUNTER = range(1, 6)
NO_BOARD_REF = -1
ACTION_DIM = len(TOOLS) + len(COMMANDS) + 4 + 3 + 16 + 32 + 64 + 32 + 64


def _bits(value, width):
    return [float(bool(int(value) & (1 << i))) for i in range(width)]


def _zone(location, sequence):
    if location == "spell_zone":
        return ("field_zone" if sequence == 5 else
                "pendulum_zone" if sequence in (6, 7) else "spell_trap_zone")
    return location


def _board_index(obs):
    """Same card ordering as encode_state; no empty slots in the index."""
    result = {}
    for side in SIDES:
        for zone in ZONES:
            cards = obs[side][zone]
            if zone == "field_zone":
                cards = [cards] if cards is not None else []
            for i, card in enumerate(cards):
                if card.get("empty"):
                    continue
                seq = card.get("zone_index", 5 if zone == "field_zone" else i)
                result[(side, zone, seq)] = (len(result), card)
    return result


def _resolve(card, player, board, vocab):
    """Prompt controller labels are absolute seats in the pinned dependency."""
    controller = card.get("controller")
    side = None
    if controller in SIDES:
        seat = SIDES.index(controller)
        side = "you" if seat == player else "opponent"
    seq = card.get("sequence")
    zone = _zone(card.get("location"), seq)
    found = board.get((side, zone, seq))
    if found is not None:
        row, observed = found
        # Use the perspective-filtered board, not the raw prompt identity.
        # A contradictory visible code is not a trustworthy reference.
        if (observed.get("code") and card.get("code") and
                observed["code"] != card["code"]):
            raise ValueError(f"Card reference disagrees with board: {side}, {zone}, {seq}")
        card_id, features = encode_card(observed, side, zone, vocab)
        return row, card_id, features
    # A candidate can refer to an unrepresented card (e.g. a deck search or
    # card declaration). Never import a private opponent identity from here.
    safe = dict(card) if side != "opponent" else {"position": card.get("position")}
    # Only explicitly named card declarations / effect contexts have no seat.
    if side is None and card.get("location"):
        safe.pop("code", None)
    if zone in ("monster_zone", "spell_trap_zone", "field_zone", "pendulum_zone"):
        safe["zone_index"] = seq
    card_id, features = encode_card(safe, side, zone, vocab)
    return NO_BOARD_REF, card_id, features


def _at(items, index):
    if not isinstance(index, int) or not 0 <= index < len(items):
        raise ValueError(f"Invalid prompt index {index} for {len(items)} options")
    return items[index]


def _decode(tool, args, prompt):
    """Resolve arguments against the current prompt, not the action label."""
    refs, desc, direct, number = [], {}, False, 0
    index = args.get("index")

    def add(card, role=SELECTED, amount=0):
        refs.append((card, role, amount))

    if tool in ("select_idlecmd", "select_battlecmd"):
        option = next((c for c in prompt["choices"]
                       if c["command"] == args["command"] and c.get("index") == index), None)
        if option is None:
            raise ValueError(f"Action is absent from prompt: {args}")
        if "card" in option:
            add(option["card"])
        desc, direct = option.get("description", {}), option.get("direct_attackable", False)
    elif tool in ("select_card", "select_tribute", "select_sum"):
        pool = prompt["optional_cards"] if tool == "select_sum" else prompt["cards"]
        if tool == "select_sum":
            for card in prompt["mandatory_cards"]:
                add(card, CONTEXT)
        for i in args["indices"]:
            add(_at(pool, i))
    elif tool == "select_chain":
        if index is not None:
            card = _at(prompt["cards"], index)
            add(card)
            desc = card.get("description", {})
    elif tool == "select_unselect_card":
        selectable, selected = prompt["selectable_cards"], prompt["selected_cards"]
        for i, card in enumerate(selected):
            if index != len(selectable) + i:
                add(card, CONTEXT)
        if index is not None:
            add(_at(selectable + selected, index),
                SELECTED if index < len(selectable) else UNSELECTED)
    elif tool in ("select_effectyn", "select_yesno"):
        if prompt.get("about"):
            add(prompt["about"], CONTEXT)
        desc = prompt.get("description", {})
    elif tool == "select_option":
        desc = _at(prompt["options"], index)
    elif tool == "select_position":
        if prompt.get("about_code"):
            add({"code": prompt["about_code"]}, CONTEXT)
    elif tool == "announce_card":
        add({"code": args["card_code"]})
    elif tool == "announce_number":
        number = _at(prompt["numbers"], index)
    elif tool == "select_counter":
        if len(args["counts"]) != len(prompt["cards"]):
            raise ValueError("Counter allocation length mismatch")
        for card, count in zip(prompt["cards"], args["counts"]):
            add(card, COUNTER, count)
    elif tool == "sort_card":
        ordering = args.get("ordering") or []
        if ordering and sorted(ordering) != list(range(len(prompt["cards"]))):
            raise ValueError("Invalid card ordering")
        for card, new_position in zip(prompt["cards"], ordering):
            add(card, ORDERED, new_position)
    elif tool not in ("select_place", "announce_race", "announce_attribute", "rock_paper_scissors"):
        raise NotImplementedError(tool)
    return refs, desc or {}, direct, number


def encode_actions(obs, legal_actions, vocab):
    """Encode the exact supplied menu. Does not generate or filter actions."""
    prompt, player = obs["decision"], obs["perspective_player"]
    if player != prompt["player"] or not legal_actions:
        raise ValueError("Invalid acting player or empty action menu")
    board = _board_index(obs)
    rows, reference_rows = [], []
    for action in legal_actions:
        tool, args = action.tool, action.arguments
        if tool not in TOOLS or tool != prompt["responder"]:
            raise NotImplementedError(f"Unexpected responder: {tool}")
        refs, desc, direct, number = _decode(tool, args, prompt)
        reference_rows.append([(*_resolve(card, player, board, vocab), role, amount)
                               for card, role, amount in refs])
        places = [0.] * 32
        for place in args.get("places", []):
            seq, loc = place["sequence"], place["location"]
            if loc not in ("monster_zone", "spell_zone", "pendulum_zone", "field_zone") or not 0 <= seq < 8:
                raise ValueError(f"Unexpected place: {place}")
            offset = 0 if place["player"] == player else 16
            places[offset + seq + (0 if loc == "monster_zone" else 8)] = 1.
        index = args.get("index")
        rows.append(one_hot(tool, TOOLS) + one_hot(args.get("command"), COMMANDS)
                    + one_hot(args.get("position"), (1, 2, 4, 8))
                    + one_hot(args.get("hand"), (1, 2, 3))
                    + [float(args.get("accept") is True), float(args.get("cancel", False)),
                       float(index is None), float(direct), len(refs) / 10,
                       number / 100, prompt.get("min", 0) / 10, prompt.get("max", 0) / 10,
                       prompt.get("count", 0) / 10, float(prompt.get("forced", False)),
                       float(prompt.get("finishable", False)), float(prompt.get("cancelable", False)),
                       float(prompt.get("disable_field", False)), prompt.get("acc", 0) / 100,
                       float(prompt.get("mode") == "exact"), prompt.get("total_needed", 0) / 10]
                    + places + _bits(args.get("races_mask", 0), 64)
                    + _bits(args.get("attribs_mask", 0), 32)
                    + _bits(desc.get("strcode", 0), 64))
    a, r = len(rows), max(1, max(map(len, reference_rows)))
    indices = torch.full((a, r), NO_BOARD_REF, dtype=torch.long)
    ids = torch.zeros((a, r), dtype=torch.long)
    features = torch.zeros((a, r, CARD_DIM), dtype=torch.float32)
    roles = torch.zeros((a, r), dtype=torch.long)
    amounts = torch.zeros((a, r), dtype=torch.float32)
    for i, references in enumerate(reference_rows):
        for j, (row, card_id, feats, role, amount) in enumerate(references):
            indices[i, j], ids[i, j], roles[i, j] = row, card_id, role
            features[i, j] = torch.tensor(feats, dtype=torch.float32)
            amounts[i, j] = amount / 10
    return {"action_features": torch.tensor(rows, dtype=torch.float32).reshape(a, ACTION_DIM),
            "action_card_refs": indices, "action_card_ids": ids,
            "action_card_features": features, "action_card_roles": roles,
            "action_card_amounts": amounts, "action_card_mask": roles != 0}


def encode_decision(decision, vocab):
    """Accept a YGO-Bench DecisionRequest; ready for the future policy model."""
    obs = decision.observation
    if decision.player != obs["perspective_player"]:
        raise ValueError("Decision perspective mismatch")
    return {**encode_state(obs, vocab), **encode_actions(obs, decision.legal_actions, vocab)}
