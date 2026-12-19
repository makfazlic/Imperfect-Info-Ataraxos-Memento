"""Only the acting player's information and legal actions enter the network."""

import pyspiel
import torch


def encode(state: pyspiel.State) -> dict[str, torch.Tensor]:
    return {
        "info": torch.tensor(state.information_state_tensor(), dtype=torch.float32),
        "legal": torch.tensor(state.legal_actions(), dtype=torch.long),
    }
