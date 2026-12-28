from typing import NamedTuple
import torch

class Experiment(NamedTuple):
    state               : torch.Tensor
    action              : int
    reward              : float
    legal_actions       : list[int]
    next_state          : torch.Tensor | None
    next_legal_actions  : list[int] | None
    current_player      : int
    done                : bool | None