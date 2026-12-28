from typing import Protocol
import torch
class Agent(Protocol):
    def get_action(self, state: torch.Tensor, legal_actions : list[int]) -> int:
        ...