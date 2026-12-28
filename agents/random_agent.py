from agents.interfaces.agent import Agent
import torch

class RandomAgent(Agent):
    
    def get_action(self, state : torch.Tensor, legal_actions : list[int]) -> int:
        random_idx : int = int(torch.randint(low=0, high=len(legal_actions), size=(1,)).item())
        return legal_actions[random_idx]