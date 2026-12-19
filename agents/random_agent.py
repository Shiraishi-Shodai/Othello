from agents.agent import Agent
import torch

class RandomAgent(Agent):
    def __init__(self):
        pass
    
    def get_action(self, state, legal_actions):
        random_idx = torch.randint(low=0, high=len(legal_actions), size=(1,)).item()
        return legal_actions[random_idx]

    def update(self, *args, **kwargs):
        pass
    
    def save(self, save_weight_path):
        pass
    
    def load(self, save_weight_path):
        pass