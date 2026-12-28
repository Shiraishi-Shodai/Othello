import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from agents.abstracts.reinforcement_learning_agent import ReinforcementLearningAgent
from abc import ABC

class QTableAgent(ReinforcementLearningAgent, ABC):
    
    def __init__(self):
        self.Q       : dict[tuple[bytes, int], float]
    
    def greedy_probs(self, Q : dict[tuple[bytes, int], float], legal_actions : list[int]) -> dict[int, float]:
        action_probs : dict[int, float] = {}
        return action_probs