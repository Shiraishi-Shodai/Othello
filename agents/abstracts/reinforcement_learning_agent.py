import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from agents.interfaces.trainable_agent import TrainableAgent
from abc import ABC

class ReinforcementLearningAgent(TrainableAgent, ABC):
    
    def __init__(self, gamma : float, alpha : float, epsilon : float | None):
        super().__init__()
        self.gamma   : float = gamma
        self.alpha   : float = alpha
        self.epsilon : float | None = epsilon