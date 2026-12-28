import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from agents.interfaces.trainable_agent import TrainableAgent
from agents.interfaces.agent_state_io import AgentStateIO
from abc import ABC

class ReinforcementLearningAgent(TrainableAgent, AgentStateIO, ABC):
    
    def __init__(self, gamma : float, alpha : float, epsilon : float):
        super().__init__()
        self.gamma   : float = gamma
        self.alpha   : float = alpha
        self.epsilon : float= epsilon