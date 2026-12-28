import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from abc import ABC
from agents.abstracts.reinforcement_learning_agent import ReinforcementLearningAgent
from agents.abstracts.pi_agent import PiAgent
from schemas.experiment import Experiment

class MCAgent(ReinforcementLearningAgent, PiAgent, ABC):
    def __init__(self, gamma : float, alpha : float, epsilon : float):
        super().__init__(gamma, alpha, epsilon)
        self.memory : list[Experiment] = []
    