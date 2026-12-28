import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from abc import ABC
from agents.abstracts.reinforcement_learning_agent import ReinforcementLearningAgent
from agents.abstracts.pi_agent import PiAgent
from schemas.experiment import Experiment
import torch
import numpy as np

class MCAgent(PiAgent, ABC):
    def __init__(self, gamma : float, alpha : float, epsilon : float | None, train_mode : bool):
        super().__init__(gamma, alpha, epsilon)
        self.train_mode : bool = train_mode
        self.memory     : list[Experiment] = []
    
    def observe(self, experiment):
        return self.memory.append(experiment)

    def end_episode(self):
        self.train()
        self.learn()
        self.memory.clear()

    def train(self):
        self.train_mode = True
    
    def eval(self):
        self.train_mode = False