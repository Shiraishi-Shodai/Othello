import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from typing import Protocol
from schemas.experiment import Experiment
from agents.interfaces.agent import Agent

class TrainableAgent(Agent, Protocol):
    def save(self, path : str) -> None:
        ...
        
    def load(self, path : str) -> None:
        ...