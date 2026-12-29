import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from typing import Protocol
from schemas.experiment import Experiment
from agents.interfaces.agent import Agent
from schemas.metrics import Metrics
from agents.interfaces.agent_state_io import AgentStateIO

class TrainableAgent(AgentStateIO, Protocol):
        
    def observe(self, experiment : Experiment) -> None:
        ...
        
    def learn(self) -> None | Metrics:
        ...
        
    def end_episode(self) -> None:
        ...
    
    def train(self) -> None:
        ...
        
    def eval(self) -> None:
        ...