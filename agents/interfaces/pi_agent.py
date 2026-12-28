import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from typing import Protocol
from schemas.experiment import Experiment
from agents.interfaces.trainable_agent import TrainableAgent
from agents.interfaces.agent_state_io import AgentStateIO

class PiAgent(TrainableAgent, AgentStateIO, Protocol):
    def init_pi(self, legal_actions : list[int]) -> dict[int, float]:
        ...