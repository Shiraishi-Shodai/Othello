from typing import Protocol

"""Protocolについて
"""

class Agent(Protocol):
    """行動選択"""

    def get_action(self, state, legal_actions) -> int:
        pass
    

class Trainable(Protocol):
    """学習"""

    def observe(self, experiment) -> None:
        pass
    
    def learn(self) -> None:
        pass
    
class Checkpointable(Protocol):
    """保存・読み込み"""
    
    def save(self, path: str) -> None:
        pass
    
    def load(self, path: str) -> None:
        pass