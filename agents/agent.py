from abc import ABC, abstractmethod

class Agent(ABC):
    @abstractmethod
    def get_action(self, state, legal_actions):
        pass
    
    @abstractmethod
    def update(self, *args, **kwargs):
        pass
    
    @abstractmethod
    def save(self, save_weight_path):
        pass
    
    @abstractmethod
    def load(self, save_weight_path):
        pass