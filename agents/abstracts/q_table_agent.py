import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from agents.abstracts.reinforcement_learning_agent import ReinforcementLearningAgent
from abc import ABC
from agents.interfaces.agent_state_io import AgentStateIO
from collections import defaultdict

class QTableAgent(ReinforcementLearningAgent, AgentStateIO, ABC):
    
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.Q       : dict[tuple[bytes, int], float] = defaultdict(float)
    
    def greedy_probs(self, state_key : bytes,  Q : dict[tuple[bytes, int], float], legal_actions : list[int], epsilon: float) -> dict[int, float]:
        assert len(legal_actions) > 0, "合法手が存在しません"
        qs : dict[int, float] = {legal_action : Q[state_key, legal_action] for legal_action in legal_actions}
        base_prob = epsilon / len(legal_actions)
        action_probs : dict[int, float] = {action : base_prob for action in qs.keys()}
        max_action = next(a for a, q in qs.items() if q == max(qs.values()))
        action_probs[max_action] += 1.0 - epsilon
        return action_probs