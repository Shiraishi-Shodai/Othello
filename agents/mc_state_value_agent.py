import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from collections import defaultdict
from common.constants import *
from common.utils import *
from agents.abstracts.mc_agent import MCAgent

class McStateValueAgent(MCAgent):
    
    def __init__(self, gamma : float, alpha : float, epsilon : float | None, train_mode : bool):
        super().__init__(gamma, alpha, epsilon, train_mode)
        self.V     : dict[bytes, float]  = defaultdict(float)
        self.cnts  : dict[bytes, int]  = defaultdict(int)

    def get_action(self, state : torch.Tensor, legal_actions : list[int]):
        state_key        = self.convert_state_key(state)
        if state_key not in self.pi:
            self.pi[state_key] = self.init_action_probs(legal_actions)

        pi               = self.pi[state_key]
        actions          = list(pi.keys())
        action_probs     = list(pi.values())
        return np.random.choice(actions, p=action_probs).item()
    
    def learn(self):
        if not self.train_mode:
            return
        
        G = 0
        for experiment in reversed(self.memory):
            state_key = self.convert_state_key(experiment.state)
            self.cnts[state_key] += 1
            target = experiment.reward - self.gamma * G
            self.V[state_key] += self.alpha * (target - self.V[state_key])