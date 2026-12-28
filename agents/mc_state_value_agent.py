import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from collections import defaultdict
import math
from common.constants import *
from common.utils import *
from agents.abstracts.mc_agent import MCAgent

class McStateValueAgent(MCAgent):
    
    def __init__(self, gamma : float, alpha : float, epsilon : float):
        super().__init__(gamma, alpha, epsilon)
        self.V     : dict[bytes, float]  = defaultdict(float)                         # 状態価値関数

mc = McStateValueAgent(0.9, 0.1, 0.01)
print(mc.__dict__)

    # def get_action(self, state, legal_actions, train=True):
    #     state_key        = convert_state_key(state)
    #     if state_key not in self.pi:
    #         self.pi[state_key] = self.remake_pi(legal_actions)

    #     pi               = self.pi[state_key]
    #     actions          = list(pi.keys())
    #     action_probs     = list(pi.values())
    #     return np.random.choice(actions, p=action_probs).item()
    
    # def add(self, state, action, reward, current_player):
    #     self.memory.append((state.copy(), action, reward, current_player))
    
    # def reset(self):
    #     self.memory.clear()
        
    # def eval(self):
    #     # エピソードの終了から現在の状態までの収益
    #     G = 0
    #     for data in reversed(self.memory):
    #         state, action, reward, _ = data
    #         state_key = convert_state_key(state)
    #         # ステップごとにプレイヤーが入れ替わるから符号はマイナスにする
    #         G = reward - self.gamma * G
    #         self.cnts[state_key] += 1
    #         self.V[state_key] += (G - self.V[state_key]) / self.cnts[state_key]