import numpy as np
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from collections import defaultdict, deque
from common.utils import init_random_pi, convert_state_key, convert2npbytes
from common.utils import greedy_policy
import pickle

def mak_legal_state_key(state, legal_actions):
    state_b = convert_state_key(state)
    legal_actions_b = convert2npbytes(legal_actions)
    return (state_b, legal_actions_b)

class SarsaOffPolicyAgent:
    def __init__(self, gamma=0.9, alpha=0.1, epsilon=0.1):
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.Q = defaultdict(lambda: 0)
        self.pi = defaultdict(dict)
        self.b  = defaultdict(dict)
        self.memory = deque(maxlen=2)

    def get_action(self, state, legal_actions, train=True):
        state = convert_state_key(state)
        action = 0
        
        if train:
            action = self._train_get_action(state, legal_actions)
        else:
            action = self._evaluate_get_action(state, legal_actions)
        
        return action
    
    def _train_get_action(self, state, legal_actions):
        if state not in self.pi.keys():
            self.pi[state] = init_random_pi(legal_actions)
        
        if state not in self.b.keys():
            self.b[state] = init_random_pi(legal_actions)

        action_probs = self.b[state]
        actions = list(action_probs.keys())
        probs   = list(action_probs.values())

        return np.random.choice(actions, p=probs).item()
    
    def _evaluate_get_action(self, state, legal_actions):
        if state not in self.pi.keys():
            self.pi[state] = init_random_pi(legal_actions)
            print(f"init pi!")
        else:
            print(f"It's found!!!")
            
        action_probs = self.pi[state]
        actions = list(action_probs.keys())
        probs   = list(action_probs.values())
        
        return np.random.choice(actions, p=probs).item()
        
    def reset(self):
        self.memory.clear()
    
    def update(self, state, action, reward, next_state, done, legal_actions):
        state = convert_state_key(state)
        
        self.memory.append((state, action, reward, done, legal_actions))
        if len(self.memory) < 2:
            return
        
        state, action, reward, done, legal_actions = self.memory[0]
        next_state, next_action, _, _, _ = self.memory[1]
        
        if done:
            next_q = 0
            rho    = 1
        else:
            next_q = self.Q[next_state, next_action]
            rho    = self.pi[next_state][next_action] / self.b[next_state][next_action]

        # target = rho * (reward + self.gamma * next_q)
        # 現在のプレイヤー視点で行動したときの行動価値を計算
        target = rho * (reward - self.gamma * next_q)
        self.Q[state, action] += (target - self.Q[state, action]) * self.alpha
        
        self.pi[state] = greedy_policy(self.Q, state, 1, legal_actions)
        self.b[state] = greedy_policy(self.Q, state, self.epsilon, legal_actions)

    def save(self, save_weight_path):
        print(save_weight_path)
        with open(save_weight_path, "wb") as f:
            pickle.dump({
                "pi": self.pi,
                "b" : self.b},
                f)
    
    def load(self, save_weight_path):
        with open(save_weight_path, "rb") as f:
            data = pickle.load(f)
            
        self.pi = data["pi"]
        self.b = data["b"]