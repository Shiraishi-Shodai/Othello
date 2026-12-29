import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from agents.abstracts.reinforcement_learning_agent import ReinforcementLearningAgent
from abc import ABC
from collections import defaultdict
from common.constants import *
import torch
import numpy as np

class PiAgent(ReinforcementLearningAgent, ABC):
    
    def __init__(self, gamma : float, alpha : float, epsilon : float | None):
        super().__init__(gamma, alpha, epsilon)
        self.pi : dict[bytes, dict[int, float]] = defaultdict(dict)

    def init_action_probs(self, legal_actions : list[int]) -> dict[int, float]:
        assert len(legal_actions) > 0, "合法手が1つも存在しません"

        # 返り値として返すaction_probsを初期化
        action_probs : dict[int, float] = {}
        
        # 各合法手をランダムに選ぶ確率分布を生成
        random_prob = 1.0 / len(legal_actions)
        action_probs = {legal_action : random_prob for legal_action in legal_actions}
        return action_probs