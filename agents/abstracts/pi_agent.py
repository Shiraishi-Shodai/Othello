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

    def convert_state_key(self, state : torch.Tensor) -> bytes:
        if state.dtype != BOARD_DTYPE:
            raise ValueError(f"dtypeが異なります。dtype : {state.dtype}")
        
        if state.shape != (2, BOARD_SIZE, BOARD_SIZE):
            raise ValueError(f"shapeが異なります。shape : {state.shape}")
        
        return self.convert2npbytes(state)

    def convert2npbytes(self, original : torch.Tensor):
        # メモリ配置がスライスや転置等でずれていた場合は隣り合うように変換する
        return np.ascontiguousarray(original.detach().cpu().numpy(), dtype=BOARD_DTYPE_NUMPY).tobytes()