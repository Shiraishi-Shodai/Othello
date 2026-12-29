import sys,os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import math
from collections import defaultdict
from common.utils import *
from agents.abstracts.mc_agent import MCAgent
from agents.abstracts.q_table_agent import QTableAgent
import pickle
class McActionValueAgent(MCAgent, QTableAgent):
    def __init__(self, gamma : float, alpha : float, epsilon : float, train_mode : bool) -> None:
        super().__init__(gamma, alpha, epsilon, train_mode)
    
    def get_action(self, state, legal_actions, train=True):
        state_key = convert_state_key(state)
        
        # 方策は動的に生成するため、初めて扱うstateが入力されたときはランダムに方策を初期化する
        if not self.pi[state_key]:
            self.pi[state_key] = self.init_action_probs(legal_actions)
        pi = self.pi[state_key]
        actions = list(pi.keys())
        action_probs = list(pi.values())
        
        return np.random.choice(actions, p=action_probs)
        
    def learn(self):
        G : float = 0
        for experiment in reversed(self.memory):
            state_key = convert_state_key(experiment.state)
            # 収益 = 割引率付き報酬和
            # 近い将来の報酬ほど重要に見せる(1つのエピソード内の)
            G = experiment.reward + self.gamma * G
            action_key = (state_key, experiment.action)
            # Agentが置かれる状況(状態遷移確率、方策)はエピソードごとに変化するため、
            # 過去のデータの重要性はエピソードごとに小さくする
            # 近い将来の収益程、重要に見せかける
            # オセロでは、1つのエピソード内に2回以上同じ状態になることはない。(パスの場合であっても、プレイヤーを切り替えるためにstateの0次元目を入れ替えるため状態は変化する)
            # →エピソードを繰り返したとき、後続のエピソードで計算された収益程重要と見せかける
            self.Q[action_key] += (G - self.Q[action_key]) * self.alpha
            self.pi[state_key] = self.greedy_probs(state_key, self.Q, experiment.legal_actions, self.epsilon)
            
    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.pi, f)
    
    def load(self, path):
        with open(path, "rb") as f:
            self.pi = pickle.load(f)