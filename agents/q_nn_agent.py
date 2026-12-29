import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import torch
from common.constants import *
from common.utils import *
from agents.interfaces.agent_state_io import AgentStateIO
from agents.abstracts.reinforcement_learning_agent import ReinforcementLearningAgent
from collections import deque
from torch.optim import Adam
from safetensors.torch import save_file, load_file
from models.mlp import MLP
from schemas.experiment import Experiment
from schemas.dqn_experiment import DQNExperiment
import torch.nn as nn
from typing import cast
from schemas.metrics import Metrics

class QNNAgent(ReinforcementLearningAgent, AgentStateIO):
    def __init__(self,                        
                    gamma       : float          =0.9, 
                    alpha       : float          =0.01, 
                    epsilon     : float          =0.1,
                    buffer_size : int            =10000,
                    batch_size  : int            =32,
                    device      : str            ="cuda",
                    model       : torch.nn.Module=MLP()):
        super().__init__(gamma, alpha, epsilon)
        self.gamma       = gamma
        self.alpha       = alpha
        self.epsilon     = epsilon
        self.device      = device
        self.buffer_size = buffer_size
        self.batch_size  = batch_size
        self.buffer : deque[DQNExperiment] = deque(maxlen=self.buffer_size)
        
        self.qnet = model
        self.criterion = nn.MSELoss()
        self.optimizer = Adam(params=self.qnet.parameters())
    
    def get_action(self, state, legal_actions):
        if torch.randn(1,) < self.epsilon:
            random_idx = torch.randint(low=0, high=len(legal_actions), size=(1,)).item()
            return legal_actions[random_idx]
        
        mask  = make_mask(legal_actions, device=self.device)        
        qs    = self.forward(self.qnet, state, mask)
        max_q_action = torch.argmax(qs, dim=-1).item()
        
        return max_q_action
    
    def observe(self, experiment : Experiment):
        self.buffer.append(cast(DQNExperiment, experiment))
    
    def forward(self, net, x, mask, actions=None):
        
        qs = net(x)
        qs = qs.masked_fill(mask, float("-inf"))
        
        return qs
        
    def get_batch(self):
        samples      = self.buffer
        model_state_shape = (-1, next(self.qnet.parameters()).shape[1])
        
        # 学習に使用するデータ(envでは全tensorをCPUで操作するため、modelようにGPU化)
        # 状態は形状が1次元またはそれ以上の形状として扱う可能性があるため柔軟に対応できるstackを使用
        states       = torch.cat([adjust_model_state(sample.state, model_state_shape) for sample in samples], dim=0).to(device=self.device)
        next_states  = torch.cat([adjust_model_state(sample.next_state, model_state_shape) for sample in samples], dim=0).to(device=self.device)
        
        # action, reward, doneはスカラ値であることは変わらないためTensor配列とする
        actions      = torch.tensor([sample.action for sample in samples], device=self.device)
        rewards      = torch.tensor([sample.reward for sample in samples], device=self.device)
        done         = torch.tensor([sample.done for sample in samples], device=self.device)
        
        # Q値をマスクするためにQ行列と同じ形状のone-hot行列に変換したマスクを作る
        # masks         = torch.cat([make_mask(sample.legal_actions, device=self.device) for sample in samples], dim=0)
        # next_masks    = torch.cat([make_mask(sample.next_legal_actions, device=self.device) for sample in samples], dim=0)

        masks         = make_mask_matrix([sample.legal_actions for sample in samples], device=self.device)
        next_masks    = make_mask_matrix([sample.next_legal_actions for sample in samples], device=self.device)
        
        return states, actions, rewards, masks, next_states, next_masks, done
        
    def learn(self) -> None | Metrics:
        if len(self.buffer) < self.buffer_size:
            return None
        
        states, actions, rewards, masks, next_states, next_masks, done = self.get_batch()
        
        # stateに対するQ値の計算
        qs = self.forward(self.qnet, states, masks)
        qs = qs[torch.arange(self.batch_size), actions]
        
        # next_stateに対するQ値の計算
        with torch.no_grad():
            next_qs = self.forward(self.qnet, next_states, next_masks)
            next_max_qs = torch.max(next_qs, dim=-1).values

        # torch.bool → torch.float32
        done = done.to(dtype=MODEL_DTYPE)
        
        # 1. if done = True : target  = reward - 0
        # 2. self.gamma * next_max_qs = 相手視点での価値 
        #                      target = reward - 相手視点の価値
        target = rewards - (done - 1) * self.gamma * next_max_qs
        
        # 勾配計算グラフをリセット
        self.optimizer.zero_grad()
        # 損失の計算
        loss = self.criterion(qs, target)
        # 逆伝搬
        loss.backward()
        # パラメータ更新
        self.optimizer.step()
        
        return Metrics(loss=loss.item())

    def train(self):
        self.qnet.train()
    
    def eval(self):
        self.qnet.eval()
    
    def end_episode(self):
        pass
    
    @torch.inference_mode()
    def evaluate_average_max_q(self, states, masks) -> float:
        self.eval()

        qs = self.forward(self.qnet, states, masks)
        max_qs = torch.max(qs, dim=-1).values
        mean_max_q = torch.mean(max_qs).item()

        self.train()
        return mean_max_q
    
    def save(self, path):
        save_file(self.qnet.state_dict(), path)
    
    def load(self, path):
        state_dict = load_file(path, device=str(self.device))
        self.qnet.load_state_dict(state_dict)
