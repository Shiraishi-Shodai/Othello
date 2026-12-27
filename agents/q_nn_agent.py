import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import torch
from torch import nn
from common.constants import *
from common.utils import *
from agents.agent import Agent
from collections import deque
from torch.optim import Adam, SGD
from safetensors.torch import save_file, load_file

class QNet(nn.Module):
    def __init__(self, dims=(PASS_ACTION*2, 150, ACTION_SIZE), 
                       device="cuda"
                       ):
        super().__init__()
        
        self.device = device
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1], device=self.device)  for i in range(len(dims) - 1)])
    
    def forward(self, x):
        for layer in self.layers[:-1]:
            x = nn.functional.relu(layer(x))
        
        return self.layers[-1](x)


class QNNAgent(Agent):
    def __init__(self,                        
                    gamma=0.9, 
                    alpha=0.01, 
                    epsilon=0.1,
                    buffer_size=10000,
                    batch_size=32,
                    q_net_dim=(BOARD_SIZE*BOARD_SIZE*2, 150, ACTION_SIZE),
                    device="cuda"):
        super().__init__()
        self.gamma       = gamma
        self.alpha       = alpha
        self.epsilon     = epsilon
        self.device      = device
        self.buffer_size = buffer_size
        self.batch_size  = batch_size
        self.buffer : deque[ReplaySample] = deque(maxlen=self.buffer_size)
        
        self.qnet = QNet(dims=q_net_dim, device=self.device)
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
    
    def add(self, replay_sample):
        self.buffer.append(replay_sample)
        
    def change_mode(self, train=True):
        if train:
            self.qnet.train()
        else:
            self.qnet.eval()
    
    def forward(self, net, x, mask, actions=None):
        
        qs = net(x)
        qs = qs.masked_fill(mask, float("-inf"))
        
        return qs
        
    def get_batch(self):
        samples      = self.buffer
        
        # 状態は形状が1次元またはそれ以上の形状として扱う可能性があるため柔軟に対応できるstackを使用
        states       = torch.cat([sample.state for sample in samples], dim=0).to(device=self.device)
        next_states  = torch.cat([sample.next_state for sample in samples], dim=0).to(device=self.device)
        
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
        
    def update(self, replay_sample):
        self.add(replay_sample)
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
        
        return loss
    
    @torch.inference_mode()
    def evaluate_average_max_q(self, states, masks) -> float:
        self.change_mode(train=False)

        qs = self.forward(self.qnet, states, masks)
        max_qs = torch.max(qs, dim=-1).values
        mean_max_q = torch.mean(max_qs).item()

        self.change_mode(train=True)
        return mean_max_q
    
    def save(self, save_weight_path):
        save_file(self.qnet.state_dict(), save_weight_path)
    
    def load(self, save_weight_path):
        state_dict = load_file(save_weight_path, device=str(self.device))
        self.qnet.load_state_dict(state_dict)
