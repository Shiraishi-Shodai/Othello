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
        self.optimizer = Adam(params=self.qnet.parameters())
    
    def get_action(self, state, legal_actions):
        if torch.randn(1,) < self.epsilon:
            random_idx = torch.randint(low=0, high=len(legal_actions), size=(1,)).item()
            return legal_actions[random_idx]
        
        qs    = self.qnet(state)
        mask  = make_mask(legal_actions, device=self.device)
        qs    = qs.masked_fill(mask, float("-inf"))
        max_q = torch.argmax(qs).item()
        
        return max_q
    
    def add(self, replay_sample):
        self.buffer.append(replay_sample)
        
    def reset(self):
        self.buffer.clear()
        
    def get_batch(self):
        samples      = self.buffer
        
        # 状態は形状が1次元またはそれ以上の形状として扱う可能性があるため柔軟に対応できるstackを使用
        states       = torch.cat([sample.state for sample in samples], dim=0)
        next_states  = torch.cat([sample.next_state for sample in samples], dim=0)
        
        # action, reward, doneはスカラ値であることは変わらないためTensor配列とする
        actions      = torch.tensor([sample.action for sample in samples])
        rewards      = torch.tensor([sample.reward for sample in samples])
        done         = torch.tensor([sample.done for sample in samples])
        
        # Q値をマスクするためにQ行列と同じ形状のone-hot行列に変換したマスクを作る
        mask         = torch.cat([make_mask(sample.legal_actions, device=self.device) for sample in samples], dim=0)
        next_mask    = torch.cat([make_mask(sample.next_legal_actions, device=self.device) for sample in samples], dim=0)
        
        return states, actions, rewards, mask, next_states, next_mask, done
        
    def update(self, replay_sample):
        self.add(replay_sample)
        if len(self.buffer) < self.buffer_size:
            return None
        
        states, actions, rewards, mask, next_states, next_mask, done = self.get_batch()
        
        # stateに対するQ値の計算
        qs = self.qnet(states)
        qs = qs.masked_fill(mask, float(0))
        qs = qs[:, actions]
        # 今の状態におけるQ値を取得
        q  = qs[-1]
        
        # next_stateに対するQ値の計算
        next_qs = self.qnet(next_states)
        qs = next_qs.masked_fill(next_mask, float(0))
        next_max_q = next_qs.max(dims=1)

        # torch.bool → torch.float32
        done = done.to(dtype=MODEL_DTYPE)
        # ゲーム終了した次の状態における行動価値はいつも0となるように(done - 1)を計算
        # オセロは次の状態は相手視点になるためrewardから次のステップの行動価値を引く
        target = rewards - (done - 1) * self.gamma * next_max_q
        
        # 前回までの勾配グラフをリセット
        self.optimizer.zero_grad()
        # 損失の計算
        loss = nn.MSELoss(qs, target)
        # 逆伝搬
        loss.backward()
        # パラメータ更新
        self.optimizer.step()
        
        return q.item(), loss.item()
    
    def save(self, save_weight_path):
        save_file(self.qnet.state_dict(), save_weight_path)
    
    def load(self, save_weight_path):
        state_dict = load_file(save_weight_path, device=self.device)
        self.qnet.load_state_dict(state_dict)
        

# device = get_device()
# agent = QNetAgent(epsilon=0)
# test_data = torch.arange(2 * 8 * 8, dtype=torch.float32, device=device).reshape(1, -1)
# legal_actions = [0, 1, 2]
# q = agent.get_action(test_data, legal_actions)

# a = torch.tensor([True, False, True], device=device)
# b = a.to(torch.float32)
# print(a)
# print(b)
