import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import torch
from torch import nn
from common.constants import *
from common.utils import get_device
from agent import Agent
from collections import deque
from torch.optim import Adam, SGD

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
    

class QNetAgent(Agent):
    def __init__(self,                        
                    gamma=0.9, 
                    alpha=0.01, 
                    epsilon=0.1,
                    buffer_size=10000,
                    batch_size=32,
                    q_net_dim=(PASS_ACTION*2, 150, ACTION_SIZE),
                    device="cuda"):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.epsilon = epsilon
        self.device = device
        self.buffer_size = buffer_size
        self.batch_size = batch_size
        self.buffer = deque(maxlen=self.buffer_size)
        
        self.qnet = QNet(dims=q_net_dim, device=self.device)
        self.optimizer = SGD(params=self.qnet.parameters())
    
    def get_action(self, state, legal_actions):
        if torch.randn(1,) < self.epsilon:
            return torch.randint(low=0, high=PASS_ACTION, size=(1,)).item()
        
        qs = self.qnet(state)
        mask = torch.zeros_like(qs, device=self.device, dtype=torch.long)
        mask[:, torch.tensor(legal_actions, dtype=torch.long)] = 1
        qs *= mask
        max_q = torch.argmax(qs).item()
        
        return max_q
    
    def add(self, data):
        self.buffer.append(data)
        
    def get_batch(self):
        samples     = self.buffer
        states      = torch.stack([sample[0] for sample in samples])
        actions     = torch.tensor([sample[1] for sample in samples])
        rewards     = torch.tensor([sample[2] for sample in samples])
        next_states = torch.stack([sample[3] for sample in samples])
        done        = torch.tensor([sample[4] for sample in samples])
        
        return states, actions, rewards, next_states, done
        
    def update(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.buffer_size:
            self.add((state, action, reward, next_state, done))
            return
        
        states, actions, rewards, next_states, done = self.get_batch()
        qs = self.qnet(states)
        qs = qs[:, actions]
        
        next_qs = self.qnet(next_states)
        next_max_q = next_qs.max(dims=1)

        target = reward + self.gamma * next_max_q
        
        self.optimizer.zero_grad()
        loss = nn.MSELoss(qs, target)
        loss.backward()
        self.optimizer.step()
    
    def save(self, save_weight_path):
        pass
    
    def load(self, save_weight_path):
        pass
        


device = get_device()
agent = QNetAgent(epsilon=0)
test_data = torch.arange(2 * 8 * 8, dtype=torch.float32, device=device).reshape(1, -1)
legal_actions = [0, 1, 2]
q = agent.get_action(test_data, legal_actions)
