import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from torch import nn
from common.constants import *

class MLP(nn.Module):
    def __init__(self, dims : tuple =(PASS_ACTION*2, 150, ACTION_SIZE), 
                       device : torch.device = torch.device("cuda")
                       ):
        super().__init__()
        
        self.device = device
        self.layers = nn.ModuleList([nn.Linear(dims[i], dims[i + 1], device=self.device)  for i in range(len(dims) - 1)])
    
    def forward(self, x):
        for layer in self.layers[:-1]:
            x = nn.functional.relu(layer(x))
        
        return self.layers[-1](x)