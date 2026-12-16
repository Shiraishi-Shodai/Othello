import numpy as np
import torch
from common.utils import get_device
from common.constants import *

device = get_device()
a = torch.arange(24, device=device, dtype=torch.long).reshape(2, 3, 4)
b = torch.flip(a, dims=[0]).detach().clone()

b[0, 0, 0] = 100

print(a)
print(b)