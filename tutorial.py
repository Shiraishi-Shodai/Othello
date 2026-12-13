import numpy as np
import torch
from common.utils import get_device
from common.constants import *

device = get_device()
a = torch.arange(10, device=device, dtype=torch.int8)
b = a.detach().clone()

print(a.device)
print(b.device)
print(a is b)
print(a == b)

print(torch.zeros((2, BOARD_SIZE, BOARD_SIZE), dtype=BOARD_DTYPE, device=device))
