from collections import deque
from itertools import islice
import torch
import numpy as np
from common.utils import get_device, ReplaySample
from collections import deque

device = get_device()
# x = torch.arange(3*5).reshape(3, 5)
# legal_actions = [
#     [1, 2],
#     [0],
#     [0, 1, 2]
# ]

x = torch.tensor([
    [10, 20, 30],
    [40, 50, 60],
    [70, 80, 90]
])

index = torch.tensor([
    [0, 1, 0],
    [2, 0, -1]
])

result = torch.gather(x, dim=0, index=index)

print(result)