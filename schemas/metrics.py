from typing import NamedTuple
import torch

class Metrics(NamedTuple):
    loss                              : torch.Tensor