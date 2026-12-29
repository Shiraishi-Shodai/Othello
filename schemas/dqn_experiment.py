from schemas.experiment import Experiment
import torch

class DQNExperiment(Experiment):
    next_state          : torch.Tensor
    next_legal_actions  : list[int]