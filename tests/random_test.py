import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import random
import numpy as np
import torch
import pytest
import argparse
from common.reproducibility import seed_everything

# parser = argparse.ArgumentParser()
# parser.add_argument(
#     "--seed",
#     type=int,
#     default=None,
#     help="Random seed. None means no explicit seed."
# )

# args = parser.parse_args()

# if args.seed is not None:
#     seed_everything(args.seed)

def test_random_random():
    random.seed(42)
    x1 = random.randint(1, 100)
    random.seed(42)
    x2 = random.randint(1, 100)
    
    assert x1 == x2

def test_numpy_randn():
    np.random.seed(42)
    x1 = np.random.randn(1)
    np.random.seed(42)
    x2 = np.random.randn(1)
    assert x1 == x2

def test_numpy_randint():
    np.random.seed(42)
    x1 = np.random.randint(1, 100, size=1)
    np.random.seed(42)
    x2 = np.random.randint(1, 100, size=1)
    assert x1 == x2

def test_numpy_randomchoice():
    np.random.seed(42)
    x1 = np.random.choice(list(range(100)))
    np.random.seed(42)
    x2 = np.random.choice(list(range(100)))

    assert x1 == x2
    
def test_torch_random():
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    x1 = torch.randn((1, ))

    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)
    x2 = torch.randn((1, ))
    assert x1 == x2