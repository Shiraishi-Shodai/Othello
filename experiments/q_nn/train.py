import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from envs.othello import Othello
from agents.q_nn_agent import QNNtAgent
from common.constants import *
from common.utils import *
from tqdm import tqdm


def main():
    device = get_device()
    episodes = 10000
    env = Othello(device=device)
    gamma = 0.9
    alpha = 0.1
    epsilon = 0.1
    buffer_size = 100000
    batch_size = 32
    q_net_dim = (PASS_ACTION*2, 100, ACTION_SIZE)
    agent = QNNtAgent(
        gamma=gamma,
        alpha=alpha,
        epsilon=epsilon,
        buffer_size=buffer_size,
        batch_size=batch_size,
        q_net_dim=q_net_dim,
        device=device
    )
    
    
if __name__ == "__main__":
    main()
