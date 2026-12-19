import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from envs.othello import Othello
from agents.random_agent import RandomAgent
from common.utils import get_device, make_mask
from tqdm import tqdm
from safetensors.torch import save_file
import torch
from common.constants import *

def main():
    device = get_device()
    env = Othello(device="cpu")
    agent = RandomAgent()
    
    episodes = 100
    states = []
    masks   = []
    
    for episode in tqdm(range(episodes),
                        "Collection!!"):
        state = env.reset()
        legal_actions = env.compute_legal_actions(state)

        while True:
            action = agent.get_action(state, legal_actions)
            state, action, reward, legal_actions, next_state, next_legal_actions, current_player, done = env.step(action, legal_actions)
            mask = make_mask(legal_actions, device)

            states.append(state.detach().clone())
            masks.append(mask.detach().clone())

            if done:
                break
        
            state = next_state
            legal_actions = next_legal_actions
    
    # deviceはCPUで保存する
    save_file({
        "states" : torch.stack([state for state in states]).to(dtype=MODEL_DTYPE),
        "masks"  : torch.cat([mask  for mask  in masks ])
        },
            fr"data/evaluation/random_agent_{episodes}_episodes.safetensors"     
    )
    
            
if __name__ == "__main__":
    main()
        