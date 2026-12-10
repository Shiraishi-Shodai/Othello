import numpy as np
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), r"..\.."))
from agents.sarsa_off_policy_agent import SarsaOffPolicyAgent
from envs.othello import Othello
from common.render import *
from tqdm import tqdm

def main():
    gamma = 0.9
    alpha = 0.1
    epsilon = 0.1
    env = Othello()
    agent = SarsaOffPolicyAgent(gamma=gamma, alpha=alpha, epsilon=epsilon)
    save_weight_path = rf"{os.path.dirname(__file__)}\policy.pkl"
    episodes = 10000
    
    for episode in tqdm(
                    range(episodes),
                    desc=f"Game playing! episodes: {episodes}"):
        
        state = env.reset()
        agent.reset()
        
        while True:
            legal_actions = env.compute_legal_actions(state)
            action = agent.get_action(state, legal_actions)

            next_state, reward, done, current_player = env.step(action, legal_actions)
            agent.update(state, action, reward, next_state, done, legal_actions)
            
            if  done:
                agent.update(next_state, None, None, None, None, None)
                break
            
            state = next_state

    agent.save(save_weight_path)


if __name__ == "__main__":
    main()