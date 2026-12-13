import numpy as np
import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), r"..\.."))
from agents.sarsa_off_policy_agent import SarsaOffPolicyAgent
from envs.othello_numpy import Othello
from common.render import *
from tqdm import tqdm
from matplotlib import pyplot as plt
from datetime import datetime

def main():
    gamma = 0.9
    alpha = 0.1
    epsilon = 0.1
    env = Othello()
    agent = SarsaOffPolicyAgent(gamma=gamma, alpha=alpha, epsilon=epsilon)
    save_weight_path = rf"{os.path.dirname(__file__)}\policy.pkl"
    episodes = 1000
    player = {
        BLACK: "BLACK",
        WHITE: "WHITE"
    }
    
    history = {
        "avg_reward": {},
        "q_table_size": {},
        "mean_abs_td_error": {},
    }
    
    for episode in tqdm(
                    range(episodes),
                    desc=f"Game playing! episodes: {episodes}"):

        state = env.reset()
        agent.reset()
        episode_reward = []
        
        while True:
            legal_actions = env.compute_legal_actions(state)
            action = agent.get_action(state, legal_actions)

            next_state, reward, done, current_player = env.step(action, legal_actions)
            agent.update(state, action, reward, next_state, done, legal_actions)
            
            episode_reward.append(reward)
            # print(f"Episode: {episode + 1} : player: {player[current_player]}, reward: {reward}, done: {done}")
            
            if  done:
                history["avg_reward"][episode + 1] = np.mean(episode_reward).item()
                agent.update(next_state, None, None, None, None, None)
                break
            
            state = next_state

    agent.save(save_weight_path)
    
    print(f"獲得した行動価値数 : {len(agent.Q):,}")
    # plt.scatter(np.arange(len(history["avg_reward"])), list(history["avg_reward"].values()))
    # plt.savefig(fr"{os.path.dirname(__file__)}\avg_reward_{datetime.now():%Y%m%d%H%M%S}.png")


if __name__ == "__main__":
    main()