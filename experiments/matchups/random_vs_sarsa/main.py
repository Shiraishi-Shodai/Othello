import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../../../"))
from agents.mc_state_value_agent import McStateValueAgent
from agents.sarsa_off_policy_agent import SarsaOffPolicyAgent
from envs.othello_numpy import Othello
import numpy as np
from common.constants import *
from tqdm import tqdm

def main():
    env          = Othello()
    random_agent = McStateValueAgent()
    sarsa_agent  = SarsaOffPolicyAgent()
    match_num    = 100
    agents       = [random_agent, sarsa_agent]
    result_dict  = dict.fromkeys(agents, 0)
    advance      = 0
    
    sarsa_agent.load(fr"./experiments/sarsa/policy.pkl")
    
    # for m in tqdm(range(match_num),
    #               desc="matching nowz!"):
    for m in range(match_num):
        state = env.reset()
        random_agent.reset()
        agent_idx = advance
        print(f"Episode: {m + 1}")

        while True:
            agent = agents[agent_idx]
            # 合法手計算
            legal_actions = env.compute_legal_actions(state)
            # 行動選択
            action        = agent.get_action(state, legal_actions, False)
            # 着手
            next_state, reward, done, current_player = env.step(action, legal_actions)

            if done:
                if reward == DRAW:
                    break
                
                # 勝利数をカウントアップ
                result_dict[agent] += 1
                break
            
            # 盤面を次の盤面へ変更
            state = next_state
            # agent交代
            agent_idx = 1 - agent_idx
    
        # 先攻後攻を交互に交代
        advance = 1 - advance
        
    for k, v in result_dict.items():
        print(f"Agent : {k.__class__.__name__}, wins : {v}")
        
if __name__ == "__main__":
    main()