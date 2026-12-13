import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../../../"))
from agents.mc_state_value_agent import McStateValueAgent
from agents.mc_action_value_agent import McActionValueAgent
from envs.othello_numpy import Othello
import numpy as np
from common.constants import *
from tqdm import tqdm

def main():
    env          = Othello()
    random_agent = McStateValueAgent()
    mc_agent     = McActionValueAgent()
    match_num    = 1000
    agents       = [random_agent, mc_agent]
    result_dict  = dict.fromkeys(agents, 0)
    advance      = 0
    
    mc_agent.load(fr"C:/Users/siran/ML-Projects/Othello/experiments/monte_carlo/action_value/policy.pkl")
    
    for m in tqdm(range(match_num),
                  desc="matching nowz!"):
        state = env.reset()
        random_agent.reset()
        mc_agent.reset()
        
        agent_idx = advance
        # print(agent_idx)
        while True:
            agent = agents[agent_idx]
            # 合法手計算
            legal_actions = env.compute_legal_actions(state)
            # 行動選択
            action        = agent.get_action(state, legal_actions)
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