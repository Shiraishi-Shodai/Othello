import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../../../"))
from agents.mc_state_value_agent import McStateValueAgent
from agents.mc_action_value_agent import McActionValueAgent
from envs.othello import Othello
import numpy as np
from common.constants import *

def main():
    env          = Othello()
    random_agent = McStateValueAgent()
    mc_agent     = McActionValueAgent()
    match_num    = 1
    agents       = [random_agent, mc_agent]
    result_dict  = dict.fromkeys(agents, 0)
    advance      = 1
    
    for m in range(match_num):
        state = env.reset()
        random_agent.reset()
        mc_agent.reset()
        
        # 先攻後攻を交互に交代
        advance = 1 - advance
        agent_idx = advance
        
        while True:
            agent = agents[agent_idx]
            # 合法手計算
            legal_actions = env.compute_legal_actions(state)
            # 行動選択
            action        = agent.get_action()
            # 着手
            next_state, reward, done, current_player = env.step(action, legal_actions)
            
            if done:
                if reward == DRAW:
                    break
                
                # 勝利数をカウントアップ
                result_dict[agent] += 1
                break
            
            # プレイヤー交代
            agent_idx = 1 - agent_idx
    
if __name__ == "__main__":
    main()