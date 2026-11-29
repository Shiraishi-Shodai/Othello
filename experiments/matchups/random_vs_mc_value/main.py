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
    
    players     = [random_agent, mc_agent]
    p           = [0.5, 0.5]
    result_dict   = dict.fromkeys(players, 0)
    player_idx  = np.random.choice(np.arange(2), p=p)
    player      = players[player_idx]
    
    print(result_dict)
    # for m in range(match_num):
    #     state = env.reset()
    #     random_agent.reset()
    #     mc_agent.reset()
    #     player_idx  = np.random.choice(np.arange(2), p=p)

    #     while True:
            
    #         player = players[player_idx]
    #         # 合法手計算
    #         legal_actions = env.compute_legal_actions(state)
    #         # 行動選択
    #         action        = player.get_action()
    #         # 着手
    #         next_state, reward, done, current_player = env.step(action, legal_actions)
            
    #         if done:
    #             if reward == DRAW:
    #                 pass
                
    #             # 勝利数をカウントアップ
    #             result_dict[player] += 1
    #             break
            
    #         # プレイヤー交代
    #         player_idx = 1 - player_idx

    # for k, v in result_dict.items():
    #     print(type(k).__name__, v)
    
if __name__ == "__main__":
    main()