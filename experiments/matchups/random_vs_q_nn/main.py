import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "../../.."))
from envs.othello import Othello
from agents.random_agent import RandomAgent
from agents.q_nn_agent import QNNAgent
from common.constants import *
from tqdm import tqdm
from common.utils import *
from models.mlp import MLP

def main():
    device       = get_device()
    env          = Othello(device="cpu")
    random_agent = RandomAgent()
    
    gamma = 0.9
    alpha = 0.1
    epsilon = 0.1
    buffer_size = 100
    batch_size = buffer_size # 経験再生を使用しないため
    input_size = BOARD_SIZE*BOARD_SIZE*2
    q_net_dim = (input_size, 100, ACTION_SIZE)
    model_state_shape = (-1, input_size)
    
    q_nn_agent = QNNAgent(
        gamma=gamma,
        alpha=alpha,
        epsilon=epsilon,
        buffer_size=buffer_size,
        batch_size=batch_size,
        device=device,
        model=MLP(q_net_dim, device=device)
    )
    
    match_num    = 100
    agents       = [random_agent, q_nn_agent]
    result_dict  = dict.fromkeys(agents, 0)
    advance      = 0
    
    q_nn_agent.load(r"experiments/q_nn/q_net_state_dict_20261231_222007.safetensors")
    
    for m in tqdm(range(match_num),
                  desc="matching nowz!"):
        state = env.reset()
        
        agent_idx = advance

        while True:
            agent = agents[agent_idx]
            # 合法手計算
            legal_actions = env.compute_legal_actions(state)
            
            # 行動選択
            if isinstance(agent, QNNAgent):
                action        = agent.get_action(adjust_model_state(state, model_state_shape, device=device), legal_actions)
            else:
                action        = agent.get_action(state, legal_actions)

            # 着手
            state, action, reward, legal_actions, next_state, next_legal_actions, current_player, done = env.step(action, legal_actions)
            
            if done:
                if reward == DRAW:
                    break
                
                # 勝利数をカウントアップ
                result_dict[agent] += 1
                break
            
            # 盤面を次の盤面へ変更
            state = next_state
            legal_actions = next_legal_actions
            # agent交代
            agent_idx = 1 - agent_idx
    
        # 先攻後攻を交互に交代
        advance = 1 - advance
        
    for k, v in result_dict.items():
        print(f"Agent : {k.__class__.__name__}, wins : {v}")
        
if __name__ == "__main__":
    main()