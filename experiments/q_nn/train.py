import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from envs.othello import Othello
from agents.q_nn_agent import QNNAgent
from common.constants import *
from common.utils import *
from tqdm import tqdm


def main():
    
    # 共通変数
    device           = get_device()
    episodes         = 10
    save_weight_path = rf"{os.path.dirname(__file__)}\q_net_state_dict.safetensors"
    
    # エージェントハイパーパラメータ
    gamma = 0.9
    alpha = 0.1
    epsilon = 0.1
    buffer_size = 100000
    batch_size = 32
    input_size = BOARD_SIZE*BOARD_SIZE*2
    q_net_dim = (input_size, 100, ACTION_SIZE)
    model_state_shape = (-1, input_size)
    
    # インスタンス
    env   = Othello(device=device)
    agent = QNNAgent(
        gamma=gamma,
        alpha=alpha,
        epsilon=epsilon,
        buffer_size=buffer_size,
        batch_size=batch_size,
        q_net_dim=q_net_dim,
        device=device
    )
    
    for episode in tqdm(range(episodes),
                        "Training now!"):
        
        state         = env.reset()
        legal_actions = env.compute_legal_actions(state)
        agent.reset()

        while True:

            action        = agent.get_action(adjust_model_state(state, model_state_shape), legal_actions)
            state, action, reward, legal_actions, next_state, next_legal_actions, current_player, done = env.step(action, legal_actions)
                        
            replay_sample = ReplaySample(
                state=adjust_model_state(state, model_state_shape),
                action=action,
                reward=reward,
                legal_actions=legal_actions,
                next_state=adjust_model_state(next_state, model_state_shape),
                next_legal_actions=next_legal_actions,
                done=done
            )

            # 学習
            agent.update(replay_sample)
            
            if replay_sample.done:
                break
            
            state         = next_state
            legal_actions = next_legal_actions
        
    agent.save(save_weight_path)
    
if __name__ == "__main__":
    main()
