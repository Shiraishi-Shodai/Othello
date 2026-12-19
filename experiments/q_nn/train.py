import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from envs.othello import Othello
from agents.q_nn_agent import QNNAgent
from common.constants import *
from common.utils import *
from tqdm import tqdm
from matplotlib import pyplot as plt


def main():
    
    # 共通変数
    device           = get_device()
    epochs           = 10
    episodes         = 10
    save_weight_path = rf"{os.path.dirname(__file__)}\q_net_state_dict.safetensors"
    history          = {
        "epoch_average_action_value" : [],
        "epoch_loss"                 : []
    }
    
    # エージェントハイパーパラメータ
    gamma = 0.9
    alpha = 0.1
    epsilon = 0.1
    buffer_size = 100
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
    
    for epoch in tqdm(range(epochs),
                      "Training now!"):
        
        episode_action_value = 0
        episode_loss = 0
        
        for episode in range(episodes):
            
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
                metric = agent.update(replay_sample)
                if metric is not None:
                    q, loss = metric
                
                    # メトリクスの取得
                    episode_action_value += (q - episode_action_value) / (episode + 1)
                    episode_loss += (loss - episode_loss) / (episode + 1)
                
                if replay_sample.done:
                    break
                
                state         = next_state
                legal_actions = next_legal_actions
        
        history["epoch_average_action_value"].append(episode_action_value)
        history["epoch_loss"].append(episode_loss)
        
    agent.save(save_weight_path)

    # 学習結果の描画
    fig, ax = plt.subplots(1, 2, figsize=(8, 5))

    ax[0].plot(epoch, history["epoch_average_action_value"], marker=".", color="blue")
    ax[0].set_title("Average Q on QNN")
    ax[0].set_ylabel("Average Action Value(Q)")
    ax[0].set_xlabel("Training Epochs")
    ax[0].set_xticks(np.arange(0, len(epoch) + 1, len(history["epoch_average_action_value"])))
    ax[0].set_yticks(np.linspace(min(history["epoch_average_action_value"]), max(history["epoch_average_action_value"]), 10))
    
    ax[1].plot(epoch, history["epoch_loss"], marker=".", color="blue")
    ax[1].set_title("Loss Q on QNN")
    ax[1].set_ylabel("loss")
    ax[1].set_xlabel("Training Epochs")
    ax[1].set_xticks(np.arange(0, len(epoch) + 1, len(history["epoch_loss"])))
    ax[1].set_yticks(np.linspace(min(history["epoch_loss"]), max(history["epoch_loss"]), 10))
    
    fig.savefig("Training result.png")
    
if __name__ == "__main__":
    main()
