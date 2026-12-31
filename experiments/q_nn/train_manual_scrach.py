import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))
from envs.othello import Othello
from agents.q_nn_agent import QNNAgent
from common.constants import *
from common.utils import *
from tqdm import tqdm
from matplotlib import pyplot as plt
from common.eval import *
from datetime import datetime
from pathlib import Path
from models.mlp import MLP
from schemas.metrics import Metrics
from schemas.experiment import Experiment
from common.reproducibility import seed_everything

def main():
    # ========= 乱数数列の固定 =========
    seed_everything(seed=42)
    
    # ========= 出力先ディレクトリの生成 =========
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = Path(fr"{os.path.dirname(__file__)}/{timestamp}")
    output_path.mkdir(exist_ok=True)
    
    # ========= 共通利用 =========
    device           = get_device()
    epochs           = 3
    episodes         = 10
    path = rf"{output_path}\q_net_state_dict.safetensors"

    # ========= メトリクス =========
    # Average Max Q	: モデルがどの行動に対して価値が高いと評価しているか
    # TD Loss	    : モデルが自分の作った教師信号にどれだけ適合しているか
    # Win Rate	    : 実際にどれだけ強い行動を選択できているか
    history : dict[str, list]        = {
        "epoch_average_action_value" : [],
        "epoch_average_loss"                 : []
    }
    
    # ========= エージェントハイパーパラメータ =========
    gamma = 0.9
    alpha = 0.1
    epsilon = 0.1
    buffer_size = 100
    batch_size = buffer_size # 経験再生を使用しないため
    input_size = BOARD_SIZE*BOARD_SIZE*2
    q_net_dim = (input_size, 100, ACTION_SIZE)
    model_state_shape = (-1, input_size)
    
    # ========= 検証準備 =========
    # Average Max Q	: モデルがどの行動に対して価値が高いと評価しているか
    # TD Loss	    : モデルが自分の作った教師信号にどれだけ適合しているか
    # Win Rate	    : 実際にどれだけ強い行動を選択できているか
    evaluation_datafile = r"data/evaluation/random_agent_100_episodes.safetensors"
    evaluation_dataset  = load_evaluate_dataset(evaluation_datafile, device=device)
    evaluation_state    = adjust_model_state(evaluation_dataset["states"], model_state_shape)
    evaluation_masks    = evaluation_dataset["masks"]
    
    # ========= メインオブジェクト =========
    env   = Othello(device="cpu")
    agent = QNNAgent(
        gamma=gamma,
        alpha=alpha,
        epsilon=epsilon,
        buffer_size=buffer_size,
        batch_size=batch_size,
        device=device,
        model=MLP(q_net_dim, device=device)
    )
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    for epoch in tqdm(range(epochs),
                      "Training now!"):
        
        average_loss : float = 0
        cnts         : int   = 0
        
        for episode in range(episodes):
            
            state         = env.reset()
            legal_actions = env.compute_legal_actions(state)

            while True:

                action        = agent.get_action(adjust_model_state(state, model_state_shape).to(device=device), legal_actions)
                experiment : Experiment = env.step(action, legal_actions)
        
                agent.observe(experiment)
                # 学習
                metrics : Metrics | None = agent.learn()
                if isinstance(metrics, Metrics):
                    
                    # メトリクスの取得
                    loss = metrics.loss
                    cnts += 1
                    average_loss += (loss - average_loss) / cnts
                
                if experiment.done:
                    break
                
                state         = experiment.next_state
                legal_actions = experiment.next_legal_actions
        
        average_q = agent.evaluate_average_max_q(evaluation_state, evaluation_masks)
        
        history["epoch_average_action_value"].append(average_q)
        history["epoch_average_loss"].append(average_loss)
        
    agent.save(path)

    # 学習結果の描画
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))

    ax[0].plot(np.arange(epochs), history["epoch_average_action_value"], marker=".", color="blue")
    ax[0].set_title("Average Q on QNN")
    ax[0].set_ylabel("Average Action Value(Q)")
    ax[0].set_xlabel("Training Epochs")
    ax[0].set_xticks(np.arange(0, epochs + 1, len(history["epoch_average_action_value"])))
    ax[0].set_yticks(np.linspace(min(history["epoch_average_action_value"]), max(history["epoch_average_action_value"]), 10))
    
    ax[1].plot(np.arange(epochs), history["epoch_average_loss"], marker=".", color="blue")
    ax[1].set_title("Loss Q on QNN")
    ax[1].set_ylabel("loss")
    ax[1].set_xlabel("Training Epochs")
    ax[1].set_xticks(np.arange(0, epochs + 1, len(history["epoch_average_loss"])))
    ax[1].set_yticks(np.linspace(min(history["epoch_average_loss"]), max(history["epoch_average_loss"]), 10))
    
    fig.savefig(fr"{output_path}\training_result.png")
    
if __name__ == "__main__":
    main()