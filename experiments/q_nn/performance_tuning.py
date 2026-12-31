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
import mlflow
import time

def main():
    """MLFlowを使って実行条件ごとの処理時間を比較できるようにしたい
       
       - 1エピソードあたり6.4秒
       - エピソードによっては1秒未満で1エピソードを終えている
       
       ボトルネック候補
       - GPUの同期待ち 
        - 1棋譜あたりの処理時間は？
       - CPU使用率の圧迫
       
    """
    
    # ========= 共通利用 =========
    device   = get_device()
    episodes = 30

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

    # ========= パフォーマンス測定対象条件 =========
    performance_conditions : dict[str, list[int]] = {
        "epochs" : [1],
    }
    
    # ========= MLFlow設定 =========
    mlflow.set_experiment("QNN-performance-some-epochs")
    
    for condition_epochs in tqdm(performance_conditions["epochs"]):
        # 実験条件ごとに以下を初期化
        agent = QNNAgent(
            gamma=gamma,
            alpha=alpha,
            epsilon=epsilon,
            buffer_size=buffer_size,
            batch_size=batch_size,
            device=device,
            model=MLP(q_net_dim, device=device)
        )
        
        history["epoch_average_action_value"].clear()
        history["epoch_average_loss"].clear()
        
        with mlflow.start_run(run_name="epoch{condition_epochs}-QNN"):
            
            for epoch in range(condition_epochs):
                    mlflow.log_params({
                        "epochs" : condition_epochs,
                        "episodes" : episodes,
                        "batch_size" : batch_size,
                        "q_net_dim" : q_net_dim
                    })
                    
                    average_loss : float = 0
                    cnts         : int   = 0
                    episode_time : float = 0
                    episode_cnts : int   = 0
                    record_cnts  : int   = 0
                    
                    for episode in range(episodes):
                        start_episode_time = time.perf_counter()
                        
                        state         = env.reset()
                        legal_actions = env.compute_legal_actions(state)
                        while True:
                            record_cnts += 1
                            start_record_time = time.perf_counter()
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
                            
                            record_elapsed_time = time.perf_counter() - start_record_time
                            mlflow.log_metric("record_elapsed_time", record_elapsed_time, step=record_cnts)
                            if experiment.done:
                                break
                            
                            state         = experiment.next_state
                            legal_actions = experiment.next_legal_actions
                        episode_elapsed_time = time.perf_counter() - start_episode_time     
                        episode_time += episode_elapsed_time
                        episode_cnts += 1
                        mlflow.log_metric("episode_elapsed_time", episode_elapsed_time, step=episode)
                        mlflow.log_metric("episode_time", episode_time)
                        mlflow.log_metric("episode_cnts", episode_cnts)
                        mlflow.log_metric("episode_average_time", episode_time / episode_cnts, step=episode)
            
                    average_q = agent.evaluate_average_max_q(evaluation_state, evaluation_masks)
                    
                    history["epoch_average_action_value"].append(average_q)
                    history["epoch_average_loss"].append(average_loss)
                    
                    mlflow.log_metric("epoch_average_action_value", average_q, step=epoch)
                    mlflow.log_metric("epoch_average_loss", average_loss, step=epoch)
                    
    
if __name__ == "__main__":
    main()