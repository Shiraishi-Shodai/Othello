from safetensors.torch import load_file
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from common.utils import get_device, adjust_model_state
import torch

# ① 評価用状態集合の作成
#        ↓
# ② 学習開始
#        ↓
# ③ 1エポック終了
#        ↓
# ④ 評価用状態集合をQNetに入力
#        ↓
# ⑤ 各状態の最大Q値を取得
#        ↓
# ⑥ 最大Q値の平均を計算
#        ↓
# ⑦ エポックと平均Q値を記録
#        ↓
# ⑧ 次のエポックへ

def load_evaluate_dataset(file_name, device):
    dataset = load_file(
        filename=file_name,
        device=str(device)
    )
    
    return dataset

# @torch.inference_mode()
# def evaluate_average_max_q(
#     agent,
#     states,
#     masks
# ) -> float:
#     qs = agent.forward(agent.qnet, states, masks)
#     max_qs = torch.max(qs, dim=-1).values
#     mean_max_q = torch.mean(max_qs).item()

#     return mean_max_q

# from agents.q_nn_agent import QNNAgent
# from common.constants import *

# device = get_device()
# dataset = load_evaluate_dataset(r"data/evaluation/random_agent_100_episodes.safetensors", device)


# agent = QNNAgent(device=device)
# input_size = BOARD_SIZE*BOARD_SIZE*2
# model_state_shape = (-1, input_size)

# states = adjust_model_state(dataset["states"], model_state_shape)
# masks  = dataset["masks"]

# print(states.shape, masks.shape)

# mean_max_q = evaluate_average_max_q(agent, states, masks)
# print(mean_max_q)