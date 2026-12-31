
import os
import random
import numpy as np
import torch

def seed_everything(seed: int = 42) -> None:

    # Python標準ライブラリの乱数生成器を固定する
    # random.random(), random.randint(), random.shuffle() など
    random.seed(seed)

    # NumPyの乱数生成器を固定する
    # np.random.rand(), np.random.randint(), np.random.choice() など
    np.random.seed(seed)

    # PyTorchのCPU側の乱数生成器を固定する
    # モデルの重み初期化、Dropout、torch.rand() など
    torch.manual_seed(seed)

    # PyTorchのGPU側の乱数生成器を固定する
    # CUDA上で実行される乱数処理など
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # cuDNNのベンチマークによるアルゴリズム選択を無効化
    torch.backends.cudnn.benchmark = False

    # 決定論的なアルゴリズムを優先する
    torch.backends.cudnn.deterministic = True

    # 決定論的でない演算があればエラーにする
    torch.use_deterministic_algorithms(True)