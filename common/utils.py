import math
from common.constants import *
import torch

def id2position(id):
    row = id // BOARD_SIZE
    col = id % BOARD_SIZE
    
    return (row, col)

def position2id(position):
    action_row, action_col = position
    return action_row * BOARD_SIZE + action_col

# def convert_state_key(state):
#     if state.dtype != BOARD_DTYPE:
#         raise ValueError(f"dtypeが異なります。dtype : {state.dtype}")
    
#     if state.shape != (2, BOARD_SIZE, BOARD_SIZE):
#         raise ValueError(f"shapeが異なります。shape : {state.shape}")
    
#     return convert2npbytes(state)
    
# def convert2npbytes(original):
#     # メモリ配置がスライスや転置等でずれていた場合は隣り合うように変換する
#     return np.ascontiguousarray(original, dtype=BOARD_DTYPE).tobytes()

def convert_state_key(state : torch.Tensor) -> bytes:
    if state.dtype != BOARD_DTYPE:
        raise ValueError(f"dtypeが異なります。dtype : {state.dtype}")
    
    if state.shape != (2, BOARD_SIZE, BOARD_SIZE):
        raise ValueError(f"shapeが異なります。shape : {state.shape}")
    
    return convert2npbytes(state)

def convert2npbytes(original : torch.Tensor):
    # メモリ配置がスライスや転置等でずれていた場合は隣り合うように変換する
    return np.ascontiguousarray(original.detach().cpu().numpy(), dtype=BOARD_DTYPE_NUMPY).tobytes()


def valid_gamma(gamma):
    if (0 > gamma or gamma > 1) or not math.isfinite(gamma):
        raise ValueError("割引率には0~1の値を設定してください。")
    
def valid_alpha(alpha):
    if (0 > alpha or alpha > 1) or not math.isfinite(alpha):
        raise ValueError("alphaには0~1の値を設定してください。")

def get_winner(end_reward, end_player, result_dict):
    pass
        
def init_random_pi(legal_actions):
    """合法手の数を考慮した上で方策をランダム化
    """
    if not legal_actions:
        raise ValueError("パスも含めた合法手が存在しません。")

    random_prob      = 1.0 / len(legal_actions)  # 合法手の各行動パターンを取りえる確率
    random_pi = {legal_action : random_prob for legal_action in legal_actions}
    
    return random_pi

def argmax(xs):
    idxes = [i for i, x in enumerate(xs) if x == max(xs)]
    if len(idxes) == 1:
        return idxes[0]
    elif len(idxes) == 0:
        return np.random.choice(len(xs)).item()

    selected = np.random.choice(idxes).item()
    return selected


def greedy_policy(Q, state, epsilon=0, legal_actions=[65]):
    if not legal_actions:
        raise ValueError("パスも含めた合法手が存在しません。")
    
    qs = [Q[(state, action)] for action in legal_actions]
    max_action = legal_actions[argmax(qs)]  # OR np.argmax(qs)
    base_prob = epsilon / len(legal_actions)
    action_probs = {action: base_prob for action in legal_actions}  #{0: ε/4, 1: ε/4, 2: ε/4, 3: ε/4}
    action_probs[max_action] += (1 - epsilon)
    return action_probs

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def make_mask(x, device):
    mask = torch.ones(ACTION_SIZE, device=device)
    mask[x] = 0
    return mask.reshape(1, ACTION_SIZE).to(torch.bool)

def make_mask_matrix(legal_actions_batch, device):
    # パフォーマンス改善対応
    sample_len = len(legal_actions_batch)
    masks = torch.ones((sample_len, ACTION_SIZE), device=device)
    
    for i, legal_actions in enumerate(legal_actions_batch):
        masks[i, legal_actions] = 0
            
    return masks.to(torch.bool)

def adjust_model_state(x, model_state_shape):
    # contiguous()          : reshapeをするため、reshape後の形状に対してメモリの並び替えをする
    # to(dtype=MODEL_DTYPE) : 環境はメモリ効率を考えてlong型。モデルはfloat型での入力が必要であるため型変換
    # detach().clone()      : ゲームのプレイ中に扱うstate, next_stateに参照が原因で影響を与えないように値コピー
    return x.reshape(*model_state_shape).contiguous().to(dtype=MODEL_DTYPE).detach().clone()