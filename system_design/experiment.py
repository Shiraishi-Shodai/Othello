import torch
from typing import NamedTuple
from dataclasses import dataclass
import time, tracemalloc
import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from common.utils import get_device

# class ReplaySampleNamedTuple(NamedTuple):
#     state               : torch.Tensor
#     action              : int
#     reward              : float
#     legal_actions       : list[int]
#     next_state          : torch.Tensor
#     next_legal_actions  : list[int]
#     done                : bool
    
# @dataclass
# class ReplaySampleDataClass:
#     state               : torch.Tensor
#     action              : int
#     reward              : float
#     legal_actions       : list[int]
#     next_state          : torch.Tensor
#     next_legal_actions  : list[int]
#     done                : bool
    
# @dataclass(slots=True)
# class ReplaySampleDataSlotClass:
#     state               : torch.Tensor
#     action              : int
#     reward              : float
#     legal_actions       : list[int]
#     next_state          : torch.Tensor
#     next_legal_actions  : list[int]
#     done                : bool
    

# state = torch.arange(2*8*8, dtype=torch.float32, device="cuda").reshape(2, 8, 8)
# action = 1
# reward = 10
# legal_actions = [1, 2, 3]
# next_state = torch.arange(10, 10+(2*8*8), dtype=torch.float32, device="cuda").reshape(2, 8, 8)
# next_legal_actions = [4, 5, 6, 7, 8, 9, 10]
# done = False

# print("NamedTuple")
# tracemalloc.start()
# t = time.time()
# replaySampleNamedTuple = ReplaySampleNamedTuple(
#     state=state,
#     action=action,
#     reward=reward,
#     legal_actions=legal_actions,
#     next_state=next_state,
#     next_legal_actions=next_legal_actions,
#     done=done
# )

# print(f"経過時間: {time.time() - t}")
# current, peak = tracemalloc.get_traced_memory() # 経過時間: 1.7642974853515625e-05
# tracemalloc.stop()
# print(f"メモリ使用量: {current}, {peak}")         # メモリ使用量: 104, 662
# print(f"サイズ: {sys.getsizeof(replaySampleNamedTuple)}") # サイズ: 96

# print("ReplaySampleDataClass")
# tracemalloc.start()
# t = time.time()
# replaySampleDataClass = ReplaySampleDataClass(
#     state=state,
#     action=action,
#     reward=reward,
#     legal_actions=legal_actions,
#     next_state=next_state,
#     next_legal_actions=next_legal_actions,
#     done=done
# )
# print(f"経過時間: {time.time() - t}")
# current, peak = tracemalloc.get_traced_memory()  # 経過時間: 2.384185791015625e-05
# tracemalloc.stop()
# print(f"メモリ使用量: {current}, {peak}")          # メモリ使用量: 88, 642
# print(f"サイズ: {sys.getsizeof(replaySampleDataClass)}") # サイズ: 48 (__dict__ のサイズは含まれない)
# print(f"サイズ: {sys.getsizeof(replaySampleDataClass.__dict__)}") # サイズ: 296

# print("ReplaySampleDataSlotClass")
# tracemalloc.start()
# t = time.time()
# replaySampleDataSlotClass = ReplaySampleDataSlotClass(
#     state=state,
#     action=action,
#     reward=reward,
#     legal_actions=legal_actions,
#     next_state=next_state,
#     next_legal_actions=next_legal_actions,
#     done=done
# )
# print(f"経過時間: {time.time() - t}")
# current, peak = tracemalloc.get_traced_memory() # 経過時間: 1.811981201171875e-05
# tracemalloc.stop()
# print(f"メモリ使用量: {current}, {peak}")         # メモリ使用量: 88, 642
# print(f"サイズ: {sys.getsizeof(replaySampleDataSlotClass)}") # サイズ: 88



# from pympler import asizeof

# # 100万件のオブジェクトを生成
# print("NamedTuple: 100万件")
# replay_sample_list : list[ReplaySampleNamedTuple] = []

# tracemalloc.start()
# t = time.time()

# for i in range(1000000):
#     state = torch.arange(2*8*8, dtype=torch.float32, device="cuda").reshape(2, 8, 8)
#     action = 1
#     reward = 10
#     legal_actions = [1, 2, 3]
#     next_state = torch.arange(10, 10+(2*8*8), dtype=torch.float32, device="cuda").reshape(2, 8, 8)
#     next_legal_actions = [4, 5, 6, 7, 8, 9, 10]
#     done = False
    
#     replaySampleNamedTuple = ReplaySampleNamedTuple(
#         state=state,
#         action=action,
#         reward=reward,
#         legal_actions=legal_actions,
#         next_state=next_state,
#         next_legal_actions=next_legal_actions,
#         done=done
#     )
    
#     replay_sample_list.append(replaySampleNamedTuple)

# print(f"経過時間: {time.time() - t}")
# current, peak = tracemalloc.get_traced_memory() # 経過時間: 118.15521907806396
# tracemalloc.stop()
# print(f"メモリ使用量: {current}, {peak}")         # メモリ使用量: 580.2MiB, 580.2MiB
# print(f"list自体のサイズ: {sys.getsizeof(replay_sample_list)}") # サイズ: 8,448,728
# print(f"オブジェクト全体の{asizeof.asizeof(replay_sample_list) / 1024 / 1024:.2f}MiB") # 1015.14MiB


# print()
# print(f"Tensor Stack")
# states = []
# actions = []
# rewards = []
# legal_actions_list = []
# next_states = []
# next_legal_actions_list = []
# dones = []

# capacity = 1000000

# tracemalloc.start()
# t = time.perf_counter()

# for i in range(capacity):
#     state = torch.arange(2*8*8, dtype=torch.float32, device="cuda").reshape(2, 8, 8)
#     action = 1
#     reward = 10
#     legal_actions = [1, 2, 3]
#     next_state = torch.arange(10, 10+(2*8*8), dtype=torch.float32, device="cuda").reshape(2, 8, 8)
#     next_legal_actions = [4, 5, 6, 7, 8, 9, 10]
#     done = False
    
#     states.append(state)
#     actions.append(action)
#     rewards.append(reward)
#     legal_actions_list.append(legal_actions)
#     next_states.append(next_state)
#     next_legal_actions_list.append(next_legal_actions)
#     dones.append(done)

# # Tensorにまとめる
# states = torch.stack(states)
# actions = torch.tensor(actions)
# rewards = torch.tensor(rewards)
# next_states = torch.stack(next_states)
# dones = torch.tensor(dones)

# elapsed = time.perf_counter() - t

# current, peak = tracemalloc.get_traced_memory()
# tracemalloc.stop()

# print(f"経過時間: {elapsed:.3f}秒")
# print(f"current: {current / 1024 / 1024:.2f} MiB")
# print(f"peak: {peak / 1024 / 1024:.2f} MiB")

# print(f"states: {states.shape}")
# print(f"states memory: {states.nelement() * states.element_size() / 1024**2:.2f} MiB")
# print(f"next_states memory: {next_states.nelement() * next_states.element_size() / 1024**2:.2f} MiB")
# Tensor Stack
# 経過時間: 153.921秒
# current: 214.48 MiB
# peak: 529.42 MiB
# states: torch.Size([1000000, 2, 8, 8])
# states memory: 488.28 MiB
# next_states memory: 488.28 MiB

print("Tensor Buffer")
device = get_device()
capacity = 1_000_000
tracemalloc.start()
states = torch.empty(
    (capacity, 2, 8, 8),
    dtype=torch.float32,
    device=device
)

next_states = torch.empty(
    (capacity, 2, 8, 8),
    dtype=torch.float32,
    device=device
)

t = time.perf_counter()

for i in range(capacity):
    states[i] = torch.rand(2, 8, 8)
    next_states[i] = torch.rand(2, 8, 8)

elapsed = time.perf_counter() - t
current, peak = tracemalloc.get_traced_memory()
tracemalloc.stop()

print(f"経過時間: {elapsed:.3f}秒")
print(f"current: {current / 1024 / 1024:.2f} MiB")
print(f"peak: {peak / 1024 / 1024:.2f} MiB")

print(f"states: {states.shape}")
print(f"states memory: {states.nelement() * states.element_size() / 1024**2:.2f} MiB")
print(f"next_states memory: {next_states.nelement() * next_states.element_size() / 1024**2:.2f} MiB")

# 経過時間: 94.109秒
# current: 0.00 MiB
# peak: 0.00 MiB
# states: torch.Size([1000000, 2, 8, 8])
# states memory: 488.28 MiB
# next_states memory: 488.28 MiB

# - NamedTuple：Pythonオブジェクトの管理コストが大きい。
# - Tensor Stack：Pythonリストの管理コストとstack時のコピーが発生する。
# - Tensor Buffer：連続したメモリ領域を直接利用するため、最も効率的になる可能性がある。