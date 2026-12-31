import torch
import time

state = torch.randn(2, 8, 8, dtype=torch.float32)
# print(state.shape, state.device)

# torch.cuda.synchronize()
# start = time.perf_counter()

# for _ in range(1000):
#     gpu_state = state.to(device="cuda")

# torch.cuda.synchronize()
# elapsed = time.perf_counter() - start

# print(f"転送時間: {elapsed}秒")

stateb = state.to(dtype=torch.int)

print(state is stateb)