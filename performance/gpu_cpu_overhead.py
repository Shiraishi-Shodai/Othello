import torch
import time

device = "cuda"

torch.manual_seed(42)
x = torch.randn(2048, 2048, device=device)

# A : GPUへの処理依頼だけを計測
start = time.perf_counter()

for _ in range(100):
    y = torch.matmul(x, x)

elapsed_a = time.perf_counter() - start

# GPUの処理完了を待つ
torch.cuda.synchronize()

# B : 同期しながら計測
start = time.perf_counter()

for _ in range(100):
    y = torch.matmul(x, x).detach().to(device="cpu").numpy()
    # torch.cuda.synchronize()

elapsed_b = time.perf_counter() - start

print(f"非同期: {elapsed_a:.4f}秒")
print(f"同期あり: {elapsed_b:.4f}秒")