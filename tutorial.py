import torch

a = torch.tensor([
    [1, 0, 2],
    [0, 3, 4]
])

b = a == 0
c = b.flatten()
print(torch.where(c))