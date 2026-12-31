import random

random.seed(42)

x1 = random.randint(1, 100)

# random.seed(123)
_ = random.randint(1, 100)

random.seed(42)

x2 = random.randint(1, 100)

print(x1, x2)