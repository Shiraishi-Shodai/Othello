from collections import deque
from itertools import islice

a = deque([1, 2, 3])
b = a
print(a, type(a))
print(b, type(b))