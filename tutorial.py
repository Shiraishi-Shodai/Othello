import numpy as np

state1 = np.array([[0, 1], 
                   [0, 1]], dtype=np.uint8)
state2 = state1.T
print(state1)
print(state2)


print("state1")
print("strides:", state1.strides)
print("flags:", state1.flags.c_contiguous)

print("\nstate2")
print("strides:", state2.strides)
print("flags:", state2.flags.c_contiguous)

state2_contiguous = np.ascontiguousarray(state2)

print("\nstate2_contiguous")
print("strides:", state2_contiguous.strides)
print("flags:", state2_contiguous.flags.c_contiguous)
print("shares_memory:", np.shares_memory(state1, state2_contiguous))

state = np.array([
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8]
], dtype=np.uint8)

state_T = state.T

print(np.shares_memory(state, state_T))
print(np.shares_memory(state, np.ascontiguousarray(state_T)))

# key1 = np.ascontiguousarray(state1).tobytes()
# key2 = np.ascontiguousarray(state2).tobytes()

# print(np.ascontiguousarray(state2))
# print(key1 == key2)
# print(key1)
# print(key2)