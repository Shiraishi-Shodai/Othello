import pytest
import os

print(f"PYTHONHASHSEED: {os.environ.get('PYTHONHASHSEED')}")

def run_hash_test():
    value = "deep-learning"
    print(f"hash(value) : {hash(value)}")

    # setの順序も確認する
    values = {
        "python",
        "pytorch",
        "numpy",
        "transformer",
        "reinforcement-learning"
    }

    print(f"set iteration order : {list(values)}")
    
    for i in values:
        print(i)

run_hash_test()
run_hash_test()