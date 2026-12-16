import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from envs.othello import Othello as TorchOthello
from envs.othello_numpy import Othello as NumpyOthello
from common.constants import *

def to_numpy(state):
    if isinstance(state, torch.Tensor):
        return state.detach().cpu().numpy()
    
    return state

def assert_same_state(torch_state, numpy_state):
    np.testing.assert_array_equal(
        to_numpy(torch_state),
        to_numpy(numpy_state)
    )
    
def create_envs():
    return TorchOthello(), NumpyOthello()

def test_initial():
    torch_env, numpy_env = create_envs()

    assert torch_env.start_state.shape == numpy_env.start_state.shape
    assert torch_env.start_state.dtype == torch.long
    assert numpy_env.start_state.dtype == np.int8
    assert torch_env.current_player == numpy_env.current_player
    assert torch_env.current_player == BLACK
    
def test_reset():
    torch_env, numpy_env = create_envs()

    torch_state = torch_env.reset()
    numpy_state = numpy_env.reset()

    assert_same_state(torch_state, numpy_state)
    assert torch_env.current_player == numpy_env.current_player


def test_compute_legal_actions():
    torch_env, numpy_env = create_envs()

    torch_actions = torch_env.compute_legal_actions(torch_env.agent_state)
    numpy_actions = numpy_env.compute_legal_actions(numpy_env.agent_state)

    assert torch_actions == numpy_actions


def test_flip():
    torch_env, numpy_env = create_envs()

    torch_actions = torch_env.compute_legal_actions(torch_env.agent_state)
    numpy_actions = numpy_env.compute_legal_actions(numpy_env.agent_state)

    for action in torch_actions:
        torch_state = torch_env.flip(torch_env.agent_state, action)
        numpy_state = numpy_env.flip(numpy_env.agent_state, action)

        assert_same_state(torch_state, numpy_state)

def test_change_player():
    torch_env, numpy_env = create_envs()

    torch_state = torch_env.change_player(torch_env.agent_state)
    numpy_state = numpy_env.change_player(numpy_env.agent_state)

    assert_same_state(torch_state, numpy_state)
    assert torch_env.current_player == numpy_env.current_player


def test_first_step():
    torch_env, numpy_env = create_envs()

    torch_actions = torch_env.compute_legal_actions(torch_env.agent_state)
    numpy_actions = numpy_env.compute_legal_actions(numpy_env.agent_state)

    assert torch_actions == numpy_actions

    # 同じ合法手を選択する
    action = min(torch_actions)

    torch_result = torch_env.step(action, torch_actions)
    numpy_result = numpy_env.step(action, numpy_actions)

    torch_state, torch_reward, torch_done, torch_player = torch_result
    numpy_state, numpy_reward, numpy_done, numpy_player = numpy_result

    assert_same_state(torch_state, numpy_state)
    assert torch_reward == numpy_reward
    assert torch_done == numpy_done
    assert torch_player == numpy_player


def test_full_game():
    torch_env, numpy_env = create_envs()

    for _ in range(130):
        torch_actions = torch_env.compute_legal_actions(
            torch_env.agent_state
        )
        numpy_actions = numpy_env.compute_legal_actions(
            numpy_env.agent_state
        )

        assert torch_actions == numpy_actions

        # 常に同じ行動を選択する
        action = min(torch_actions)

        torch_result = torch_env.step(action, torch_actions)
        numpy_result = numpy_env.step(action, numpy_actions)

        torch_state, torch_reward, torch_done, torch_player = torch_result
        numpy_state, numpy_reward, numpy_done, numpy_player = numpy_result

        assert_same_state(torch_state, numpy_state)
        assert torch_reward == numpy_reward
        assert torch_done == numpy_done
        assert torch_player == numpy_player

        if torch_done:
            break
    else:
        raise AssertionError("ゲームが130手以内に終了しませんでした")

