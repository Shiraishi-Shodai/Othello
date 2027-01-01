import torch
from common.constants import *
from common.utils import *
from schemas.experiment import Experiment

class Othello:
    DIRECTIONS = [
        (-1, 0),  # 上
        (-1, 1),  # 右上
        (0, 1),   # 右
        (1, 1),   # 右下
        (1, 0),   # 下
        (1, -1),  # 左下
        (0, -1),  # 左
        (-1, -1)  # 左上
    ]    
        
    def __init__(self, device):
        self.device = device
        # 盤面の初期化
        self.start_state = torch.zeros((2, BOARD_SIZE, BOARD_SIZE), dtype=BOARD_DTYPE, device=self.device)
        self.start_state[0, 3, 4] = OWN_CELL
        self.start_state[0, 4, 3] = OWN_CELL
        self.start_state[1, 3, 3] = OWN_CELL
        self.start_state[1, 4, 4] = OWN_CELL
        
        self.agent_state = self.start_state.detach().clone()
        self.current_player = BLACK
        
    def reset(self):
        self.agent_state = self.start_state.detach().clone()
        self.current_player = BLACK
        return self.agent_state
    
    def change_player(self, next_state):
        next_state = torch.flip(next_state, dims=[0]).detach().clone()
        self.current_player = 1 - self.current_player
        return next_state
        
    def next_state(self, state, action, legal_actions):
        next_state = state
                
        # actionが合法手に含まれない
        if action not in legal_actions:
            raise ValueError(f"{action}は合法手ではありません")
        
        # パスの場合はそのまま返す
        if action == PASS_ACTION:
            # パス以外の合法手が存在するにも関わらず、パスを選択した場合は、例外とする
            non_pass_actions = [legal_action for legal_action in legal_actions if legal_action != PASS_ACTION]
            if non_pass_actions:
                raise ValueError("Passは選択できません")
        else:
            action_row, action_col = id2position(action)
            if not self._validate_index(action_row, action_col):
                raise ValueError("indexが不正です")
            next_state = self.flip(state, action)
        
        # プレイヤー視点入れ替え(参照を持つビューではなく、独立した配列を生成するためにcopyを使用)
        next_state = self.change_player(next_state)

        return next_state
      
    def reward(self, next_state, done):
        # ゲーム進行中
        if not done:
            return PROGRESS

        # next_stateでは視点が入れ替わっているため、
        # [0]が次に行動するプレイヤー、[1]が直前に行動したプレイヤー
        opponent_cells = torch.sum(next_state[0]).item()
        agent_cells  = torch.sum(next_state[1]).item()

        # 引き分け
        if agent_cells == opponent_cells:
            return DRAW
        
        # 勝ち
        if agent_cells > opponent_cells:
            return WIN
        
        # 負け
        return LOSE

    def is_done(self, next_state):
        # 終了条件1: 盤面がすべて埋まった
        sum_board = torch.sum(next_state, dim=0)
        if torch.all(sum_board == OWN_CELL).item():
            return True
        
        # 終了条件2: 2人も合法手が存在しない
        agent_legal_actions = self.compute_legal_actions(next_state)
        opponent_legal_actions = self.compute_legal_actions(torch.flip(next_state, dims=[0]))
        if agent_legal_actions == [PASS_ACTION] and opponent_legal_actions == [PASS_ACTION]:
            return True
        
        # それ以外はゲーム進行中
        return False

    def step(self, action, legal_actions):
        state = self.agent_state
        current_player = self.current_player
        next_state = self.next_state(state, action, legal_actions)
        next_legal_actions = self.compute_legal_actions(next_state)
        done = self.is_done(next_state)
        reward = self.reward(next_state, done)

        self.agent_state = next_state
        
        return Experiment(
            state=state,
            action=action,
            reward=reward,
            legal_actions=legal_actions,
            next_state=next_state,
            next_legal_actions=next_legal_actions,
            current_player=current_player,
            done=done
            ) 
    
    def compute_legal_actions(self, state):
        blank_actions = self._get_blank_actions(state)
        legal_actions = []
        
        for blank_action in blank_actions:
            if not self._is_flippable(state, blank_action):
                continue

            legal_actions.append(blank_action)
        
        # 合法手がない場合は、パスのみを選択可能な行動とする
        if not legal_actions:
            legal_actions.append(PASS_ACTION)
            
        return legal_actions
    
    def flip(self, state, action):
        next_state = state.detach().clone()
        # 反転可能な石がない
        flippable_all_positions = self._calc_flippable_positions(state, action)
        if not len(flippable_all_positions):
            return next_state
        
        flippable_rows, flippable_cols = flippable_all_positions[:, 0], flippable_all_positions[:, 1]
        
        # 着手
        action_row, action_col = id2position(action)
        next_state[0, action_row, action_col] = OWN_CELL
        
        # 反転できる石を反転
        # パターンa : 元々自分の石→相手にひっくり返された (1 → 0)
        # パターンb : 元々相手の石→ひっくり返した        (0 → 1)
        next_state[:, flippable_rows, flippable_cols] = 1 - state[:, flippable_rows, flippable_cols]
        return next_state
    
    def _validate_index(self, action_row, action_col):
        if action_row < 0 or action_row >= BOARD_SIZE or action_col < 0 or action_col >= BOARD_SIZE:
            return False
        return True
    
    def _get_blank_actions(self, state):
        occupied      = torch.sum(state, dim=0)
        blank_actions = occupied == BLANK_CELL
        blank_actions = blank_actions.flatten()
        blank_actions = torch.where(blank_actions)[0].tolist()
        return blank_actions
    
    def _is_flippable(self, state, action):
        flippable_all_positions = self._calc_flippable_positions(state, action)
        if len(flippable_all_positions):
            return True
        
        return False

    # def _is_flippable(self, state : torch.Tensor, action : int) -> bool:
    #     flippable : bool = False
        
    #     # ひっくり返せるマスのindexを取得する
    #     action_row, action_col = id2position(action)

    #     # 現在のプレイヤー視点を統一(自分のマスは1, 相手のマスは-1とする)
    #     state_mask = state[0] - state[1]
        
    #     for direction_row, direction_col in Othello.DIRECTIONS:
    #         next_row = action_row
    #         next_col = action_col
    #         has_stolen_cell = False
            
    #         while True:
    #             next_row += direction_row
    #             next_col += direction_col
                
    #             if not self._validate_index(next_row, next_col):
    #                 break

    #             next_cell = state_mask[next_row, next_col].item()

    #             if next_cell not in (BLANK_CELL, STOLEN_CELL, OWN_CELL):
    #                 raise ValueError("不正な値が取得されました")
                    
    #             if next_cell == BLANK_CELL:
    #                 break
                
    #             if next_cell == STOLEN_CELL:
    #                 has_stolen_cell = True
    #                 continue
                
    #             # 相手のマスを挟んだ先の自分のマス
    #             if next_cell == OWN_CELL and has_stolen_cell:
    #                 flippable = True
    #             break

    #         if flippable:
    #             break
        
    #     return flippable
    
    def _calc_flippable_positions(self, state, action):
        # ひっくり返せるマスのindexを取得する
        flippable_all_positions = []
        action_row, action_col = id2position(action)

        # 現在のプレイヤー視点を統一(自分のマスは1, 相手のマスは-1とする)
        state_mask = state[0] - state[1]
        
        for direction_row, direction_col in Othello.DIRECTIONS:
            flippable_positions = []
            next_row = action_row
            next_col = action_col
            
            while True:
                next_row += direction_row
                next_col += direction_col
                
                if not self._validate_index(next_row, next_col):
                    break

                next_cell = state_mask[next_row, next_col].item()

                if not (next_cell == BLANK_CELL or next_cell == STOLEN_CELL or next_cell == OWN_CELL):
                    raise ValueError("不正な値が取得されました")
            
                if next_cell == BLANK_CELL:
                    break

                if next_cell == STOLEN_CELL:
                    flippable_positions.append([next_row, next_col])
                    continue
                
                # 相手のマスを挟んだ先の自分のマス
                if len(flippable_positions):
                    flippable_all_positions.extend(flippable_positions)
                break

        if not flippable_all_positions:
            return flippable_all_positions
        
        flippable_all_positions = torch.tensor(flippable_all_positions, dtype=BOARD_DTYPE, device=self.device).reshape(-1, 2)
        return flippable_all_positions