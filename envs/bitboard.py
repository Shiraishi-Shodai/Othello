import sys
import torch
import numpy as np
import time

# 1. 既存のTensor版環境を残す。
# 2. ビットボードによる盤面表現を実装する。
# 3. TensorからBitboardへの変換を実装する。
# 4. BitboardからTensorへの変換を実装する。
# 5. 合法手計算を実装する。
# 6. 石の反転処理を実装する。
# 7. 既存環境と動作結果を比較する。
# 8. 処理時間を比較する。

# https://www.hanshq.net/othello.html?utm_source=chatgpt.com
# https://sparthaje.github.io/pages/othello/index.html?utm_source=chatgpt.com

"""1マスの表現
"""
# bit = 1 << 0 # 10進数1を0ビット目から左に1ビットシフト
# print(bit)

# bit = 1 << 1  # 10進数1を1ビット目から左に1ビットシフト
# print(bit)

# bit = 11 << 1  # 10進数11を1ビット目から左に1ビットシフト
# print(bit)

# bit = 1 << 63

# print(bit)
# print(f"{bit:b}") # 2進数表現
# print(bit.bit_length()) # 2進数の桁数
# print(bit.bit_count()) # 1が立っている数
# print(type(bit)) # int

"""int型における任意精度整数
   整数の大きさに応じてメモリを確保する領域と動的に変える。非常に大きな整数を扱えるデータ型
"""

"""64ビットでの表現
"""
# bit = (1 << 0) | (1 << 63)
# print(bit)
# print(f"{bit:b}") # 2進数表現
# print(bit.bit_length()) # 2進数の桁数
# print(bit.bit_count()) # 1が立っている数

"""torch.Tensorとメモリ効率性の確認
"""
# tensor_board = torch.zeros((8, 8), dtype=torch.uint8)
# bit_board    = 1 << 63
# print(f"tensor board: {sys.getsizeof(tensor_board)}") # 72 byte
# print(f"int : {sys.getsizeof(bit_board)}") # 36 byte

"""ハンズオン 1：ビットシフトで隣接マスを調べる
"""
# - D4：ビット番号27
# - E4：ビット番号28
# A1をビット番号0, H8をビット番号63とする

# black_board = 1 << 27
# white_board = 1 << 28
# shifted = black_board << 1

# print(f"{black_board:b}")
# print(f"{white_board:b}")
# print(f"{shifted:b}")
# print(f"{shifted & white_board:b}")

"""ハンズオン 2：ビットシフトの問題点
"""
# black_board = 1 << 31 # H4
# shifted = black_board << 1 # A5 
# H4の右側のマスにはマスは存在しない → 実際の8*8の盤面上の位置関係は無視されている


"""ハンズオン 3：マスクを作ってみる
"""
# H_FILE = 0x8080808080808080 # 16進数 A1~A8に1ビットを立てる(0, 8, 16 ... 56)
# print(f"{H_FILE:b}") # 1000000010000000100000001000000010000000100000001000000010000000
# print(H_FILE.bit_length()) # 64
# print(H_FILE.bit_count()) # 8

# black_board = 1 << 31 # H4
# shifted = (black_board & ~H_FILE) << 1
# print(f"{shifted:b}") # 0
# print(shifted.bit_length()) # 0
# print(shifted.bit_count()) # 0

# print(f"{0x0101010101010101:b}") # 0
# print(0x0101010101010101.bit_length()) # 0
# print(0x0101010101010101.bit_count()) # 0

"""ハンズオン 4：8方向への移動
   上   : 8ビット右にシフト >> 8 
   下   : 8ビット左にシフト << 8 
   左   : 1ビット右にシフト >> 1  
   右   : 1ビット左にシフト << 1  
   左上 : 9ビット右にシフト >> 9  
   右上 : 7ビット右にシフト >> 7 
   左下 : 7ビット左にシフト << 7 
   右下 : 9ビット左にシフト << 9 
   
   D4（ビット番号27）にある黒石を、右上に1マス移動させたいときはどうすればいい？
   27 >> 7
"""
# black_board = 0x04000000 # 67,108,864
# bit = black_board >> 7 # 524,288
# print(bit)

"""ハンズオン 5：空きマスの判定
     A B C D E F G H
   1 . . . . . . . .
   2 . . . . . . . .
   3 . . . . . . . .
   4 . . ● ○ . . . .
   5 . . . . . . . .
   6 . . . . . . . .
   7 . . . . . . . .
   8 . . . . . . . .
   
   a : F4が空きマスであることを判定するには、どのビットボードを使ってAND演算すればよいでしょうか？
"""
# occupied = black_board | white_board
# empty = ~occupied & 0xFFFFFFFFFFFFFFFF

"""ハンズオン 6 合法手の判定
     A B C D E F G H
   1 . . . . . . . .
   2 . . . . . . . .
   3 . . . . . . . .
   4 . . . ● ○ ○ . .
   5 . . . . . . . .
   6 . . . . . . . .
   7 . . . . . . . .
   8 . . . . . . . .
   
   G4が合法手であることを判定するには、白石が連続している場合、どのような処理を繰り返せばよいと思いますか？
   D4 : ビット番号27
"""

def is_flippable(target : int, black_board : int, white_board : int) -> bool:
   occupied = black_board | white_board
   broad_mask = 0xFFFFFFFFFFFFFFFF # 18446744073709551615 2**0から2**63までの64ビットすべてが1だったときの数
   empty = ~occupied & broad_mask # 空きマスに1を立てた64ビットマスク

   # 白石が存在する	   : さらに左に進む
   # 黒石が存在する	   : 合法手と判定して終了
   # 空きマスが存在する  : 不合法手と判定して終了
   has_opponent_between = False
   is_legal_action = False

   while True:

      # g4を右に1ビットシフト
      target = target >> 1
      
      # シフト先が空きマスである
      if (target & empty) == target:
         break
      
      # シフト先が相手マスである
      if (target & white_board) == target:
         has_opponent_between = True
         continue
      
      # シフト先が自分のマスである
      if (target & black_board) == target:
         if has_opponent_between:
            # 相手マスを挟んでいる
            is_legal_action = True
         
         break
      
      raise ValueError("G4の値が不正です")
   
   return is_legal_action

# OKパターン
#   A B C D E F G H
# 1 . . . . . . . .
# 2 . . . . . . . .
# 3 . . . . . . . .
# 4 . . . ● ○ ○ . .
# 5 . . . . . . . .
# 6 . . . . . . . .
# 7 . . . . . . . .
# 8 . . . . . . . .

black_board = 2**27 # D4 (黒)
white_board = 2**28 + 2**29 # E4~F4 (白)
g4 = 2**30 # G4 (黒)
target = g4

start_time = time.perf_counter()
print(is_flippable(target, black_board, white_board))
print(f"経過時間: {time.perf_counter() - start_time}")

# Bugパターン
#   A B C D E F G H
# 1 . . . . . . . .
# 2 . . . . . . . .
# 3 . . . . . . . .
# 4 . . . ● ○ ○ ○ ○
# 5 . . . . . . . .
# 6 . . . . . . . .
# 7 . . . . . . . .
# 8 . . . . . . . .

black_board = 2**27 # D4 (黒)
white_board = 2**28 + 2**29 + 2**30 + 2**31 # E4~H4 (白)
g4 = 2**32 # A5 (黒)
target = g4

start_time = time.perf_counter()
print(is_flippable(target, black_board, white_board)) # 本来はA5に黒はおけないが、合法手と判定されてしまう
print(f"経過時間: {time.perf_counter() - start_time}")