import pstats

before_stats = pstats.Stats("performance/before_is_flippable.prof")

print(f"総実行時間: {before_stats.total_tt:.4f} 秒")
