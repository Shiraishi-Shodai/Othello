import pstats

before_stats = pstats.Stats("performance/before_is_flippable_235sec.prof")
after308_stats = pstats.Stats("performance/after_is_flippable_308sec.prof")
after_stats = pstats.Stats("performance/after_is_flippable.prof")

print(f"総実行時間: {before_stats.total_tt:.4f} 秒")
print(f"総実行時間: {after308_stats.total_tt:.4f} 秒")
print(f"総実行時間: {after_stats.total_tt:.4f} 秒")