import pstats

stats = pstats.Stats("performance/profile_cpu.prof")
stats.strip_dirs()
stats.sort_stats("cumulative")
stats.print_stats(30)