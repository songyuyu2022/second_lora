import numpy as np
import time
# 从你的代码中直接导入算法函数
from controller import _nsga2_select


def benchmark_nsga():
    # 模拟 16 个专家，每个专家有 3 个优化目标 (Latency, Cost, ColdStart)
    num_experts = 16
    num_objectives = 3

    # 构造随机测试数据
    np.random.seed(42)
    test_objs = np.random.rand(num_experts, num_objectives)

    print(f">>> Starting NSGA-II Overhead Benchmark ({num_experts} experts)...")

    # 预热一下 CPU
    for _ in range(10):
        _nsga2_select(test_objs, k=4)

    # 正式测试跑 1000 次取平均值
    latencies = []
    iterations = 1000

    for _ in range(iterations):
        start = time.perf_counter()
        _nsga2_select(test_objs, k=4)
        latencies.append((time.perf_counter() - start) * 1000.0)  # 转为毫秒

    avg_ms = sum(latencies) / iterations
    p99_ms = np.percentile(latencies, 99)

    print("\n" + "=" * 40)
    print(f"NSGA-II ALGORITHM OVERHEAD RESULTS:")
    print(f"  - Average Latency: {avg_ms:.4f} ms")
    print(f"  - P99 Latency:     {p99_ms:.4f} ms")
    print(f"  - Scale:           {num_experts} candidates, {num_objectives} objectives")
    print("=" * 40)
    print(f"Note: This is the pure CPU execution time of the algorithm.")


if __name__ == "__main__":
    benchmark_nsga()