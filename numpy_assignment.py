"""
NumPy 高级应用与金融数据分析实战 — 完整作业
"""

import numpy as np
import time

# ============================================================
# 练习 1：矩阵运算与性能优化
# ============================================================
print("=" * 60)
print("练习 1：矩阵运算与性能优化")
print("=" * 60)

# ----------------------------
# 1.1 矩阵乘法优化
# ----------------------------
print("\n--- 1.1 矩阵乘法优化 ---")
A = np.random.randn(1000, 2000)
B = np.random.randn(2000, 3000)

def measure(func, name, n=5):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        func(A, B)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    avg = np.mean(times)
    print(f"  {name:20s}: {avg:.4f} 秒 (avg of {n} runs)")
    return avg

print("  生成 A(1000,2000) × B(2000,3000)，各方法运行 5 次取均值：")
t_dot    = measure(lambda a, b: np.dot(a, b),       "np.dot(A, B)")
t_at     = measure(lambda a, b: a @ b,              "A @ B")
t_matmul = measure(lambda a, b: np.matmul(a, b),    "np.matmul(A, B)")

print("\n  分析：三者底层均调用 BLAS 矩阵乘法，性能几乎一致。")
print("  @ 是 Python 3.5+ 的语法糖，等价于 np.matmul。np.dot 对高维行为略有差异但二维矩阵结果相同。")

# ----------------------------
# 1.2 内存布局影响
# ----------------------------
print("\n--- 1.2 内存布局影响 ---")
size = (1000, 1000)

arr_c = np.random.randn(*size)                    # 默认 C-order
arr_f = np.array(arr_c, order='F')                # F-order

print(f"  C-order 数组 flags: C_CONTIGUOUS={arr_c.flags['C_CONTIGUOUS']}, "
      f"F_CONTIGUOUS={arr_c.flags['F_CONTIGUOUS']}")
print(f"  F-order 数组 flags: C_CONTIGUOUS={arr_f.flags['C_CONTIGUOUS']}, "
      f"F_CONTIGUOUS={arr_f.flags['F_CONTIGUOUS']}")

# 按行求和
def measure_rowsum(arr, name, n=20):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        arr.sum(axis=1)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    avg = np.mean(times)
    print(f"  {name:30s}: {avg*1000:.3f} ms (avg of {n} runs)")
    return avg

# 按列求和
def measure_colsum(arr, name, n=20):
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        arr.sum(axis=0)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    avg = np.mean(times)
    print(f"  {name:30s}: {avg*1000:.3f} ms (avg of {n} runs)")
    return avg

print("\n  按行求和 (axis=1)：")
measure_rowsum(arr_c, "C-order 按行求和")
measure_rowsum(arr_f, "F-order 按行求和")

print("\n  按列求和 (axis=0)：")
measure_colsum(arr_c, "C-order 按列求和")
measure_colsum(arr_f, "F-order 按列求和")

print("\n  分析：C-order 按行求和更快（内存连续访问），F-order 按列求和更快。")
print("  因为 CPU 缓存行按连续地址加载，跨步访问会导致更多 cache miss。")

# ----------------------------
# 1.3 避免临时内存分配
# ----------------------------
print("\n--- 1.3 避免临时内存分配 ---")
A_small = np.random.randn(500, 500)

# 普通方式：产生多个临时数组
t0 = time.perf_counter()
result_naive = A_small**2 + 2*A_small + 1
t1 = time.perf_counter()
print(f"  普通方式 (A**2 + 2*A + 1)    : {(t1-t0)*1000:.3f} ms")

# 使用 out 参数避免临时数组
t0 = time.perf_counter()
result = np.empty_like(A_small)
np.multiply(A_small, A_small, out=result)       # result = A²
temp = np.empty_like(A_small)
np.multiply(2, A_small, out=temp)               # temp = 2A
np.add(result, temp, out=result)                # result = A² + 2A
np.add(result, 1, out=result)                   # result = A² + 2A + 1
t1 = time.perf_counter()
print(f"  out 参数优化                  : {(t1-t0)*1000:.3f} ms")

print(f"  结果一致性检查: {np.allclose(result_naive, result)}")
print("\n  分析：使用 out 参数预分配内存，避免中间临时数组的分配与释放，")
print("  在大矩阵场景下可显著减少内存分配开销和 GC 压力。")

# ============================================================
# 练习 2：金融数据分析实战
# ============================================================
print("\n" + "=" * 60)
print("练习 2：金融数据分析实战")
print("=" * 60)

# ----------------------------
# 2.1 股票收益率计算
# ----------------------------
print("\n--- 2.1 股票对数收益率 ---")
prices = np.array([100, 102, 105, 103, 107], dtype=float)

# 向量化实现
returns = np.log(prices[1:] / prices[:-1])
print(f"  股价: {prices}")
print(f"  对数收益率: {returns}")
print(f"  验证 - 逐日: ", [f"{r:.6f}" for r in returns])

# ----------------------------
# 2.2 移动平均线
# ----------------------------
print("\n--- 2.2 移动平均线 ---")
np.random.seed(42)
prices_100 = 100 + np.cumsum(np.random.randn(100))  # 随机游走股价

# 使用 np.convolve 计算 MA
def moving_average(data, window):
    return np.convolve(data, np.ones(window)/window, mode='valid')

ma5  = moving_average(prices_100, 5)
ma20 = moving_average(prices_100, 20)

print(f"  股价序列前 10: {np.round(prices_100[:10], 2)}")
print(f"  5日 MA 前 6:   {np.round(ma5[:6], 2)}")
print(f"  20日 MA 前 6:  {np.round(ma20[:6], 2)}")
print(f"  MA5 长度: {len(ma5)}, MA20 长度: {len(ma20)}")

# ----------------------------
# 2.3 风险分析
# ----------------------------
print("\n--- 2.3 风险分析 ---")
np.random.seed(123)
returns_2d = np.random.randn(1000, 252) * 0.02  # 1000 支股票, 252 个交易日

# 年化波动率
annual_vol = np.std(returns_2d, axis=1) * np.sqrt(252)
print(f"  年化波动率统计: "
      f"mean={annual_vol.mean():.4f}, "
      f"min={annual_vol.min():.4f}, "
      f"max={annual_vol.max():.4f}")

# 相关系数矩阵
corr_matrix = np.corrcoef(returns_2d)
print(f"  相关系数矩阵形状: {corr_matrix.shape}")
print(f"  相关系数矩阵前 5×5:\n{np.round(corr_matrix[:5, :5], 3)}")

# ============================================================
# 扩展思考
# ============================================================
print("\n" + "=" * 60)
print("扩展思考")
print("=" * 60)

print("""
1. 蒙特卡罗模拟股票价格
   使用几何布朗运动模型：S_t = S_0 * exp((μ - σ²/2)*t + σ*√t*Z)
   其中 Z ~ N(0,1)。NumPy 可一次性生成所有随机路径：
   - np.random.randn(n_paths, n_steps) 生成标准正态样本
   - 用 np.cumsum 沿时间轴累积收益率
   - 最后 np.exp 得到价格路径
   完全向量化，无需循环。

2. order='F' 的使用场景
   - 当算法频繁按列访问/操作数据时，F-order（列优先）使内存访问连续，
     减少 cache miss，例如：
     - R 语言或 Fortran 互操作（它们默认列优先）
     - 逐列特征工程、逐列归一化
     - 某些线性代数库（LAPACK）对 F-order 更友好
   - 实际中，先用 C-order 处理，仅在必要时用 np.asfortranarray() 转换。
""")

print("\n作业完成。")
