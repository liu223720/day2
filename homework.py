# -*- coding: utf-8 -*-
"""
NumPy 作业：数组基础操作 & 金融数据分析实战
"""
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

OUTPUT = r"C:\Users\16628\AppData\Roaming\Tencent\Marvis\User\oAN1i2YwCzRChpWHtDmvyK6jMziU\workspace\conv_19f416ce39f_73862f5c432f\output"

print("=" * 60)
print("作业1：NumPy数组基础操作")
print("=" * 60)

# ─── 1. 创建不同维度的数组 ───
print("\n【1. 创建不同维度的数组】\n")

# 1D 数组
arr_1d = np.array([10, 20, 30, 40, 50])
print(f"1D 数组: {arr_1d}")
print(f"  形状: {arr_1d.shape}, 维数: {arr_1d.ndim}")

# 2D 数组
arr_2d = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print(f"\n2D 数组:\n{arr_2d}")
print(f"  形状: {arr_2d.shape}, 维数: {arr_2d.ndim}")

# 3D 数组
arr_3d = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]], [[9, 10], [11, 12]]])
print(f"\n3D 数组:\n{arr_3d}")
print(f"  形状: {arr_3d.shape}, 维数: {arr_3d.ndim}")

# 特殊数组
zeros_arr = np.zeros((3, 4))
ones_arr = np.ones((2, 3))
eye_arr = np.eye(3)
arange_arr = np.arange(0, 20, 2)
linspace_arr = np.linspace(0, 1, 10)

print(f"\n全零数组 (3x4):\n{zeros_arr}")
print(f"\n全一数组 (2x3):\n{ones_arr}")
print(f"\n单位矩阵 (3x3):\n{eye_arr}")
print(f"\narange(0,20,2): {arange_arr}")
print(f"linspace(0,1,10): {linspace_arr}")

# ─── 2. 索引、切片、形状变换 ───
print("\n【2. 索引、切片、形状变换】\n")

a = np.arange(12).reshape(3, 4)
print(f"原始数组 (3x4):\n{a}")

# 索引
print(f"\n索引 a[1, 2] = {a[1, 2]}")
print(f"索引 a[0, :] (第一行) = {a[0, :]}")
print(f"索引 a[:, -1] (最后一列) = {a[:, -1]}")

# 切片
print(f"\n切片 a[0:2, 1:3]:\n{a[0:2, 1:3]}")
print(f"切片 a[::2, ::2]:\n{a[::2, ::2]}")

# 布尔索引
mask = a > 5
print(f"\n布尔索引 (a > 5): {a[mask]}")

# 花式索引
print(f"花式索引 a[[0,2], [1,3]]: {a[[0, 2], [1, 3]]}")

# 形状变换
print(f"\nreshape 为 (2,6):\n{a.reshape(2, 6)}")
print(f"ravel (展平): {a.ravel()}")
print(f"转置:\n{a.T}")
print(f"resize 为 (6,2):\n{np.resize(a, (6, 2))}")

# 拼接与分割
b = np.array([[100, 200], [300, 400], [500, 600]])
print(f"\n垂直拼接 (vstack) a 与 全1行:\n{np.vstack([a, np.ones((1, 4), dtype=int) * 99])}")
# hstack拼接
c = np.hstack([a, (np.arange(3).reshape(3, 1) + 100)])
print(f"\n水平拼接 (hstack):\n{c}")
print(f"水平分割 (hsplit 成2份):\n{np.hsplit(a, 2)}")

# ─── 3. 矩阵基本运算 ───
print("\n【3. 矩阵基本运算（加法、乘法、转置）】\n")

def matrix_add(A, B):
    """矩阵加法"""
    return A + B

def matrix_multiply(A, B):
    """矩阵乘法（点积）"""
    return np.dot(A, B)

def matrix_transpose(A):
    """矩阵转置"""
    return A.T

def elementwise_multiply(A, B):
    """逐元素乘法"""
    return A * B

M1 = np.array([[1, 2, 3], [4, 5, 6]])
M2 = np.array([[7, 8, 9], [10, 11, 12]])
M3 = np.array([[1, 2], [3, 4], [5, 6]])

print(f"矩阵 M1 (2x3):\n{M1}")
print(f"矩阵 M2 (2x3):\n{M2}")
print(f"矩阵 M3 (3x2):\n{M3}")

print(f"\nM1 + M2 (加法):\n{matrix_add(M1, M2)}")
print(f"\nM1 @ M3 (矩阵乘法 2x3 · 3x2 = 2x2):\n{matrix_multiply(M1, M3)}")
print(f"\nM1 转置:\n{matrix_transpose(M1)}")
print(f"\nM1 * M2 (逐元素乘法):\n{elementwise_multiply(M1, M2)}")

# ─── 4. 随机数据生成与统计分析 ───
print("\n【4. 随机数据生成与统计分析】\n")

np.random.seed(42)

# 生成正态分布数据，模拟考试成绩
scores = np.random.normal(loc=70, scale=15, size=1000).clip(0, 100)
scores = scores.astype(int)

print(f"数据量: {len(scores)}")
print(f"均值 (mean):           {np.mean(scores):.2f}")
print(f"中位数 (median):       {np.median(scores):.2f}")
print(f"标准差 (std):          {np.std(scores):.2f}")
print(f"方差 (var):            {np.var(scores):.2f}")
print(f"最小值 (min):          {np.min(scores)}")
print(f"最大值 (max):          {np.max(scores)}")
print(f"求和 (sum):            {np.sum(scores)}")
print(f"25% 分位数:            {np.percentile(scores, 25):.2f}")
print(f"50% 分位数:            {np.percentile(scores, 50):.2f}")
print(f"75% 分位数:            {np.percentile(scores, 75):.2f}")

# 多组数据的相关系数
group_a = np.random.normal(70, 10, 100)
group_b = group_a * 0.8 + np.random.normal(10, 5, 100)
corr_matrix = np.corrcoef(group_a, group_b)
print(f"\n两组数据的相关系数矩阵:\n{corr_matrix}")


print("\n" + "=" * 60)
print("作业2：金融数据分析实战")
print("=" * 60)

# ─── 1. 生成模拟股票价格数据 ───
np.random.seed(123)
days = 252  # 一年的交易日
initial_price = 100.0

# 使用几何布朗运动模拟股票价格
daily_returns = np.random.normal(0.0005, 0.015, days)  # 日均收益0.05%，日波动1.5%
price_path = initial_price * np.cumprod(1 + daily_returns)

# 生成第二只股票（与第一只有一定相关性）
daily_returns_2 = daily_returns * 0.7 + np.random.normal(0.0003, 0.012, days)
price_path_2 = 80.0 * np.cumprod(1 + daily_returns_2)

# 生成第三只股票
daily_returns_3 = daily_returns * 0.4 + np.random.normal(0.0008, 0.018, days)
price_path_3 = 50.0 * np.cumprod(1 + daily_returns_3)

print(f"\n股票A: 初始价格 ${initial_price}, 最终价格 ${price_path[-1]:.2f}")
print(f"股票B: 初始价格 $80.00, 最终价格 ${price_path_2[-1]:.2f}")
print(f"股票C: 初始价格 $50.00, 最终价格 ${price_path_3[-1]:.2f}")

# ─── 2. 计算收益率和波动率 ───
log_returns_1 = np.diff(np.log(price_path))       # 对数收益率
simple_returns_1 = np.diff(price_path) / price_path[:-1]  # 简单收益率

log_returns_2 = np.diff(np.log(price_path_2))
log_returns_3 = np.diff(np.log(price_path_3))

# 年化指标
annual_return_1 = np.mean(log_returns_1) * 252 * 100
annual_vol_1 = np.std(log_returns_1) * np.sqrt(252) * 100

annual_return_2 = np.mean(log_returns_2) * 252 * 100
annual_vol_2 = np.std(log_returns_2) * np.sqrt(252) * 100

annual_return_3 = np.mean(log_returns_3) * 252 * 100
annual_vol_3 = np.std(log_returns_3) * np.sqrt(252) * 100

print(f"\n{'股票':>6} {'年化收益率(%)':>14} {'年化波动率(%)':>14} {'夏普比率':>10}")
print("-" * 48)
sharpe_1 = annual_return_1 / annual_vol_1 if annual_vol_1 != 0 else 0
sharpe_2 = annual_return_2 / annual_vol_2 if annual_vol_2 != 0 else 0
sharpe_3 = annual_return_3 / annual_vol_3 if annual_vol_3 != 0 else 0
print(f"{'股票A':>6} {annual_return_1:>14.2f} {annual_vol_1:>14.2f} {sharpe_1:>10.3f}")
print(f"{'股票B':>6} {annual_return_2:>14.2f} {annual_vol_2:>14.2f} {sharpe_2:>10.3f}")
print(f"{'股票C':>6} {annual_return_3:>14.2f} {annual_vol_3:>14.2f} {sharpe_3:>10.3f}")

# ─── 3. 移动平均线计算 ───
def moving_average(data, window):
    """计算移动平均线"""
    return np.convolve(data, np.ones(window) / window, mode='valid')

ma_20 = moving_average(price_path, 20)
ma_60 = moving_average(price_path, 60)

print(f"\n移动平均线 (股票A):")
print(f"  20日均线最新值: ${ma_20[-1]:.2f}")
print(f"  60日均线最新值: ${ma_60[-1]:.2f}")

# 金叉/死叉判断
if len(ma_20) >= 2 and len(ma_60) >= 2:
    if ma_20[-2] <= ma_60[-2] and ma_20[-1] > ma_60[-1]:
        print("  信号: 金叉 (20日线上穿60日线) ↑")
    elif ma_20[-2] >= ma_60[-2] and ma_20[-1] < ma_60[-1]:
        print("  信号: 死叉 (20日线下穿60日线) ↓")
    else:
        cross_status = "多头排列" if ma_20[-1] > ma_60[-1] else "空头排列"
        print(f"  当前: {cross_status}")

# ─── 4. 投资组合风险分析 ───
returns_matrix = np.column_stack([log_returns_1, log_returns_2, log_returns_3])

# 协方差矩阵
cov_matrix = np.cov(returns_matrix.T) * 252
print(f"\n年化协方差矩阵:\n{cov_matrix}")

# 相关系数矩阵
corr_matrix_stocks = np.corrcoef(returns_matrix.T)
print(f"\n相关系数矩阵:\n{corr_matrix_stocks}")

# 投资组合方差计算（等权重）
weights = np.array([1/3, 1/3, 1/3])
portfolio_variance = weights @ cov_matrix @ weights
portfolio_vol = np.sqrt(portfolio_variance)
print(f"\n等权重投资组合:")
print(f"  权重: {weights}")
print(f"  年化组合方差: {portfolio_variance:.6f}")
print(f"  年化组合波动率: {portfolio_vol*100:.2f}%")

# 不同权重组合的风险收益
print(f"\n不同权重下的组合表现:")
combinations = [
    ([0.5, 0.3, 0.2], "保守"),
    ([1/3, 1/3, 1/3], "均衡"),
    ([0.1, 0.3, 0.6], "激进"),
]
for w, label in combinations:
    w = np.array(w)
    port_ret = np.sum(w * np.array([annual_return_1/100, annual_return_2/100, annual_return_3/100]))
    port_vol = np.sqrt(w @ cov_matrix @ w)
    print(f"  {label} ({w}): 年化收益={port_ret*100:.2f}%, 年化波动率={port_vol*100:.2f}%")

# ─── 5. 可视化 ───
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("金融数据分析实战 - 可视化结果", fontsize=16, fontweight='bold')

# 图1：股票价格走势 + 移动平均线
ax1 = axes[0, 0]
ax1.plot(price_path, linewidth=0.8, alpha=0.7, label='股票A', color='#2c3e50')
ax1.plot(range(19, 252), ma_20, linewidth=1.2, label='20日均线', color='#e74c3c')
ax1.plot(range(59, 252), ma_60, linewidth=1.2, label='60日均线', color='#2980b9')
ax1.set_title('股票A 价格走势与移动平均线')
ax1.set_xlabel('交易日')
ax1.set_ylabel('价格 ($)')
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)

# 图2：三只股票走势对比
ax2 = axes[0, 1]
ax2.plot(price_path, label='股票A', linewidth=0.8)
ax2.plot(price_path_2, label='股票B', linewidth=0.8)
ax2.plot(price_path_3, label='股票C', linewidth=0.8)
ax2.set_title('三只股票价格走势对比')
ax2.set_xlabel('交易日')
ax2.set_ylabel('价格 ($)')
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

# 图3：日收益率分布直方图
ax3 = axes[1, 0]
ax3.hist(log_returns_1 * 100, bins=50, alpha=0.6, color='#3498db', edgecolor='white', label='股票A')
ax3.axvline(x=np.mean(log_returns_1) * 100, color='#e74c3c', linestyle='--', linewidth=1.5, label=f'均值={np.mean(log_returns_1)*100:.3f}%')
ax3.set_title('股票A 日对数收益率分布')
ax3.set_xlabel('日收益率 (%)')
ax3.set_ylabel('频数')
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)

# 图4：投资组合风险-收益散点（模拟多种权重）
ax4 = axes[1, 1]
np.random.seed(0)
n_portfolios = 1000
sim_returns = []
sim_vols = []
for _ in range(n_portfolios):
    w = np.random.dirichlet(np.ones(3))
    ret = np.sum(w * np.array([annual_return_1/100, annual_return_2/100, annual_return_3/100]))
    vol = np.sqrt(w @ cov_matrix @ w)
    sim_returns.append(ret * 100)
    sim_vols.append(vol * 100)

sc = ax4.scatter(sim_vols, sim_returns, c=np.array(sim_returns)/np.array(sim_vols),
                 cmap='viridis', alpha=0.6, s=8)
ax4.set_title('投资组合风险-收益散点图 (1000种权重)')
ax4.set_xlabel('年化波动率 (%)')
ax4.set_ylabel('年化收益率 (%)')
plt.colorbar(sc, ax=ax4, label='夏普比率')

plt.tight_layout()
chart_path = OUTPUT + r"\financial_analysis.png"
plt.savefig(chart_path, dpi=150, bbox_inches='tight')
plt.close()
print(f"\n图表已保存至: {chart_path}")

print("\n" + "=" * 60)
print("所有作业完成！")
print("=" * 60)
