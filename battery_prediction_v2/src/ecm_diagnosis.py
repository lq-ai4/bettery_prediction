"""
ECM数据诊断
===========

检查ECM参数的质量和与容量的关系
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，避免GUI依赖
import matplotlib.pyplot as plt
import os

PROJECT_DIR    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_DIR       = os.path.join(PROJECT_DIR, "data")
OUTPUT_DIR     = os.path.join(PROJECT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAIN_CSV      = os.path.join(DATA_DIR, "train.csv")
TEST_CSV       = os.path.join(DATA_DIR, "test.csv")
ECM_PARAMS_CSV = os.path.join(DATA_DIR, "DensoData_EIS_parameters.csv")


def main():
    print("=" * 60)
    print("ECM数据诊断")
    print("=" * 60)

    # 1. 加载数据
    print("\n1. 加载数据")
    print("-" * 40)

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)
    eis_data = pd.concat([train_df, test_df], ignore_index=True)

    ecm_params = pd.read_csv(ECM_PARAMS_CSV)

    print(f"   EIS数据: {eis_data.shape}")
    print(f"   ECM参数: {ecm_params.shape}")

    # 2. 检查ECM参数统计
    print("\n2. ECM参数统计")
    print("-" * 40)
    print(ecm_params.describe())

    # 3. 检查异常值
    print("\n3. 检查异常值")
    print("-" * 40)

    for col in ecm_params.columns:
        data = ecm_params[col]
        n_inf = np.sum(~np.isfinite(data))
        n_zero = np.sum(data == 0)
        n_negative = np.sum(data < 0)
        n_extreme = np.sum(np.abs(data) > 1e10)

        print(f"   {col:10s}: inf/nan={n_inf}, zero={n_zero}, negative={n_negative}, extreme={n_extreme}")

    # 4. 容量数据
    print("\n4. 容量数据")
    print("-" * 40)

    y = eis_data.iloc[:, 0].values
    print(f"   样本数: {len(y)}")
    print(f"   范围: {y.min():.4f} - {y.max():.4f}")
    print(f"   均值: {y.mean():.4f}")
    print(f"   标准差: {y.std():.4f}")

    # 5. 前402个样本的容量
    print("\n5. 对齐检查 (前402个样本)")
    print("-" * 40)

    y_aligned = y[:len(ecm_params)]
    print(f"   对齐后样本数: {len(y_aligned)}")
    print(f"   容量范围: {y_aligned.min():.4f} - {y_aligned.max():.4f}")
    print(f"   容量均值: {y_aligned.mean():.4f}")

    # 6. 相关性分析
    print("\n6. ECM参数与容量的相关性")
    print("-" * 40)

    correlations = []
    for col in ecm_params.columns:
        x = ecm_params[col].values
        valid = np.isfinite(x) & np.isfinite(y_aligned)
        if np.sum(valid) > 10:
            corr = np.corrcoef(x[valid], y_aligned[valid])[0, 1]
            correlations.append((col, corr))
            print(f"   {col:10s}: r = {corr:+.4f}")

    # 7. 可视化
    print("\n7. 生成可视化...")

    fig, axes = plt.subplots(3, 3, figsize=(12, 10))

    for i, col in enumerate(ecm_params.columns):
        ax = axes[i // 3, i % 3]
        x = ecm_params[col].values
        valid = np.isfinite(x) & np.isfinite(y_aligned)

        ax.scatter(x[valid], y_aligned[valid], alpha=0.5, s=10)
        ax.set_xlabel(col)
        ax.set_ylabel('Capacity')

        # 计算相关性
        if np.sum(valid) > 10:
            corr = np.corrcoef(x[valid], y_aligned[valid])[0, 1]
            ax.set_title(f'{col}\nr = {corr:.3f}')

    plt.tight_layout()
    save_path = os.path.join(OUTPUT_DIR, 'ecm_diagnosis.png')
    plt.savefig(save_path, dpi=150)
    print(f"   保存: {save_path}")
    plt.show()

    # 8. 检查ECM拟合质量
    print("\n8. ECM拟合质量检查")
    print("-" * 40)

    # R1, R2 应该是正数且在合理范围内
    R0 = ecm_params['R0'].values
    R1 = ecm_params['R1'].values
    R2 = ecm_params['R2'].values

    print(f"   R0: min={R0.min():.2e}, max={R0.max():.2e}, mean={R0.mean():.2e}")
    print(f"   R1: min={R1.min():.2e}, max={R1.max():.2e}, mean={R1.mean():.2e}")
    print(f"   R2: min={R2.min():.2e}, max={R2.max():.2e}, mean={R2.mean():.2e}")

    # 检查R1接近0的样本数（可能是拟合失败）
    n_r1_small = np.sum(R1 < 1e-10)
    n_r2_small = np.sum(R2 < 1e-10)
    print(f"\n   R1 接近0的样本: {n_r1_small} ({100 * n_r1_small / len(R1):.1f}%)")
    print(f"   R2 接近0的样本: {n_r2_small} ({100 * n_r2_small / len(R2):.1f}%)")

    if n_r1_small > len(R1) * 0.1:
        print("\n   ⚠ 警告: 大量R1接近0，ECM拟合可能有问题!")

    # 9. 建议
    print("\n" + "=" * 60)
    print("诊断结论")
    print("=" * 60)

    max_corr = max([abs(c[1]) for c in correlations])

    if max_corr < 0.3:
        print("""
   ❌ ECM参数与容量相关性很弱 (max |r| < 0.3)

   可能原因:
   1. ECM拟合质量差 - 参数未能准确捕捉电池状态
   2. 数据对齐问题 - ECM参数可能不对应这些容量值
   3. ECM模型选择问题 - 当前电路模型可能不适合此数据

   建议:
   1. 检查原始notebook中ECM拟合的残差
   2. 确认ECM参数和EIS数据的对应关系
   3. 考虑使用原始EIS特征（已证明效果好）
        """)
    else:
        print(f"   ✓ ECM参数与容量有一定相关性 (max |r| = {max_corr:.3f})")


def run_diagnosis():
    """Entry point for main.py orchestration."""
    main()


if __name__ == "__main__":
    main()
