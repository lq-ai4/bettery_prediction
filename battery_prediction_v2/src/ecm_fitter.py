"""
高质量ECM拟合器
================

从原始EIS数据重新拟合ECM参数，确保拟合质量

改进点：
1. 多组初始值尝试，选择最优
2. 拟合质量评估和筛选
3. 自动跳过低质量拟合
4. 支持多种ECM电路模型

ECM电路: L0-R0-p(R1,C1)-p(R2,C2)-Wo2-C3

依赖: pip install impedance
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # 使用非交互式后端，避免GUI依赖
import matplotlib.pyplot as plt
import os
import warnings
from tqdm import tqdm

warnings.filterwarnings('ignore')

# 检查 impedance 库
try:
    from impedance import preprocessing
    from impedance.models.circuits import CustomCircuit

    IMPEDANCE_AVAILABLE = True
except ImportError:
    IMPEDANCE_AVAILABLE = False
    print("⚠ 请安装 impedance 库: pip install impedance")

# ============================================================================
# 配置
# ============================================================================

PROJECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
DATA_DIR    = os.path.join(PROJECT_DIR, "data")
OUTPUT_DIR  = os.path.join(PROJECT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

TRAIN_CSV  = os.path.join(DATA_DIR, "train.csv")
TEST_CSV   = os.path.join(DATA_DIR, "test.csv")
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "ecm_parameters_high_quality.csv")

# ECM电路定义
CIRCUIT_DEF = 'L0-R0-p(R1,C1)-p(R2,C2)-Wo2-C3'

# 多组初始值（提高拟合成功率）
INITIAL_GUESSES = [
    # 原始初始值
    [1e-7, 1e-3, 1e-3, 10, 1e-3, 1, 1e-2, 1e4, 1e5],
    # 更小的电阻
    [1e-7, 5e-4, 5e-4, 10, 5e-4, 1, 1e-2, 1e4, 1e5],
    # 更大的电阻
    [1e-7, 2e-3, 2e-3, 10, 2e-3, 1, 1e-2, 1e4, 1e5],
    # 不同的电容
    [1e-7, 1e-3, 1e-3, 1, 1e-3, 10, 1e-2, 1e4, 1e5],
    # 更小的Warburg
    [1e-7, 1e-3, 1e-3, 10, 1e-3, 1, 5e-3, 5e3, 1e5],
]

# 参数名称
PARAM_NAMES = ['L0', 'R0', 'R1', 'C1', 'R2', 'C2', 'Wo2_0', 'Wo2_1', 'C3']

# 拟合质量阈值
MAX_RESIDUAL_PERCENT = 5.0  # 最大允许残差百分比


# ============================================================================
# ECM拟合类
# ============================================================================

class HighQualityECMFitter:
    """
    高质量ECM拟合器
    """

    def __init__(self, circuit_def=CIRCUIT_DEF, initial_guesses=INITIAL_GUESSES,
                 freq_max=3.5e4, freq_min=0.01):
        """
        参数:
        ------
        circuit_def : str
            ECM电路定义
        initial_guesses : list
            多组初始参数猜测
        freq_max : float
            最大频率截止
        freq_min : float
            最小频率截止
        """
        self.circuit_def = circuit_def
        self.initial_guesses = initial_guesses
        self.freq_max = freq_max
        self.freq_min = freq_min

    def fit_single(self, f, Z):
        """
        拟合单个EIS数据，尝试多组初始值

        返回最佳拟合结果
        """
        # 频率过滤
        mask = (f <= self.freq_max) & (f >= self.freq_min)
        f_fit = f[mask]
        Z_fit = Z[mask]

        if len(f_fit) < 10:
            return None, float('inf'), "数据点太少"

        best_result = None
        best_residual = float('inf')
        best_error = None

        # 尝试每组初始值
        for init_guess in self.initial_guesses:
            try:
                circuit = CustomCircuit(self.circuit_def, initial_guess=init_guess)
                circuit.fit(f_fit, Z_fit)

                # 计算残差
                Z_pred = circuit.predict(f_fit)
                residual = self._calculate_residual(Z_fit, Z_pred)

                # 检查参数是否合理
                params = circuit.parameters_
                if self._check_params_valid(params):
                    if residual < best_residual:
                        best_residual = residual
                        best_result = {
                            'parameters': params,
                            'Z_pred': Z_pred,
                            'f_fit': f_fit,
                            'Z_fit': Z_fit,
                            'residual_percent': residual
                        }

            except Exception as e:
                best_error = str(e)
                continue

        if best_result is None:
            return None, float('inf'), best_error or "所有初始值都失败"

        return best_result, best_residual, None

    def _calculate_residual(self, Z_true, Z_pred):
        """计算残差百分比"""
        # 相对残差
        res_real = np.abs(Z_true.real - Z_pred.real) / (np.abs(Z_true) + 1e-10)
        res_imag = np.abs(Z_true.imag - Z_pred.imag) / (np.abs(Z_true) + 1e-10)

        # 平均残差百分比
        mean_residual = (np.mean(res_real) + np.mean(res_imag)) / 2 * 100
        return mean_residual

    def _check_params_valid(self, params):
        """检查参数是否在合理范围内"""
        # L0, R0, R1, C1, R2, C2, Wo2_0, Wo2_1, C3

        # 电阻应该为正且不能太小
        R0, R1, R2 = params[1], params[2], params[4]
        if R0 < 1e-6 or R1 < 1e-12 or R2 < 1e-12:
            return False

        # 电阻不能太大
        if R0 > 1 or R1 > 1 or R2 > 1:
            return False

        # 电容应该为正
        C1, C2, C3 = params[3], params[5], params[8]
        if C1 < 0 or C2 < 0 or C3 < 0:
            return False

        return True

    def fit_batch(self, eis_files_dir, max_files=None, progress=True):
        """
        批量拟合所有EIS文件

        参数:
        ------
        eis_files_dir : str
            EIS文件目录
        max_files : int
            最大处理文件数 (None表示全部)
        progress : bool
            是否显示进度条

        返回:
        ------
        results_df : pd.DataFrame
            拟合结果
        quality_stats : dict
            质量统计
        """
        # 获取文件列表
        files = [f for f in os.listdir(eis_files_dir) if f.endswith('.csv')]
        if max_files:
            files = files[:max_files]

        print(f"找到 {len(files)} 个EIS文件")

        results = []
        n_success = 0
        n_failed = 0
        n_low_quality = 0

        iterator = tqdm(files) if progress else files

        for filename in iterator:
            filepath = os.path.join(eis_files_dir, filename)

            try:
                # 读取EIS数据
                f, Z = preprocessing.readCSV(filepath)

                # 拟合
                result, residual, error = self.fit_single(f, Z)

                if result is not None:
                    # 检查质量
                    if residual <= MAX_RESIDUAL_PERCENT:
                        row = {'filename': filename}
                        for name, value in zip(PARAM_NAMES, result['parameters']):
                            row[name] = value
                        row['residual_percent'] = residual
                        row['quality'] = 'good'
                        results.append(row)
                        n_success += 1
                    else:
                        row = {'filename': filename}
                        for name, value in zip(PARAM_NAMES, result['parameters']):
                            row[name] = value
                        row['residual_percent'] = residual
                        row['quality'] = 'low'
                        results.append(row)
                        n_low_quality += 1
                else:
                    n_failed += 1

            except Exception as e:
                n_failed += 1
                continue

        # 转换为DataFrame
        results_df = pd.DataFrame(results)

        # 质量统计
        quality_stats = {
            'total': len(files),
            'success': n_success,
            'low_quality': n_low_quality,
            'failed': n_failed,
            'success_rate': n_success / len(files) * 100
        }

        return results_df, quality_stats


# ============================================================================
# 简化方法：从train.csv直接拟合
# ============================================================================

def fit_from_eis_features(train_csv, test_csv, output_csv):
    """
    从EIS特征数据直接构造阻抗并拟合

    注意：这种方法假设CSV中的特征是按频率排列的Zreal和Zimag
    """
    print("从EIS特征数据拟合ECM参数...")

    # 加载数据
    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)
    data = pd.concat([train_df, test_df], ignore_index=True)

    print(f"  数据形状: {data.shape}")

    # 提取容量
    y = data.iloc[:, 0].values

    # 提取EIS特征
    feature_cols = data.columns[1:].tolist()

    # 解析频率和阻抗
    # 假设列名格式: Zreal_xxxHz, Zimag_xxxHz
    zreal_cols = [c for c in feature_cols if 'Zreal' in c]
    zimag_cols = [c for c in feature_cols if 'Zimag' in c]

    print(f"  Zreal 列数: {len(zreal_cols)}")
    print(f"  Zimag 列数: {len(zimag_cols)}")

    if len(zreal_cols) != len(zimag_cols):
        print("  ⚠ Zreal和Zimag列数不匹配!")
        return None

    # 解析频率
    frequencies = []
    for col in zreal_cols:
        # 从列名提取频率，如 'Zreal_3.2e+04Hz' -> 32000
        freq_str = col.replace('Zreal_', '').replace('Hz', '')
        try:
            freq = float(freq_str)
            frequencies.append(freq)
        except:
            print(f"  无法解析频率: {col}")
            return None

    frequencies = np.array(frequencies)
    print(f"  频率范围: {frequencies.min():.2e} - {frequencies.max():.2e} Hz")

    # 拟合每个样本
    fitter = HighQualityECMFitter()
    results = []

    print(f"\n开始拟合 {len(data)} 个样本...")

    for i in tqdm(range(len(data))):
        # 构造复阻抗
        zreal = data[zreal_cols].iloc[i].values
        zimag = data[zimag_cols].iloc[i].values
        Z = zreal + 1j * zimag

        # 拟合
        result, residual, error = fitter.fit_single(frequencies, Z)

        row = {
            'sample_idx': i,
            'capacity': y[i]
        }

        if result is not None:
            for name, value in zip(PARAM_NAMES, result['parameters']):
                row[name] = value
            row['residual_percent'] = residual
            row['quality'] = 'good' if residual <= MAX_RESIDUAL_PERCENT else 'low'
        else:
            for name in PARAM_NAMES:
                row[name] = np.nan
            row['residual_percent'] = np.nan
            row['quality'] = 'failed'

        results.append(row)

    # 转换为DataFrame
    results_df = pd.DataFrame(results)

    # 统计
    n_good = (results_df['quality'] == 'good').sum()
    n_low = (results_df['quality'] == 'low').sum()
    n_failed = (results_df['quality'] == 'failed').sum()

    print(f"\n拟合完成!")
    print(f"  高质量: {n_good} ({100 * n_good / len(results_df):.1f}%)")
    print(f"  低质量: {n_low} ({100 * n_low / len(results_df):.1f}%)")
    print(f"  失败: {n_failed} ({100 * n_failed / len(results_df):.1f}%)")

    # 保存
    results_df.to_csv(output_csv, index=False)
    print(f"\n结果已保存: {output_csv}")

    return results_df


# ============================================================================
# 分析和可视化
# ============================================================================

def analyze_ecm_quality(results_df, y=None):
    """分析ECM拟合质量"""
    print("\n" + "=" * 60)
    print("ECM拟合质量分析")
    print("=" * 60)

    # 筛选高质量样本
    good_df = results_df[results_df['quality'] == 'good'].copy()
    print(f"\n高质量样本: {len(good_df)} / {len(results_df)}")

    if len(good_df) == 0:
        print("⚠ 没有高质量拟合!")
        return

    # 参数统计
    print("\n高质量样本的ECM参数统计:")
    print("-" * 40)
    for col in PARAM_NAMES:
        if col in good_df.columns:
            data = good_df[col].dropna()
            print(f"  {col:8s}: mean={data.mean():.2e}, std={data.std():.2e}")

    # 如果有容量数据，计算相关性
    if 'capacity' in good_df.columns:
        print("\nECM参数与容量的相关性 (高质量样本):")
        print("-" * 40)

        y_good = good_df['capacity'].values
        correlations = []

        for col in PARAM_NAMES:
            if col in good_df.columns:
                x = good_df[col].values
                valid = np.isfinite(x) & np.isfinite(y_good)
                if np.sum(valid) > 10:
                    corr = np.corrcoef(x[valid], y_good[valid])[0, 1]
                    correlations.append((col, corr))
                    print(f"  {col:8s}: r = {corr:+.4f}")

        # 找最大相关性
        if correlations:
            max_corr = max(correlations, key=lambda x: abs(x[1]))
            print(f"\n最强相关: {max_corr[0]} (r = {max_corr[1]:+.4f})")


def plot_ecm_results(results_df, save_path=None):
    """可视化拟合结果"""
    if save_path is None:
        save_path = os.path.join(OUTPUT_DIR, 'ecm_fitting_results.png')

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1. 残差分布
    ax = axes[0, 0]
    residuals = results_df['residual_percent'].dropna()
    ax.hist(residuals, bins=50, edgecolor='black', alpha=0.7)
    ax.axvline(x=MAX_RESIDUAL_PERCENT, color='r', linestyle='--',
               label=f'阈值 ({MAX_RESIDUAL_PERCENT}%)')
    ax.set_xlabel('残差百分比 (%)')
    ax.set_ylabel('频数')
    ax.set_title('拟合残差分布')
    ax.legend()

    # 2. 质量统计
    ax = axes[0, 1]
    quality_counts = results_df['quality'].value_counts()
    colors = {'good': 'green', 'low': 'orange', 'failed': 'red'}
    ax.bar(quality_counts.index, quality_counts.values,
           color=[colors.get(q, 'gray') for q in quality_counts.index])
    ax.set_ylabel('样本数')
    ax.set_title('拟合质量统计')

    # 3. R0分布 (高质量样本)
    ax = axes[1, 0]
    good_df = results_df[results_df['quality'] == 'good']
    if len(good_df) > 0 and 'R0' in good_df.columns:
        ax.hist(good_df['R0'] * 1000, bins=30, edgecolor='black', alpha=0.7)
        ax.set_xlabel('R0 (mΩ)')
        ax.set_ylabel('频数')
        ax.set_title('欧姆电阻分布 (高质量样本)')

    # 4. R1 vs R2 (高质量样本)
    ax = axes[1, 1]
    if len(good_df) > 0 and 'R1' in good_df.columns and 'R2' in good_df.columns:
        ax.scatter(good_df['R1'] * 1000, good_df['R2'] * 1000, alpha=0.5)
        ax.set_xlabel('R1 - SEI电阻 (mΩ)')
        ax.set_ylabel('R2 - 电荷转移电阻 (mΩ)')
        ax.set_title('R1 vs R2 (高质量样本)')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"\n图片已保存: {save_path}")
    plt.show()


# ============================================================================
# 主函数
# ============================================================================

def main():
    """主函数"""
    print("=" * 60)
    print("高质量ECM拟合器")
    print("=" * 60)

    if not IMPEDANCE_AVAILABLE:
        print("\n❌ 请先安装 impedance 库:")
        print("   pip install impedance")
        return None

    print(f"""
电路模型: {CIRCUIT_DEF}

参数说明:
  L0    - 电感 (连接线)
  R0    - 欧姆电阻 (电解液)
  R1,C1 - SEI层 (固态电解质界面)
  R2,C2 - 电荷转移 (电极界面)
  Wo    - Warburg扩散
  C3    - 低频电容

改进策略:
  1. 多组初始值尝试
  2. 残差质量筛选 (阈值: {MAX_RESIDUAL_PERCENT}%)
  3. 参数合理性检查
    """)

    # 从EIS特征数据拟合
    results_df = fit_from_eis_features(TRAIN_CSV, TEST_CSV, OUTPUT_CSV)

    if results_df is not None:
        # 分析质量
        analyze_ecm_quality(results_df)

        # 可视化
        plot_ecm_results(results_df)

        print("\n" + "=" * 60)
        print("完成!")
        print("=" * 60)
        print(f"""
下一步:
  1. 查看 {OUTPUT_CSV} 中的拟合结果
  2. 运行 ecm_capacity_predictor.py 使用新的ECM参数
  3. 比较预测效果
        """)

    return results_df


def run_ecm_fitting():
    """Entry point for main.py orchestration. Returns fitted results DataFrame."""
    return main()


if __name__ == "__main__":
    results = main()
