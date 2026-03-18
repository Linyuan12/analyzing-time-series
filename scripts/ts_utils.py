#!/usr/bin/env python3
"""
时间序列工具

用于时间序列诊断分析的共享函数。
由 diagnose.py 和 visualize.py 使用。
"""

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.tsa.stattools import acf, adfuller, kpss


def load_data(filepath, date_col=None, value_col=None):
    """
    从 CSV 加载并准备时间序列数据。
    
    参数
    ----------
    filepath : str
        CSV 文件路径
    date_col : str, optional
        日期列名（为 None 时自动检测）
    value_col : str, optional
        数值列名（为 None 时自动检测）
    
    返回
    -------
    series : pd.Series
        具有 datetime 索引的时间序列
    date_col : str
        检测/使用的日期列名
    value_col : str
        检测/使用的数值列名
    """
    df = pd.read_csv(filepath)
    
    # 自动检测日期列
    if date_col is None:
        date_cols = df.select_dtypes(include=['object', 'datetime']).columns
        if len(date_cols) == 0:
            raise ValueError("未找到日期列。请使用 --date-col 指定")
        date_col = date_cols[0]
    
    # 自动检测数值列
    if value_col is None:
        value_cols = df.select_dtypes(include=[np.number]).columns
        if len(value_cols) == 0:
            raise ValueError("未找到数值列。请使用 --value-col 指定")
        value_col = value_cols[0]
    
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    series = df[value_col].dropna()
    
    if len(series) < 10:
        raise ValueError(f"观测值过少 ({len(series)})。至少需要 10 个。")
    
    return series, date_col, value_col


def detect_frequency(series):
    """
    检测时间序列的频率。
    
    参数
    ----------
    series : pd.Series
        具有 datetime 索引的时间序列
    
    返回
    -------
    str
        频率标签：'hourly', 'daily', 'weekly', 'monthly', 'quarterly', 'yearly' 或 'unknown'
    """
    if len(series) < 2:
        return "unknown"
    
    diffs = pd.Series(series.index).diff().dropna()
    if len(diffs) == 0:
        return "unknown"
    
    median_diff = diffs.median()
    
    if median_diff <= pd.Timedelta(hours=2):
        return "hourly"
    elif median_diff <= pd.Timedelta(days=1.5):
        return "daily"
    elif median_diff <= pd.Timedelta(days=8):
        return "weekly"
    elif median_diff <= pd.Timedelta(days=35):
        return "monthly"
    elif median_diff <= pd.Timedelta(days=100):
        return "quarterly"
    else:
        return "yearly"


def test_stationarity(series):
    """
    运行 ADF 和 KPSS 检验平稳性，并验证差分。
    
    使用两个检验增强鲁棒性：
    - ADF：原假设 = 非平稳（p <= 0.05 时拒绝）
    - KPSS：原假设 = 平稳（p <= 0.05 时拒绝）
    
    参数
    ----------
    series : pd.Series
        待检验的时间序列
    
    返回
    -------
    dict
        检验结果，包括：
        - adf_statistic, adf_p_value, adf_stationary
        - kpss_statistic, kpss_p_value, kpss_stationary
        - differencing_needed（0、1 或 2）
        - differencing_verified（bool）
        - series_used_for_acf（'original', 'differenced_d1', 'differenced_d2'）
    """
    clean_series = series.dropna()
    
    # ADF 检验
    adf_result = adfuller(clean_series, autolag='AIC')
    adf_stationary = adf_result[1] <= 0.05
    
    # KPSS 检验
    try:
        kpss_result = kpss(clean_series, regression='c', nlags='auto')
        kpss_stationary = kpss_result[1] > 0.05
        kpss_stat = round(float(kpss_result[0]), 4)
        kpss_p = round(float(kpss_result[1]), 4)
    except Exception:
        kpss_stationary = None
        kpss_stat = None
        kpss_p = None
    
    # 确定所需差分阶数并验证
    if adf_stationary:
        d = 0
        series_for_acf = "original"
        verified = True
    else:
        # 尝试一阶差分
        diff1 = series.diff().dropna()
        adf_diff1 = adfuller(diff1, autolag='AIC')
        
        if adf_diff1[1] <= 0.05:
            d = 1
            series_for_acf = "differenced_d1"
            verified = True
        else:
            # 尝试二阶差分并验证
            diff2 = diff1.diff().dropna()
            adf_diff2 = adfuller(diff2, autolag='AIC')
            d = 2
            series_for_acf = "differenced_d2"
            verified = adf_diff2[1] <= 0.05
    
    return {
        'adf_statistic': round(float(adf_result[0]), 4),
        'adf_p_value': round(float(adf_result[1]), 4),
        'adf_stationary': bool(adf_stationary),
        'kpss_statistic': kpss_stat,
        'kpss_p_value': kpss_p,
        'kpss_stationary': bool(kpss_stationary) if kpss_stationary is not None else None,
        'differencing_needed': int(d),
        'differencing_verified': bool(verified),
        'series_used_for_acf': series_for_acf
    }


def get_stationary_series(series, d):
    """
    返回序列的差分版本。
    
    参数
    ----------
    series : pd.Series
        原始时间序列
    d : int
        差分阶数（0、1 或 2）
    
    返回
    -------
    pd.Series
        差分后的序列
    """
    if d == 0:
        return series
    elif d == 1:
        return series.diff().dropna()
    else:
        return series.diff().diff().dropna()


def detect_seasonal_period(series, d=None, freq=None, max_period=None):
    """
    从平稳化序列的 ACF 检测季节周期。

    关键行为：
    - 使用 get_stationary_series(series, d) 进行正确的差分阶数处理
    - 使用频率感知的候选周期
    - 仅考虑正 ACF 峰值（负值不代表季节性）
    - 当附近有强峰值时，吸附到常见周期

    参数
    ----------
    series : pd.Series
        待分析的时间序列
    d : int or None
        差分阶数（0/1/2）。如为 None，通过 test_stationarity() 推断
    freq : str or None
        频率标签：'hourly', 'daily', 'weekly', 'monthly',
        'quarterly', 'yearly' 或 'unknown'。如为 None，自动检测。
    max_period : int, optional
        搜索的最大周期（默认：min(365, n/3)）

    返回
    -------
    int or None
        检测到的季节周期，如未找到可靠季节性则返回 None
    """
    clean_series = series.dropna()
    n = len(clean_series)
    if n < 12:
        return None

    # 如未提供，推断差分阶数
    if d is None:
        stat = test_stationarity(clean_series)
        d = stat.get("differencing_needed", 0)

    # 使用正确的差分阶数进行平稳化
    s = get_stationary_series(clean_series, d).dropna()
    n_s = len(s)
    if n_s < 12:
        return None

    # 如未提供，推断频率
    if freq is None:
        freq = detect_frequency(clean_series)

    # 基于平稳化长度的默认 max_period
    if max_period is None:
        max_period = min(365, n_s // 3)
    if max_period < 4:
        return None

    # 频率感知的常见候选
    candidates_by_freq = {
        "hourly":    [24, 168],              # 日周期、周周期
        "daily":     [5, 7, 30, 365],        # 工作周、周、月、年
        "weekly":    [52],                   # 年
        "monthly":   [12],                   # 年
        "quarterly": [4],                    # 年
        "yearly":    [],                     # 通常无
        "unknown":   [4, 5, 7, 12, 24, 30, 52, 60, 90, 168, 365],
    }
    common_periods = candidates_by_freq.get(freq, candidates_by_freq["unknown"])

    acf_vals = acf(s, nlags=max_period, fft=True)

    # 白噪声下 ACF 的 95% 置信边界
    conf = 1.96 / np.sqrt(n_s)

    # 要求更强的峰值以避免弱但显著的错误检测
    # 下限 0.15 防止 n 很大时的假阳性
    strong_threshold = max(conf * 2.0, 0.15)

    # 查找显著的局部最大值（正值）
    # 只有正峰值表示季节相关性
    peaks = []
    start_lag = 3
    for i in range(start_lag, len(acf_vals) - 1):
        v = acf_vals[i]
        if v <= 0:
            continue
        is_peak = v > acf_vals[i - 1] and v > acf_vals[i + 1]
        is_significant = v > conf
        if is_peak and is_significant:
            peaks.append((i, v))

    if not peaks:
        return None

    # 如果强峰值在±1 滞后内，吸附到常见周期
    for period in common_periods:
        if period < start_lag or period > max_period:
            continue
        best_near = None
        for lag, v in peaks:
            if abs(lag - period) <= 1 and v >= strong_threshold:
                if best_near is None or v > best_near[1]:
                    best_near = (lag, v)
        if best_near is not None:
            return int(period)

    # 否则返回最强峰值（如果足够强）
    best_lag, best_v = max(peaks, key=lambda x: x[1])
    if best_v < strong_threshold:
        return None

    return int(best_lag)


def check_transform_recommendation(series):
    """
    使用 Box-Cox 分析检查是否需要方差稳定转换。
    
    分析最优 Box-Cox lambda：
    - λ ≈ 0：推荐对数转换
    - λ ≈ 0.5：推荐平方根转换
    - λ ≈ 1：无需转换
    
    参数
    ----------
    series : pd.Series
        待分析的时间序列
    
    返回
    -------
    dict
        转换建议，包括：
        - variance_stable（bool）
        - recommendation（'none', 'log', 'sqrt', 'boxcox'）
        - boxcox_lambda（float or None）
        - note（str，如适用）
    """
    clean_series = series.dropna()
    
    # 检查正值（Box-Cox 必需）
    min_val = clean_series.min()
    
    if min_val <= 0:
        # 无法使用 Box-Cox，回退到方差比启发式
        return _check_variance_heuristic(clean_series, min_val)
    
    try:
        from scipy.stats import boxcox_normmax
        
        # 寻找最优 lambda
        lambda_opt = boxcox_normmax(clean_series, method='mle')
        lambda_opt = round(float(lambda_opt), 4)

        if abs(lambda_opt) < 0.1:
            # λ ≈ 0 建议对数转换
            return {
                'variance_stable': False,
                'recommendation': 'log',
                'boxcox_lambda': lambda_opt,
                'note': 'Box-Cox λ ≈ 0 建议对数转换'
            }
        elif abs(lambda_opt - 0.5) < 0.15:
            # λ ≈ 0.5 建议平方根转换
            return {
                'variance_stable': False,
                'recommendation': 'sqrt',
                'boxcox_lambda': lambda_opt,
                'note': 'Box-Cox λ ≈ 0.5 建议平方根转换'
            }
        elif abs(lambda_opt - 1) < 0.2:
            # λ ≈ 1 表示无需转换
            return {
                'variance_stable': True,
                'recommendation': 'none',
                'boxcox_lambda': lambda_opt,
                'note': 'Box-Cox λ ≈ 1，无需转换'
            }
        else:
            # 其他 lambda 值
            return {
                'variance_stable': False,
                'recommendation': 'boxcox',
                'boxcox_lambda': lambda_opt,
                'note': f'建议 Box-Cox 转换，λ={lambda_opt}'
            }
    
    except Exception as e:
        return {
            'variance_stable': True,
            'recommendation': 'none',
            'boxcox_lambda': None,
            'note': f'Box-Cox 分析失败：{str(e)}'
        }


def _check_variance_heuristic(series, min_val):
    """
    当无法应用 Box-Cox 时的回退方差检查。
    使用分块间的均值 - 方差相关性。
    """
    n_chunks = min(10, len(series) // 10)
    
    if n_chunks < 3:
        return {
            'variance_stable': True,
            'recommendation': 'none',
            'boxcox_lambda': None,
            'note': '数据不足以进行方差分析'
        }
    
    chunk_size = len(series) // n_chunks
    means = []
    variances = []
    
    for i in range(n_chunks):
        chunk = series.iloc[i * chunk_size:(i + 1) * chunk_size]
        means.append(chunk.mean())
        variances.append(chunk.var())
    
    corr, p_value = stats.pearsonr(means, variances)
    
    if corr > 0.5 and p_value < 0.1:
        if min_val <= 0:
            return {
                'variance_stable': False,
                'recommendation': 'shift_then_log',
                'boxcox_lambda': None,
                'mean_var_correlation': round(float(corr), 4),
                'note': f'数据包含非正值（min={min_val:.2f}）。对数转换前需平移。'
            }
        else:
            return {
                'variance_stable': False,
                'recommendation': 'log',
                'boxcox_lambda': None,
                'mean_var_correlation': round(float(corr), 4)
            }
    
    return {
        'variance_stable': True,
        'recommendation': 'none',
        'boxcox_lambda': None,
        'mean_var_correlation': round(float(corr), 4)
    }
