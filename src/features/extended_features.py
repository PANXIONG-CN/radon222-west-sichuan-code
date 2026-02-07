"""
扩展特征工程模块
实现多尺度比值特征、时间编码和PCA降维

参考: Zhu et al., 2024 - 离子比值和PCA特征对异常检测的增强效果
"""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from typing import List, Tuple, Dict, Optional


def add_time_features(df: pd.DataFrame, date_column: str = 'date') -> pd.DataFrame:
    """
    添加时间编码特征

    论文关键发现: 时间特征显著提升异常检测性能

    Args:
        df: 输入数据框
        date_column: 日期列名

    Returns:
        添加时间特征后的数据框
    """
    df = df.copy()
    df[date_column] = pd.to_datetime(df[date_column])

    # 基本时间特征
    df['year'] = df[date_column].dt.year
    df['month'] = df[date_column].dt.month
    df['day_of_year'] = df[date_column].dt.dayofyear

    # 周期性时间特征（正弦/余弦编码，避免12月和1月的不连续性）
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_year'] / 365)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_year'] / 365)

    return df


def add_ratio_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    添加多尺度比值特征

    类比论文中的离子比值，使用不同时间窗口的统计量比值
    这种比值特征可以捕捉时序动态变化

    Args:
        df: 输入数据框，需包含多尺度统计特征

    Returns:
        添加比值特征后的数据框
    """
    df = df.copy()

    # 均值比值（短期/长期）
    if 'mean_7d' in df.columns and 'mean_15d' in df.columns:
        df['mean_7d_15d_ratio'] = _safe_divide(df['mean_7d'], df['mean_15d'])

    if 'mean_15d' in df.columns and 'mean_30d' in df.columns:
        df['mean_15d_30d_ratio'] = _safe_divide(df['mean_15d'], df['mean_30d'])

    if 'mean_30d' in df.columns and 'mean_60d' in df.columns:
        df['mean_30d_60d_ratio'] = _safe_divide(df['mean_30d'], df['mean_60d'])

    if 'mean_60d' in df.columns and 'mean_90d' in df.columns:
        df['mean_60d_90d_ratio'] = _safe_divide(df['mean_60d'], df['mean_90d'])

    # 标准差比值（波动性变化）
    if 'std_7d' in df.columns and 'std_15d' in df.columns:
        df['std_7d_15d_ratio'] = _safe_divide(df['std_7d'], df['std_15d'])

    if 'std_15d' in df.columns and 'std_30d' in df.columns:
        df['std_15d_30d_ratio'] = _safe_divide(df['std_15d'], df['std_30d'])

    if 'std_30d' in df.columns and 'std_60d' in df.columns:
        df['std_30d_60d_ratio'] = _safe_divide(df['std_30d'], df['std_60d'])

    # Hurst指数比值（趋势性变化）
    if 'hurst_30d' in df.columns and 'hurst_60d' in df.columns:
        df['hurst_30d_60d_ratio'] = _safe_divide(df['hurst_30d'], df['hurst_60d'])

    if 'hurst_60d' in df.columns and 'hurst_90d' in df.columns:
        df['hurst_60d_90d_ratio'] = _safe_divide(df['hurst_60d'], df['hurst_90d'])

    # 残差与原值比值
    if 'residual_15d' in df.columns and 'value' in df.columns:
        df['residual_value_ratio'] = _safe_divide(
            df['residual_15d'].abs(),
            df['value'].abs()
        )

    # 变化率比值
    if 'change_rate_7d' in df.columns and 'change_rate_30d' in df.columns:
        df['change_rate_7d_30d_ratio'] = _safe_divide(
            df['change_rate_7d'].abs(),
            df['change_rate_30d'].abs()
        )

    # 偏度和峰度变化
    if 'skew_15d' in df.columns and 'skew_30d' in df.columns:
        df['skew_change'] = df['skew_15d'] - df['skew_30d']

    if 'kurt_15d' in df.columns and 'kurt_30d' in df.columns:
        df['kurt_change'] = df['kurt_15d'] - df['kurt_30d']

    return df


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """安全除法，处理除零情况"""
    with np.errstate(divide='ignore', invalid='ignore'):
        result = numerator / denominator
        # 将无穷和NaN替换为0或前值填充
        result = result.replace([np.inf, -np.inf], np.nan)
    return result


def apply_pca(
    df: pd.DataFrame,
    feature_columns: List[str],
    n_components: int = 5,
    prefix: str = 'pc'
) -> Tuple[pd.DataFrame, PCA, StandardScaler]:
    """
    对指定特征应用PCA降维

    论文方法: PCA特征与原始特征结合可提升异常检测效果

    Args:
        df: 输入数据框
        feature_columns: 用于PCA的特征列
        n_components: 主成分数量
        prefix: 新特征的前缀

    Returns:
        (添加PCA特征的数据框, PCA模型, 标准化器)
    """
    df = df.copy()

    # 提取特征矩阵
    valid_cols = [c for c in feature_columns if c in df.columns]
    if len(valid_cols) == 0:
        raise ValueError("没有找到有效的特征列")

    X = df[valid_cols].copy()

    # 处理缺失值
    valid_mask = X.notna().all(axis=1)
    X_valid = X[valid_mask].values

    if len(X_valid) < n_components:
        raise ValueError(f"有效样本数({len(X_valid)})少于主成分数({n_components})")

    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_valid)

    # PCA
    n_components = min(n_components, X_scaled.shape[1], X_scaled.shape[0])
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X_scaled)

    # 将PCA结果添加到数据框
    pca_cols = [f'{prefix}{i+1}' for i in range(n_components)]
    pca_df = pd.DataFrame(X_pca, columns=pca_cols, index=df[valid_mask].index)

    for col in pca_cols:
        df[col] = np.nan
        df.loc[valid_mask, col] = pca_df[col].values

    return df, pca, scaler


def get_feature_sets(df: pd.DataFrame) -> Dict[str, List[str]]:
    """
    获取不同的特征集合

    Args:
        df: 输入数据框

    Returns:
        特征集合字典
    """
    all_cols = df.columns.tolist()

    # 策略1: 基线特征 (核心异常检测特征)
    baseline_candidates = [
        'value', 'zscore', 'residual_15d', 'residual_zscore',
        'std_7d', 'std_15d', 'std_30d', 'std_60d', 'std_90d',
        'daily_change_rate', 'daily_change',
        'hurst_30d', 'hurst_60d', 'hurst_90d'
    ]
    baseline_features = [c for c in baseline_candidates if c in all_cols]

    # 策略2: 比值特征
    ratio_features = [c for c in all_cols if 'ratio' in c]

    # 策略3: 时间特征
    time_features = ['year', 'month', 'day_of_year', 'month_sin', 'month_cos', 'day_sin', 'day_cos']
    time_features = [c for c in time_features if c in all_cols]

    # 策略4: PCA特征
    pca_features = [c for c in all_cols if c.startswith('pc')]

    # 策略5: 统计特征
    stat_features = [c for c in all_cols if any(x in c for x in ['mean_', 'std_', 'skew_', 'kurt_'])]
    stat_features = [c for c in stat_features if c in all_cols]

    # 策略6: 变化特征
    change_features = [c for c in all_cols if 'change' in c.lower()]

    return {
        'baseline': baseline_features,
        'ratio': ratio_features,
        'time': time_features,
        'pca': pca_features,
        'statistical': stat_features,
        'change': change_features,
        'baseline_time': baseline_features + time_features,
        'ratio_time': ratio_features + time_features,
        'all': list(set(baseline_features + ratio_features + time_features + change_features))
    }


def process_extended_features(
    df: pd.DataFrame,
    apply_pca_reduction: bool = True,
    n_pca_components: int = 5
) -> Tuple[pd.DataFrame, Optional[PCA], Optional[StandardScaler]]:
    """
    应用完整的扩展特征工程流程

    Args:
        df: 输入数据框（需已包含基础特征）
        apply_pca_reduction: 是否应用PCA
        n_pca_components: PCA主成分数

    Returns:
        (处理后的数据框, PCA模型, 标准化器)
    """
    # 1. 添加时间特征
    df = add_time_features(df)

    # 2. 添加比值特征
    df = add_ratio_features(df)

    # 3. 应用PCA（可选）
    pca_model = None
    scaler = None

    if apply_pca_reduction:
        # 选择用于PCA的特征 - 只用数值型且有足够有效值的特征
        pca_candidates = [
            'zscore', 'residual_15d', 'residual_zscore',
            'std_7d', 'std_15d', 'std_30d', 'std_60d', 'std_90d',
            'skew_7d', 'skew_15d', 'skew_30d', 'kurt_7d', 'kurt_15d', 'kurt_30d',
            'daily_change_rate', 'daily_change',
            'hurst_30d', 'hurst_60d', 'hurst_90d'
        ]
        pca_input_features = [c for c in pca_candidates if c in df.columns]

        # 只选择有足够有效值的特征
        valid_pca_features = []
        for col in pca_input_features:
            valid_ratio = df[col].notna().mean()
            if valid_ratio > 0.5:  # 至少50%有效值
                valid_pca_features.append(col)

        if len(valid_pca_features) >= n_pca_components:
            try:
                df, pca_model, scaler = apply_pca(
                    df, valid_pca_features, n_components=n_pca_components
                )
            except Exception as e:
                print(f"PCA应用失败: {e}")

    return df, pca_model, scaler


def create_feature_matrix(
    df: pd.DataFrame,
    feature_strategy: str = 'baseline_time',
    include_value: bool = False
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """
    创建特征矩阵用于异常检测

    Args:
        df: 输入数据框
        feature_strategy: 特征策略名称
        include_value: 是否包含原始值

    Returns:
        (特征矩阵, 特征名列表, 有效样本掩码)
    """
    feature_sets = get_feature_sets(df)

    if feature_strategy not in feature_sets:
        raise ValueError(f"未知特征策略: {feature_strategy}")

    features = feature_sets[feature_strategy]

    if include_value and 'value' in df.columns:
        features = ['value'] + features

    # 确保特征存在
    valid_features = [f for f in features if f in df.columns]

    # 处理缺失值
    valid_mask = df[valid_features].notna().all(axis=1)
    X = df.loc[valid_mask, valid_features].values

    return X, valid_features, valid_mask.values
