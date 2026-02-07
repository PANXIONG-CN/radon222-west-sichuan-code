"""数据预处理模块"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List, Optional, Dict

from ..config import OUTPUT_DIR, STATION_NAMES, DATA_SPLIT_CONFIG, station_slug
from ..config import calculate_earthquake_influence_radius, calculate_precursor_time_window


def load_feature_data(station_name: str) -> pd.DataFrame:
    """加载单个站点的特征数据"""
    feature_file = OUTPUT_DIR / f"features_{station_slug(station_name)}.csv"
    if not feature_file.exists():
        raise FileNotFoundError(f"特征文件不存在: {feature_file}")

    df = pd.read_csv(feature_file)
    df['date'] = pd.to_datetime(df['date'])
    return df


def load_earthquake_catalog() -> pd.DataFrame:
    """加载地震目录"""
    catalog_file = OUTPUT_DIR / "earthquake_catalog.csv"
    if not catalog_file.exists():
        raise FileNotFoundError(f"地震目录不存在: {catalog_file}")

    df = pd.read_csv(catalog_file)
    df['date'] = pd.to_datetime(df['date'])
    return df


def create_labels(
    feature_df: pd.DataFrame,
    earthquake_catalog: pd.DataFrame,
    station_name: str,
    min_magnitude: float = 5.0
) -> pd.Series:
    """
    为特征数据创建标签

    标签规则:
    - 如果该日期在某地震的前兆时间窗口内，且该站点在地震影响范围内，则标记为1
    - 否则标记为0

    Args:
        feature_df: 特征数据
        earthquake_catalog: 地震目录
        station_name: 站点名称
        min_magnitude: 最小震级阈值

    Returns:
        标签序列
    """
    labels = pd.Series(0, index=feature_df.index)

    # 过滤震级
    major_eq = earthquake_catalog[earthquake_catalog['magnitude'] >= min_magnitude].copy()

    # 获取站点距离列
    dist_col = f"dist_{station_name}_km"
    if dist_col not in earthquake_catalog.columns:
        print(f"警告: 找不到距离列 {dist_col}")
        return labels

    for _, eq in major_eq.iterrows():
        eq_date = eq['date']
        eq_mag = eq['magnitude']

        # 计算影响半径和前兆窗口
        influence_radius = calculate_earthquake_influence_radius(eq_mag)
        precursor_days = calculate_precursor_time_window(eq_mag)

        # 检查该地震是否影响该站点
        distance = eq[dist_col] if pd.notna(eq[dist_col]) else float('inf')

        if distance <= influence_radius:
            # 标记前兆窗口
            window_start = eq_date - timedelta(days=precursor_days)
            window_end = eq_date

            mask = (feature_df['date'] >= window_start) & (feature_df['date'] < window_end)
            labels.loc[mask] = 1

    return labels


def split_data_by_time(
    df: pd.DataFrame,
    train_end: str = None,
    val_end: str = None
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    按时间划分数据集

    Args:
        df: 完整数据
        train_end: 训练集截止日期
        val_end: 验证集截止日期

    Returns:
        (train_df, val_df, test_df)
    """
    train_end = train_end or DATA_SPLIT_CONFIG['train_end']
    val_end = val_end or DATA_SPLIT_CONFIG['val_end']

    train_end = pd.to_datetime(train_end)
    val_end = pd.to_datetime(val_end)

    train_df = df[df['date'] <= train_end].copy()
    val_df = df[(df['date'] > train_end) & (df['date'] <= val_end)].copy()
    test_df = df[df['date'] > val_end].copy()

    return train_df, val_df, test_df


def prepare_features(
    df: pd.DataFrame,
    feature_columns: List[str],
    scaler: Optional[StandardScaler] = None
) -> Tuple[np.ndarray, StandardScaler]:
    """
    准备特征数据

    Args:
        df: 数据框
        feature_columns: 特征列名
        scaler: 标准化器(如果None则创建新的)

    Returns:
        (features, scaler)
    """
    # 筛选可用的特征列
    valid_cols = [col for col in feature_columns if col in df.columns]
    if len(valid_cols) < len(feature_columns):
        missing = set(feature_columns) - set(valid_cols)
        print(f"警告: 缺少特征列: {missing}")

    # 提取特征
    features = df[valid_cols].values

    # 处理NaN
    features = np.nan_to_num(features, nan=0.0)

    # 标准化
    if scaler is None:
        scaler = StandardScaler()
        features = scaler.fit_transform(features)
    else:
        features = scaler.transform(features)

    return features, scaler


def create_sequences(
    features: np.ndarray,
    labels: np.ndarray,
    sequence_length: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    创建时序序列

    Args:
        features: 特征数组 (N, n_features)
        labels: 标签数组 (N,)
        sequence_length: 序列长度

    Returns:
        (X, y) 其中 X: (N-seq_len, seq_len, n_features), y: (N-seq_len,)
    """
    n_samples = len(features) - sequence_length
    n_features = features.shape[1]

    X = np.zeros((n_samples, sequence_length, n_features))
    y = np.zeros(n_samples)

    for i in range(n_samples):
        X[i] = features[i:i + sequence_length]
        y[i] = labels[i + sequence_length - 1]

    return X, y


def load_multi_station_data(
    config: Dict,
    stations: List[str] = None,
    min_magnitude: float = 5.0,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15
) -> Dict[str, Dict]:
    """
    加载多站点数据

    Args:
        config: 配置字典
        stations: 站点列表(None则使用全部)
        min_magnitude: 最小震级
        train_ratio: 训练集比例
        val_ratio: 验证集比例

    Returns:
        {station_name: {'features': array, 'labels': array, 'dates': array}}
    """
    stations = stations or STATION_NAMES
    feature_columns = config['feature_columns']
    sequence_length = config['sequence_length']

    # 加载地震目录
    eq_catalog = load_earthquake_catalog()

    all_data = {}

    for station in stations:
        try:
            # 加载特征
            df = load_feature_data(station)

            # 创建标签
            labels = create_labels(df, eq_catalog, station, min_magnitude)
            df['label'] = labels

            # 按比例划分(时序)
            n = len(df)
            train_end_idx = int(n * train_ratio)
            val_end_idx = int(n * (train_ratio + val_ratio))

            train_df = df.iloc[:train_end_idx].copy()
            val_df = df.iloc[train_end_idx:val_end_idx].copy()
            test_df = df.iloc[val_end_idx:].copy()

            # 检查数据是否足够
            if len(train_df) < sequence_length or len(val_df) < sequence_length or len(test_df) < sequence_length:
                print(f"跳过站点 {station}: 数据不足 (训练{len(train_df)}, 验证{len(val_df)}, 测试{len(test_df)})")
                continue

            # 准备特征
            train_features, scaler = prepare_features(train_df, feature_columns)
            val_features, _ = prepare_features(val_df, feature_columns, scaler)
            test_features, _ = prepare_features(test_df, feature_columns, scaler)

            # 创建序列
            train_X, train_y = create_sequences(train_features, train_df['label'].values, sequence_length)
            val_X, val_y = create_sequences(val_features, val_df['label'].values, sequence_length)
            test_X, test_y = create_sequences(test_features, test_df['label'].values, sequence_length)

            all_data[station] = {
                'train': {'X': train_X, 'y': train_y},
                'val': {'X': val_X, 'y': val_y},
                'test': {'X': test_X, 'y': test_y},
                'scaler': scaler
            }

            print(f"站点 {station}: 训练集 {len(train_X)}, 验证集 {len(val_X)}, 测试集 {len(test_X)}, "
                  f"正类比例 {train_y.mean()*100:.2f}%")

        except FileNotFoundError as e:
            print(f"跳过站点 {station}: {e}")
            continue

    return all_data
