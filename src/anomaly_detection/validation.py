"""
地震预测验证模块
实现异常-地震关联验证和评估指标计算

参考: Zhu et al., 2024 - Anomaly Detection Using Machine Learning in Hydrochemical Data
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Union


def merge_continuous_anomalies(
    anomaly_dates: Union[List[datetime], pd.DatetimeIndex], max_gap_days: int = 3
) -> List[Tuple[datetime, datetime]]:
    """
    将连续的异常日期合并为异常时段

    论文方法: 连续异常被合并为单个异常时段

    Args:
        anomaly_dates: 异常日期列表
        max_gap_days: 允许的最大间隔天数，超过则分割为新时段

    Returns:
        异常时段列表 [(start_date, end_date), ...]
    """
    if len(anomaly_dates) == 0:
        return []

    # 排序
    sorted_dates = sorted(pd.to_datetime(anomaly_dates))

    periods = []
    period_start = sorted_dates[0]
    period_end = sorted_dates[0]

    for i in range(1, len(sorted_dates)):
        current_date = sorted_dates[i]
        gap = (current_date - period_end).days

        if gap <= max_gap_days:
            # 继续当前时段
            period_end = current_date
        else:
            # 保存当前时段，开始新时段
            periods.append((period_start, period_end))
            period_start = current_date
            period_end = current_date

    # 保存最后一个时段
    periods.append((period_start, period_end))

    return periods


def validate_prediction(
    anomaly_dates: Union[List[datetime], pd.DatetimeIndex],
    earthquake_catalog: pd.DataFrame,
    response_threshold_days: int = 30,
    influence_radius_km: Optional[float] = None,
    station_coords: Optional[Tuple[float, float]] = None,
    min_magnitude: float = 5.0,
    max_gap_days: int = 3,
) -> Dict[str, float]:
    """
    验证异常检测结果与地震的关联

    论文方法:
    1. 将连续异常合并为异常时段
    2. 每个异常时段预测其后M天内有地震
    3. 与实际地震对比计算TP/FP/FN（为避免重叠告警窗与同窗多震导致重复计数，采用一对一匹配）

    Args:
        anomaly_dates: 检测到的异常日期列表
        earthquake_catalog: 地震目录DataFrame，需包含'date'和'magnitude'列
        response_threshold_days: 响应时间阈值M（天），论文推荐30天
        influence_radius_km: 地震影响半径（km），用于筛选相关地震
        station_coords: 站点坐标 (lat, lon)
        min_magnitude: 最小震级阈值
        max_gap_days: 合并连续异常的最大间隔

    Returns:
        评估指标字典: {Sn, FAR, R_score, TP, FP, FN, ...}
    """
    # 参数验证
    if len(anomaly_dates) == 0:
        return {
            "Sn": 0.0,
            "FAR": 1.0,
            "R_score": -1.0,
            "TP": 0,
            "FP": 0,
            "FN": 0,
            "total_earthquakes": 0,
            "total_predictions": 0,
            "FR": 0.0,
        }

    # 合并连续异常为时段（预测次数以“异常时段/告警窗”为单位，而非异常日数）
    anomaly_periods = merge_continuous_anomalies(anomaly_dates, max_gap_days)

    # 每个异常时段生成预测窗口
    # 预测: 异常时段结束后 M 天内有地震
    prediction_windows = []
    for start, end in anomaly_periods:
        pred_start = end
        pred_end = end + timedelta(days=response_threshold_days)
        prediction_windows.append((pred_start, pred_end))

    total_predictions = len(prediction_windows)

    # 筛选地震
    eq_catalog = earthquake_catalog.copy()
    eq_catalog["date"] = pd.to_datetime(eq_catalog["date"])

    if min_magnitude > 0:
        eq_catalog = eq_catalog[eq_catalog["magnitude"] >= min_magnitude]

    # 如果提供了站点坐标和影响半径，筛选距离内的地震
    if influence_radius_km is not None and station_coords is not None:
        # 需要地震目录包含经纬度
        if "latitude" in eq_catalog.columns and "longitude" in eq_catalog.columns:
            eq_catalog = filter_earthquakes_by_distance(
                eq_catalog, station_coords, influence_radius_km
            )

    if len(eq_catalog) == 0:
        return {
            "Sn": 0.0,
            "FAR": 1.0,
            "R_score": -1.0,
            "TP": 0,
            "FP": total_predictions,
            "FN": 0,
            "total_earthquakes": 0,
            "total_predictions": total_predictions,
            "FR": 0.0,
        }

    # 计算TP/FP/FN
    earthquake_dates = sorted(pd.to_datetime(eq_catalog["date"]).tolist())

    TP = 0
    FP = 0

    # 采用一对一匹配：每个预测窗口最多匹配一个（最早的）未匹配地震；
    # 避免单个窗口内多次地震导致 TP/FN 口径混乱。
    eq_ptr = 0
    total_earthquakes = len(earthquake_dates)

    for pred_start, pred_end in sorted(prediction_windows, key=lambda x: x[0]):
        # 跳过窗口开始之前的地震（这些地震无法再被后续窗口覆盖）
        while eq_ptr < total_earthquakes and earthquake_dates[eq_ptr] < pred_start:
            eq_ptr += 1

        if eq_ptr < total_earthquakes and pred_start <= earthquake_dates[eq_ptr] <= pred_end:
            TP += 1
            eq_ptr += 1
        else:
            FP += 1

    # FN: 未被任何预测窗口匹配到的地震
    FN = total_earthquakes - TP

    # 计算指标
    # Sn (Sensitivity/命中率) = TP / (TP + FN)
    Sn = TP / (TP + FN) if (TP + FN) > 0 else 0.0

    # FAR (虚报率) = FP / (TP + FP)
    FAR = FP / (TP + FP) if (TP + FP) > 0 else 0.0

    # R-score = Sn - FAR (论文主要指标)
    R_score = Sn - FAR

    # FR (预报占比) = 预测窗口总时长 / 监测总时长
    anomaly_dates_list = list(pd.to_datetime(anomaly_dates))
    if len(anomaly_dates_list) > 0:
        monitoring_start = min(anomaly_dates_list)
        monitoring_end = max(anomaly_dates_list)
        monitoring_duration = (monitoring_end - monitoring_start).days + 1

        total_prediction_days = sum(response_threshold_days for _ in prediction_windows)
        FR = total_prediction_days / monitoring_duration if monitoring_duration > 0 else 0
    else:
        FR = 0.0

    # M-score = R-score / FR (论文辅助指标)
    M_score = R_score / FR if FR > 0 else 0.0

    return {
        "Sn": Sn,
        "FAR": FAR,
        "R_score": R_score,
        "M_score": M_score,
        "FR": FR,
        "TP": TP,
        "FP": FP,
        "FN": FN,
        "total_earthquakes": total_earthquakes,
        "total_predictions": total_predictions,
        "num_anomaly_periods": len(anomaly_periods),
    }


def filter_earthquakes_by_distance(
    eq_catalog: pd.DataFrame, station_coords: Tuple[float, float], radius_km: float
) -> pd.DataFrame:
    """
    根据距离筛选地震

    Args:
        eq_catalog: 地震目录
        station_coords: 站点坐标 (lat, lon)
        radius_km: 筛选半径 (km)

    Returns:
        筛选后的地震目录
    """

    def haversine_distance(lat1, lon1, lat2, lon2):
        """计算两点间的地球表面距离（km）"""
        R = 6371  # 地球半径 km
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])

        dlat = lat2 - lat1
        dlon = lon2 - lon1

        a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
        c = 2 * np.arcsin(np.sqrt(a))

        return R * c

    station_lat, station_lon = station_coords

    distances = eq_catalog.apply(
        lambda row: haversine_distance(station_lat, station_lon, row["latitude"], row["longitude"]),
        axis=1,
    )

    return eq_catalog[distances <= radius_km]


def compute_earthquake_metrics(
    df: pd.DataFrame,
    is_anomaly_column: str,
    earthquake_catalog: pd.DataFrame,
    response_threshold_days: int = 30,
    min_magnitude: float = 5.0,
) -> Dict[str, float]:
    """
    从DataFrame计算地震预测指标的便捷函数

    Args:
        df: 包含异常检测结果的数据框
        is_anomaly_column: 标记异常的列名 (bool)
        earthquake_catalog: 地震目录
        response_threshold_days: 响应时间阈值M
        min_magnitude: 最小震级阈值

    Returns:
        评估指标字典
    """
    if "date" not in df.columns:
        raise ValueError("数据框必须包含'date'列")

    anomaly_dates = df[df[is_anomaly_column] == True]["date"].tolist()

    return validate_prediction(
        anomaly_dates=anomaly_dates,
        earthquake_catalog=earthquake_catalog,
        response_threshold_days=response_threshold_days,
        min_magnitude=min_magnitude,
    )


def grid_search_parameters(
    df: pd.DataFrame,
    features: List[str],
    earthquake_catalog: pd.DataFrame,
    detector_type: str = "lof",
    contamination_range: List[float] = None,
    response_threshold_range: List[int] = None,
    min_magnitude: float = 5.0,
    add_time_features: bool = True,
) -> pd.DataFrame:
    """
    网格搜索最优参数P和M

    Args:
        df: 特征数据框
        features: 特征列名
        earthquake_catalog: 地震目录
        detector_type: 检测器类型 ('lof' 或 'iforest')
        contamination_range: P值搜索范围
        response_threshold_range: M值搜索范围
        min_magnitude: 最小震级阈值
        add_time_features: 是否添加时间特征

    Returns:
        参数搜索结果DataFrame
    """
    from .detectors import detect_anomalies_lof, detect_anomalies_iforest

    if contamination_range is None:
        contamination_range = [0.03, 0.05, 0.08, 0.10, 0.12, 0.15]

    if response_threshold_range is None:
        response_threshold_range = [15, 20, 25, 30, 40, 50, 60]

    results = []

    for contamination in contamination_range:
        # 运行异常检测
        if detector_type == "lof":
            is_anomaly, scores, detector = detect_anomalies_lof(
                df, features, contamination=contamination, add_time_features=add_time_features
            )
        else:
            is_anomaly, scores, detector = detect_anomalies_iforest(
                df, features, contamination=contamination, add_time_features=add_time_features
            )

        # 获取异常日期
        anomaly_dates = df.loc[is_anomaly, "date"].tolist()

        for M in response_threshold_range:
            # 验证预测
            metrics = validate_prediction(
                anomaly_dates=anomaly_dates,
                earthquake_catalog=earthquake_catalog,
                response_threshold_days=M,
                min_magnitude=min_magnitude,
            )

            results.append(
                {
                    "contamination": contamination,
                    "response_threshold": M,
                    "detector_type": detector_type,
                    **metrics,
                }
            )

    return pd.DataFrame(results)


def print_earthquake_metrics(metrics: Dict[str, float], prefix: str = "") -> None:
    """打印地震预测评估指标"""
    print(f"{prefix}地震预测评估指标:")
    print(f"  命中率 Sn (Sensitivity): {metrics['Sn']:.4f}")
    print(f"  虚报率 FAR: {metrics['FAR']:.4f}")
    print(f"  R-score (Sn - FAR): {metrics['R_score']:.4f}")
    if "M_score" in metrics:
        print(f"  M-score (R/FR): {metrics['M_score']:.4f}")
    if "FR" in metrics:
        print(f"  预报占比 FR: {metrics['FR']:.4f}")
    print(f"  TP (命中): {metrics['TP']}")
    print(f"  FP (虚报): {metrics['FP']}")
    print(f"  FN (漏报): {metrics['FN']}")
    print(f"  总地震数: {metrics['total_earthquakes']}")
    print(f"  预测次数: {metrics['total_predictions']}")
