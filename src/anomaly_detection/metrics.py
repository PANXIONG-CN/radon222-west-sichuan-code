"""
指标与不确定性度量（面向实验脚本复用）。

本模块主要补充两类能力：
1) alarm_fraction（告警窗覆盖率）：使用告警窗并集的 union coverage（与 Molchan 定义一致）
2) hindcast 场景的 bootstrap CI：以 station-associated earthquakes 为抽样单位（事件层面）
"""

from __future__ import annotations

import hashlib
from datetime import timedelta
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from .validation import merge_continuous_anomalies


def build_prediction_windows(
    anomaly_dates: Sequence[pd.Timestamp],
    response_threshold_days: int,
    max_gap_days: int,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """由异常日生成告警窗（预测窗）。

    口径与 validate_prediction 对齐：
    - 先按 max_gap_days 合并异常日为异常段
    - 每个异常段以 end 作为告警时点，向后延伸 M 天形成预测窗 [end, end+M]
    """
    periods = merge_continuous_anomalies(anomaly_dates, max_gap_days=int(max_gap_days))
    windows: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for _, end in periods:
        start = pd.to_datetime(end)
        window_end = start + timedelta(days=int(response_threshold_days))
        windows.append((start, window_end))
    return windows


def compute_alarm_fraction_union(
    windows: Sequence[tuple[pd.Timestamp, pd.Timestamp]],
    monitoring_start: pd.Timestamp,
    monitoring_end: pd.Timestamp,
) -> float:
    """计算告警窗在监测期内的 union coverage（按天计，含端点）。"""
    monitoring_start = pd.to_datetime(monitoring_start)
    monitoring_end = pd.to_datetime(monitoring_end)

    if monitoring_end < monitoring_start:
        raise ValueError("monitoring_end 必须 >= monitoring_start")

    monitoring_duration = (monitoring_end - monitoring_start).days + 1
    if monitoring_duration <= 0:
        return 0.0
    if not windows:
        return 0.0

    clipped: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for start, end in windows:
        start = pd.to_datetime(start)
        end = pd.to_datetime(end)
        if end < monitoring_start or start > monitoring_end:
            continue
        clipped.append((max(start, monitoring_start), min(end, monitoring_end)))

    if not clipped:
        return 0.0

    clipped.sort(key=lambda x: x[0])
    merged: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    cur_start, cur_end = clipped[0]
    for start, end in clipped[1:]:
        if start <= cur_end + timedelta(days=1):
            cur_end = max(cur_end, end)
            continue
        merged.append((cur_start, cur_end))
        cur_start, cur_end = start, end
    merged.append((cur_start, cur_end))

    covered_days = sum((end - start).days + 1 for start, end in merged)
    return float(covered_days) / float(monitoring_duration)


def match_one_to_one_flags(
    prediction_windows: Sequence[tuple[pd.Timestamp, pd.Timestamp]],
    earthquake_dates: Iterable[pd.Timestamp],
) -> tuple[np.ndarray, np.ndarray]:
    """返回 (window_is_tp, eq_is_detected) 的布尔数组（口径与 validate_prediction 对齐）。"""
    windows = [
        (pd.to_datetime(s).to_datetime64(), pd.to_datetime(e).to_datetime64())
        for s, e in prediction_windows
    ]
    windows.sort(key=lambda x: x[0])

    eq_arr = pd.to_datetime(list(earthquake_dates)).to_numpy(dtype="datetime64[ns]")
    eq_arr = np.sort(eq_arr)

    n_win = int(len(windows))
    n_eq = int(len(eq_arr))

    win_tp = np.zeros(n_win, dtype=bool)
    eq_detected = np.zeros(n_eq, dtype=bool)

    eq_ptr = 0
    for i, (start, end) in enumerate(windows):
        while eq_ptr < n_eq and eq_arr[eq_ptr] < start:
            eq_ptr += 1
        if eq_ptr < n_eq and eq_arr[eq_ptr] <= end:
            win_tp[i] = True
            eq_detected[eq_ptr] = True
            eq_ptr += 1

    return win_tp, eq_detected


def _stable_int_seed(key: str) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def bootstrap_ci_event_level(
    *,
    eq_is_detected: np.ndarray,
    fp: int,
    n_windows: int,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
    seed_key: str = "",
) -> dict[str, float]:
    """事件层面 bootstrap CI（hindcast）。

    - Sn：对 station-associated earthquakes 重采样（eq_is_detected 为布尔向量）
    - FAR：对窗口层面的 FP 率做二项重采样（保持窗口数 n_windows 不变）
    """
    eq_is_detected = np.asarray(eq_is_detected, dtype=bool)
    n_eq = int(len(eq_is_detected))

    if int(n_boot) <= 0:
        raise ValueError("n_boot 必须为正")

    rng_eq = np.random.default_rng(int(seed) + _stable_int_seed(f"eq|{seed_key}"))
    if n_eq > 0:
        boot_indices = rng_eq.integers(low=0, high=n_eq, size=(int(n_boot), n_eq), endpoint=False)
        sn_boot = eq_is_detected[boot_indices].mean(axis=1).astype(float)
    else:
        sn_boot = np.zeros(int(n_boot), dtype=float)

    if int(n_windows) > 0:
        far_rate = float(fp) / float(n_windows)
        rng_far = np.random.default_rng(int(seed) + _stable_int_seed(f"far|{seed_key}"))
        fp_boot = rng_far.binomial(n=int(n_windows), p=float(far_rate), size=int(n_boot)).astype(
            float
        )
        far_boot = fp_boot / float(n_windows)
    else:
        far_boot = np.ones(int(n_boot), dtype=float)

    r_boot = sn_boot - far_boot

    lo_q = float(alpha) / 2.0
    hi_q = 1.0 - lo_q

    sn_lo, sn_hi = np.quantile(sn_boot, [lo_q, hi_q])
    far_lo, far_hi = np.quantile(far_boot, [lo_q, hi_q])
    r_lo, r_hi = np.quantile(r_boot, [lo_q, hi_q])

    return {
        "Sn_ci_low": float(sn_lo),
        "Sn_ci_high": float(sn_hi),
        "FAR_ci_low": float(far_lo),
        "FAR_ci_high": float(far_hi),
        "R_score_ci_low": float(r_lo),
        "R_score_ci_high": float(r_hi),
    }

