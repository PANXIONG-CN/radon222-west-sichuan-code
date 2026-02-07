from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd


def _haversine_distance_km(
    lat1: np.ndarray, lon1: np.ndarray, lat2: float, lon2: float
) -> np.ndarray:
    """
    计算多个点到单个参考点的球面距离（km）。
    """

    r_earth_km = 6371.0
    lat1 = np.radians(lat1.astype(float))
    lon1 = np.radians(lon1.astype(float))
    lat2 = np.radians(float(lat2))
    lon2 = np.radians(float(lon2))

    dlat = lat1 - lat2
    dlon = lon1 - lon2
    a = np.sin(dlat / 2) ** 2 + np.cos(lat2) * np.cos(lat1) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return r_earth_km * c


def gardner_knopoff_space_window_km(magnitude: np.ndarray) -> np.ndarray:
    """
    Gardner–Knopoff 型空间窗（km）。

    形式：Δr(M) = 10^(0.1238 M + 0.983) (km)
    """

    magnitude = np.asarray(magnitude, dtype=float)
    return np.power(10.0, 0.1238 * magnitude + 0.983)


def gardner_knopoff_time_window_days(magnitude: np.ndarray) -> np.ndarray:
    """
    Gardner–Knopoff 型时间窗（days）。

    采用分段形式：
    - M < 6.5:  Δt(M) = 10^(0.5409 M - 0.547) (days)
    - M ≥ 6.5: Δt(M) = 10^(0.032  M + 2.7389) (days)
    """

    magnitude = np.asarray(magnitude, dtype=float)
    t = np.power(10.0, 0.032 * magnitude + 2.7389)
    mask = magnitude < 6.5
    t[mask] = np.power(10.0, 0.5409 * magnitude[mask] - 0.547)
    return t


@dataclass(frozen=True)
class DeclusterConfig:
    """
    Window declustering（mainshock-only）配置。

    说明：
    - foreshock_time_fraction 控制“前震窗”长度：[-f*T, +T]，其中 T 为 aftershock time window。
    - 默认 f=1.0 表示对称地去除前/后震簇（mainshock-only 更严格）。
    """

    foreshock_time_fraction: float = 1.0
    time_cutoff_days: Optional[float] = None
    eps_magnitude: float = 1e-6


def decluster_gardner_knopoff_mainshocks(
    eq_catalog: pd.DataFrame,
    *,
    config: DeclusterConfig | None = None,
    min_magnitude: float = 0.0,
) -> pd.DataFrame:
    """
    基于 Gardner–Knopoff 型时空窗进行 declustering，输出 mainshocks-only 目录。

    输入要求：
    - 列：date, latitude, longitude, magnitude
    """

    config = config or DeclusterConfig()
    if config.foreshock_time_fraction < 0:
        raise ValueError("foreshock_time_fraction must be >= 0")

    required = {"date", "latitude", "longitude", "magnitude"}
    missing = required - set(eq_catalog.columns)
    if missing:
        raise ValueError(f"eq_catalog missing required columns: {sorted(missing)}")

    df = eq_catalog.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["magnitude"].astype(float) >= float(min_magnitude)].copy()
    if len(df) == 0:
        return df

    df = df.sort_values(["magnitude", "date"], ascending=[False, True]).reset_index(drop=True)

    mags = df["magnitude"].astype(float).to_numpy()
    lats = df["latitude"].astype(float).to_numpy()
    lons = df["longitude"].astype(float).to_numpy()
    t_ns = df["date"].to_numpy(dtype="datetime64[ns]").astype("int64")
    t_days = t_ns / (1e9 * 86400.0)

    win_km = gardner_knopoff_space_window_km(mags)
    win_days = gardner_knopoff_time_window_days(mags)
    if config.time_cutoff_days is not None:
        win_days = np.minimum(win_days, float(config.time_cutoff_days))

    is_mainshock = np.ones(len(df), dtype=bool)

    for i in range(len(df)):
        if not is_mainshock[i]:
            continue

        dt = t_days - t_days[i]
        in_time = (dt >= (-config.foreshock_time_fraction * win_days[i])) & (dt <= win_days[i])
        smaller = mags < (mags[i] - config.eps_magnitude)
        candidates = in_time & smaller & is_mainshock
        candidates[i] = False

        if not np.any(candidates):
            continue

        distances = _haversine_distance_km(lats[candidates], lons[candidates], lats[i], lons[i])
        to_remove = distances <= win_km[i]
        if np.any(to_remove):
            idx = np.flatnonzero(candidates)
            is_mainshock[idx[to_remove]] = False

    out = df[is_mainshock].copy()
    out["declustered"] = True
    return out
