from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import numpy as np
import pandas as pd


ASSOCIATION_RADIUS_CAP_KM_DEFAULT = 500.0


AssociationRuleType = Literal["dobrovolsky_cap", "dobrovolsky_uncapped", "fixed_km"]


@dataclass(frozen=True)
class AssociationRule:
    """
    站点–地震关联规则（用于构建 station-specific event list）。

    约定：
    - 对 Dobrovolsky 形式：R(M)=10^(0.43M) km
    - 可选采用截断：R'(M)=min(R(M), cap_km)（用于敏感性分析）
    """

    rule_type: AssociationRuleType = "dobrovolsky_uncapped"
    cap_km: Optional[float] = None
    fixed_km: Optional[float] = None


def compute_association_radius_km(magnitude: np.ndarray, rule: AssociationRule) -> np.ndarray:
    magnitude = np.asarray(magnitude, dtype=float)

    if rule.rule_type == "fixed_km":
        if rule.fixed_km is None:
            raise ValueError("AssociationRule.fixed_km must be provided for rule_type='fixed_km'")
        if rule.fixed_km <= 0:
            raise ValueError("AssociationRule.fixed_km must be > 0")
        return np.full_like(magnitude, float(rule.fixed_km), dtype=float)

    radius = np.power(10.0, 0.43 * magnitude)

    if rule.rule_type == "dobrovolsky_uncapped":
        return radius.astype(float)

    if rule.rule_type == "dobrovolsky_cap":
        cap_km = rule.cap_km
        if cap_km is None:
            raise ValueError("AssociationRule.cap_km must be provided for rule_type='dobrovolsky_cap'")
        if cap_km <= 0:
            raise ValueError("AssociationRule.cap_km must be > 0")
        return np.minimum(radius, float(cap_km)).astype(float)

    raise ValueError(f"Unknown AssociationRuleType: {rule.rule_type}")


def associate_earthquakes_to_station(
    eq_catalog: pd.DataFrame,
    station_name: str,
    *,
    rule: AssociationRule,
    min_magnitude: float = 5.0,
) -> pd.DataFrame:
    """
    基于距离列 `dist_{station}_km` 和给定关联规则筛选地震。

    说明：
    - 不依赖地震目录中预计算的 `影响_{station}` 布尔列，避免目录文件与论文口径漂移。
    """

    if "magnitude" not in eq_catalog.columns:
        raise ValueError("eq_catalog must contain a 'magnitude' column")

    dist_col = f"dist_{station_name}_km"
    if dist_col not in eq_catalog.columns:
        raise ValueError(f"eq_catalog missing distance column: {dist_col}")

    df = eq_catalog.copy()
    df["date"] = pd.to_datetime(df["date"])

    df = df[df["magnitude"].astype(float) >= float(min_magnitude)].copy()
    if len(df) == 0:
        return df

    mags = df["magnitude"].astype(float).to_numpy()
    dist = pd.to_numeric(df[dist_col], errors="coerce").fillna(np.inf).to_numpy(dtype=float)
    radius = compute_association_radius_km(mags, rule=rule)
    return df[dist <= radius].copy()
