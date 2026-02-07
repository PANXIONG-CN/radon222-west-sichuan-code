"""缺失值处理 + 标准化（可复用口径）。

该模块面向实验脚本（hindcast / forward-chaining）复用同一套预处理逻辑：
- zero: 用 0 填补缺失（与旧版 fillna(0) 口径对齐），再 StandardScaler
- median_indicator: median 填补 + missing indicator，再 StandardScaler
- ffill: 仅做 forward-fill（不做 backward-fill），剩余缺失用 median 兜底，再 StandardScaler
- mean: mean 填补（兼容旧版 forward-chaining 默认），再 StandardScaler
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ImputationStrategy = Literal["zero", "median_indicator", "ffill", "mean"]


class ForwardFillTransformer(BaseEstimator, TransformerMixin):
    """按时间方向 forward-fill 的 sklearn Transformer。

    设计约束：
    - 仅使用过去值（ffill），不使用未来值（不做 bfill）
    - 序列开头的 NaN 会被保留，交由后续 SimpleImputer 兜底（避免隐式使用未来信息）
    """

    def fit(self, X: object, y: object | None = None) -> "ForwardFillTransformer":  # noqa: N803
        return self

    def transform(self, X: object) -> np.ndarray:  # noqa: N803
        if isinstance(X, pd.DataFrame):
            return X.ffill().to_numpy()
        return pd.DataFrame(np.asarray(X)).ffill().to_numpy()


def normalize_imputation_strategy(strategy: str) -> ImputationStrategy:
    key = str(strategy).strip().lower()
    aliases: dict[str, str] = {
        "fillna0": "zero",
        "fillna(0)": "zero",
        "constant0": "zero",
        "median+indicator": "median_indicator",
        "median_indicator+scaler": "median_indicator",
        "forward_fill": "ffill",
        "forward-fill": "ffill",
    }
    key = aliases.get(key, key)
    if key not in {"zero", "median_indicator", "ffill", "mean"}:
        raise ValueError(f"unknown imputation_strategy: {strategy!r}")
    return key  # type: ignore[return-value]


def build_imputer_scaler(imputation_strategy: str) -> Pipeline:
    """构建 imputer + scaler 预处理管线（sklearn Pipeline）。"""

    strategy = normalize_imputation_strategy(imputation_strategy)

    steps: list[tuple[str, object]] = []
    if strategy == "ffill":
        steps.append(("ffill", ForwardFillTransformer()))
        steps.append(("imputer", SimpleImputer(strategy="median")))
    elif strategy == "median_indicator":
        steps.append(("imputer", SimpleImputer(strategy="median", add_indicator=True)))
    elif strategy == "mean":
        steps.append(("imputer", SimpleImputer(strategy="mean")))
    else:  # "zero"
        steps.append(("imputer", SimpleImputer(strategy="constant", fill_value=0.0)))

    steps.append(("scaler", StandardScaler()))
    return Pipeline(steps=steps)

