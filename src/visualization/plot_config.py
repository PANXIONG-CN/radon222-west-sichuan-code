"""
川西水氡论文绘图配置模块

提供统一的绘图样式、颜色常量、站点元数据和工具函数，
确保所有论文图表保持一致的视觉风格。
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

if TYPE_CHECKING:
    import matplotlib.figure


# ==============================================================================
# rcParams 配置
# ==============================================================================

PAPER_RCPARAMS = {
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "axes.unicode_minus": False,
}


def apply_paper_style() -> None:
    """应用论文级绘图样式"""
    import matplotlib.pyplot as plt

    plt.rcParams.update(PAPER_RCPARAMS)


# ==============================================================================
# 颜色常量
# ==============================================================================

# Okabe-Ito 色盲友好调色板 (https://jfly.uni-koeln.de/color/)
OKABE_ITO = {
    "orange": "#E69F00",
    "sky_blue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "pink": "#CC79A7",
    "black": "#000000",
}
OKABE_ITO_LIST = list(OKABE_ITO.values())

# Case Studies 图表专用颜色（Okabe-Ito 派生）
CASE_STUDY_COLORS = {
    "std_30d": OKABE_ITO["blue"],        # 特征1：30天滚动标准差
    "hurst_90d": OKABE_ITO["orange"],    # 特征2：90天Hurst指数
    "probability": OKABE_ITO["black"],   # 模型概率曲线
    "threshold": OKABE_ITO["black"],     # 阈值线
    "reference": "#666666",              # 参考线（灰色）
    "mainshock": OKABE_ITO["vermilion"], # 主震标记
    "anomaly_shade": OKABE_ITO["pink"],  # 异常时段阴影
    "alarm_shade": "#E8D0D5",            # 报警窗口阴影（更浅的粉色）
}

# 主要颜色（兼容旧代码）
ANOMALY_SHADE_COLOR = "#e57373"  # 异常时期阴影（深红）- 旧版
ALARM_SHADE_COLOR = "#f4b6c2"  # 告警窗口阴影（浅红）- 旧版
EARTHQUAKE_LINE_COLOR = "tab:red"  # 地震标记线 - 旧版

# 特征颜色（用于可解释性图表）
FEATURE_COLORS = {
    "value": "#1f77b4",  # 原始氡值（蓝）
    "residual": "#ff7f0e",  # 残差（橙）
    "std": "#2ca02c",  # 标准差（绿）
    "hurst": "#9467bd",  # Hurst指数（紫）
}

# 时间特征标记色
TIME_FEATURE_COLOR = "orange"
OTHER_FEATURE_COLOR = "steelblue"


# ==============================================================================
# 站点元数据
# ==============================================================================

STATION_META = {
    "甘孜": {"pinyin": "Ganzi", "abbr": "GZ"},
    "姑咱海子": {"pinyin": "GuzanHaizi", "abbr": "GZH"},
    "昭觉": {"pinyin": "Zhaojue", "abbr": "ZJ"},
    "盐源": {"pinyin": "Yanyuan", "abbr": "YY"},
    "攀枝花05井": {"pinyin": "Panzhihua05", "abbr": "PZH05"},
    "西昌32井": {"pinyin": "Xichang32", "abbr": "XC32"},
}

STATION_ORDER = ["甘孜", "姑咱海子", "昭觉", "盐源", "攀枝花05井", "西昌32井"]


def get_station_label(station_zh: str, style: str = "pinyin") -> str:
    """获取站点英文标签

    Args:
        station_zh: 站点中文名
        style: "pinyin"（拼音）或 "abbr"（缩写）

    Returns:
        对应的英文标签，若未找到则返回原中文名
    """
    meta = STATION_META.get(station_zh, {})
    return meta.get(style, station_zh)


# ==============================================================================
# 特征列表
# ==============================================================================

NO_TIME_FEATURES = [
    "value",
    "zscore",
    "residual_15d",
    "residual_zscore",
    "std_7d",
    "std_15d",
    "std_30d",
    "daily_change_rate",
    "hurst_30d",
    "hurst_60d",
    "hurst_90d",
    "lof_score",
]


# ==============================================================================
# 模型最优参数
# ==============================================================================

BEST_CONFIGS = {
    "甘孜": {
        "n_estimators": 100,
        "max_depth": 3,
        "learning_rate": 0.1,
        "lof_contamination": 0.08,
        "lof_n_neighbors": 20,
    },
    "姑咱海子": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lof_contamination": 0.08,
        "lof_n_neighbors": 20,
    },
    "昭觉": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lof_contamination": 0.10,
        "lof_n_neighbors": 30,
    },
    "盐源": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lof_contamination": 0.10,
        "lof_n_neighbors": 30,
    },
    "攀枝花05井": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lof_contamination": 0.08,
        "lof_n_neighbors": 20,
    },
    "西昌32井": {
        "n_estimators": 100,
        "max_depth": 4,
        "learning_rate": 0.1,
        "lof_contamination": 0.10,
        "lof_n_neighbors": 30,
    },
}


# ==============================================================================
# 工具函数
# ==============================================================================


def strip_bom_columns(df: pd.DataFrame) -> pd.DataFrame:
    """清理DataFrame列名中的BOM标记

    Args:
        df: 输入DataFrame

    Returns:
        列名已清理的DataFrame副本
    """
    df = df.copy()
    df.columns = [c.lstrip("\ufeff") for c in df.columns]
    return df


def station_valid_end(station_name: str) -> pd.Timestamp | None:
    """查询站点数据有效截止日期

    Args:
        station_name: 站点中文名

    Returns:
        有效截止日期（Timestamp），若无限制则返回None
    """
    from config.stations import STATION_CONFIG

    for cfg in STATION_CONFIG.values():
        if cfg.get("name") == station_name and cfg.get("valid_end"):
            return pd.to_datetime(cfg["valid_end"])
    return None


def save_figure(
    fig: "matplotlib.figure.Figure", path: str | Path, dpi: int = 300
) -> Path:
    """保存图表到指定路径（自动创建目录）

    Args:
        fig: matplotlib Figure对象
        path: 输出文件路径
        dpi: 分辨率（默认300）

    Returns:
        保存后的文件路径
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path
