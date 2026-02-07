"""川西水氡论文绘图配置模块"""

from .plot_config import (
    # 样式函数
    apply_paper_style,
    get_station_label,
    save_figure,
    # 工具函数
    strip_bom_columns,
    station_valid_end,
    # 常量
    PAPER_RCPARAMS,
    STATION_META,
    STATION_ORDER,
    NO_TIME_FEATURES,
    BEST_CONFIGS,
    # Okabe-Ito 色盲友好调色板
    OKABE_ITO,
    OKABE_ITO_LIST,
    CASE_STUDY_COLORS,
    # 旧版颜色常量（兼容）
    ANOMALY_SHADE_COLOR,
    ALARM_SHADE_COLOR,
    EARTHQUAKE_LINE_COLOR,
    FEATURE_COLORS,
    TIME_FEATURE_COLOR,
    OTHER_FEATURE_COLOR,
)

__all__ = [
    # 样式函数
    "apply_paper_style",
    "get_station_label",
    "save_figure",
    # 工具函数
    "strip_bom_columns",
    "station_valid_end",
    # 常量
    "PAPER_RCPARAMS",
    "STATION_META",
    "STATION_ORDER",
    "NO_TIME_FEATURES",
    "BEST_CONFIGS",
    # Okabe-Ito 色盲友好调色板
    "OKABE_ITO",
    "OKABE_ITO_LIST",
    "CASE_STUDY_COLORS",
    # 旧版颜色常量（兼容）
    "ANOMALY_SHADE_COLOR",
    "ALARM_SHADE_COLOR",
    "EARTHQUAKE_LINE_COLOR",
    "FEATURE_COLORS",
    "TIME_FEATURE_COLOR",
    "OTHER_FEATURE_COLOR",
]
