"""
对照窗口选择工具函数（论文绘图/分析复用）。

当前用途：
- Fig.9 explainability closure：为事件窗选择“同季节无震”对照窗锚点
- Fig.8 explainability：waterfall 局部解释同样需要一致的对照窗定义

设计原则（KISS/DRY）：
- 只抽取一处最小公共逻辑，避免脚本间对照窗选择规则漂移
"""

from __future__ import annotations

import pandas as pd


def pick_season_matched_control_anchor(
    station_eq_dates: pd.Series,
    *,
    event_anchor: pd.Timestamp,
    window_pre_days: int,
    window_post_days: int,
    data_start: pd.Timestamp,
    data_end: pd.Timestamp,
) -> pd.Timestamp:
    """为给定事件锚点选择同季节（同月同日）对照窗锚点。

    规则：
    - 固定同月同日（month/day）
    - 在数据范围内可用（保证完整窗口）
    - 该站关联的地震（M>=阈值由调用方预先筛选）在窗口内不存在
    - 候选年份按与事件年份距离由近到远搜索，避免主观挑选
    """

    station_eq_dates = pd.to_datetime(station_eq_dates).sort_values()

    month = int(event_anchor.month)
    day = int(event_anchor.day)
    event_year = int(event_anchor.year)

    def has_eq_in_window(anchor: pd.Timestamp) -> bool:
        start = anchor - pd.Timedelta(days=int(window_pre_days))
        end = anchor + pd.Timedelta(days=int(window_post_days))
        return bool(((station_eq_dates >= start) & (station_eq_dates <= end)).any())

    # 优先按“年份距离最近”确定对照窗，避免主观挑选。
    for offset in range(1, 51):
        for candidate_year in (event_year - offset, event_year + offset):
            try:
                anchor = pd.Timestamp(year=candidate_year, month=month, day=day)
            except ValueError:
                continue

            if anchor < data_start + pd.Timedelta(days=int(window_pre_days)):
                continue
            if anchor > data_end - pd.Timedelta(days=int(window_post_days)):
                continue
            if has_eq_in_window(anchor):
                continue
            return anchor

    raise RuntimeError("Failed to find a season-matched control window without associated earthquakes.")

