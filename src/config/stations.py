"""站点配置模块"""

# 站点信息配置
STATION_CONFIG = {
    "Ganzi.TXT": {
        "name": "甘孜",
        "slug": "Ganzi",
        "location": "鲜水河断裂带",
        "lon": 100.02,
        "lat": 31.61,
        "valid_end": "2015-12-31",
        "note": "2015年后受地热开采影响，数据质量下降"
    },
    "GuzanHaizi.TXT": {
        "name": "姑咱海子",
        "slug": "GuzanHaizi",
        "location": "鲜水河断裂带",
        "lon": 102.18,
        "lat": 30.12,
        "valid_end": None,
        "note": None
    },
    "Zhaojue.TXT": {
        "name": "昭觉",
        "slug": "Zhaojue",
        "location": "则木河断裂带",
        "lon": 102.85,
        "lat": 28.00,
        "valid_end": None,
        "note": None
    },
    "Yanyuan.TXT": {
        "name": "盐源",
        "slug": "Yanyuan",
        "location": "安宁河断裂带",
        "lon": 101.51,
        "lat": 27.43,
        "valid_end": None,
        "note": None
    },
    "Panzhihua05.TXT": {
        "name": "攀枝花05井",
        "slug": "Panzhihua05",
        "location": "安宁河断裂带南段",
        "lon": 101.75,
        "lat": 26.48,
        "valid_end": "2023-12-31",
        "note": "2023年后井水不自流，氡值偏低"
    },
    "Xichang32.TXT": {
        "name": "西昌32井",
        "slug": "Xichang32",
        "location": "安宁河断裂带",
        "lon": 102.26,
        "lat": 27.85,
        "valid_end": None,
        "note": None
    }
}

# 站点名称列表
STATION_NAMES = [cfg["name"] for cfg in STATION_CONFIG.values()]

# 站点名称 <-> 文件名/slug 映射（统一文件命名出口）
STATION_SLUG_BY_NAME = {cfg["name"]: cfg["slug"] for cfg in STATION_CONFIG.values()}
STATION_NAME_BY_SLUG = {cfg["slug"]: cfg["name"] for cfg in STATION_CONFIG.values()}
STATION_RAW_FILENAME_BY_NAME = {cfg["name"]: filename for filename, cfg in STATION_CONFIG.items()}
STATION_RAW_FILENAME_BY_SLUG = {cfg["slug"]: filename for filename, cfg in STATION_CONFIG.items()}


def station_slug(station: str) -> str:
    """将站点标识归一化为文件/产物使用的英文 slug。

    说明：
    - 输入既可为站点中文名（如 "甘孜"），也可直接为 slug（如 "Ganzi"）
    - 输出始终为 slug（如 "Ganzi"）
    """
    station = str(station).strip()
    if not station:
        raise ValueError("station must be non-empty")

    if station in STATION_SLUG_BY_NAME:
        return STATION_SLUG_BY_NAME[station]
    if station in STATION_NAME_BY_SLUG:
        return station
    raise KeyError(f"Unknown station: {station}")


def station_raw_filename(station: str) -> str:
    """根据站点中文名或 slug 获取原始数据文件名（位于 data-Radon-222/）。"""
    slug = station_slug(station)
    return STATION_RAW_FILENAME_BY_SLUG[slug]

# 重点地震事件
MAJOR_EARTHQUAKES = {
    "汶川": {
        "date": "2008-05-12",
        "magnitude": 8.0,
        "lat": 31.0,
        "lon": 103.4
    },
    "芦山": {
        "date": "2013-04-20",
        "magnitude": 7.0,
        "lat": 30.3,
        "lon": 103.0
    },
    "泸定": {
        "date": "2022-09-05",
        "magnitude": 6.8,
        "lat": 29.6,
        "lon": 102.1
    }
}


# 标签策略参数 (可调整)
LABEL_STRATEGY = {
    # 影响半径：Dobrovolsky 经验式 R(M)=10^(0.43M) km；主文/主实验默认不截断（cap=None）
    'influence_radius_cap_km': None,
    'influence_radius_scale': 1.0,   # 影响半径缩放系数（默认不放大）

    # 前兆时间窗：仅供部分探索性脚本使用；主文的监督标签采用固定 pre-window
    'precursor_window_scale': 1.0,   # 前兆窗口缩放系数（默认不放大）
}


def calculate_earthquake_influence_radius(
    magnitude: float, scale: float = None, cap_km: float | None = None
) -> float:
    """
    计算地震影响半径（站点–地震关联半径）

    Dobrovolsky strain radius: R(M)=10^(0.43M) km
    默认采用上限截断：R'(M)=min(R(M), cap_km)

    Args:
        magnitude: 地震震级
        scale: 放大系数 (默认使用LABEL_STRATEGY配置)
        cap_km: 上限截断（km；默认使用LABEL_STRATEGY配置；None 表示不截断）
    """
    if scale is None:
        scale = LABEL_STRATEGY['influence_radius_scale']
    if cap_km is None:
        cap_km = LABEL_STRATEGY.get('influence_radius_cap_km', None)
    radius = 10 ** (0.43 * magnitude) * scale
    if cap_km is None:
        return radius
    return min(radius, float(cap_km))


def calculate_precursor_time_window(magnitude: float, scale: float = None) -> int:
    """
    计算前兆时间窗口 log₁₀ΔT = 0.042M + 0.92 (天) * scale

    Args:
        magnitude: 地震震级
        scale: 放大系数 (默认使用LABEL_STRATEGY配置)
    """
    if scale is None:
        scale = LABEL_STRATEGY['precursor_window_scale']
    log_dt = 0.042 * magnitude + 0.92
    return int(10 ** log_dt * scale)
