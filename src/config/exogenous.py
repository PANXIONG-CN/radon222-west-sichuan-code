"""外源协变量配置（降雨/水文）"""

from __future__ import annotations

from typing import Dict, List


# 降雨：水氡站 ≤100 km 的气象站号（来自原始数据目录中的 info.md）
RAIN_STATION_IDS_BY_RADON_STATION: Dict[str, List[str]] = {
    "甘孜": ["56146", "56158", "56251", "56152"],
    "姑咱海子": [
        "56374",
        "56371",
        "56278",
        "56273",
        "56279",
        "56373",
        "56287",
        "56263",
        "56280",
        "56376",
        "56178",
        "56378",
    ],
    "西昌32井": [
        "56571",
        "56569",
        "56478",
        "56580",
        "56479",
        "56575",
        "56474",
        "56565",
        "56475",
        "56459",
        "56584",
        "56578",
    ],
    "盐源": ["56565", "56459", "56569", "56567", "56670", "56665", "56571", "56664", "56666"],
    "昭觉": [
        "56479",
        "56580",
        "56487",
        "56584",
        "56478",
        "56571",
        "56575",
        "56485",
        "56475",
        "56489",
        "56474",
        "56569",
    ],
    "攀枝花05井": [
        "56674",
        "56666",
        "56665",
        "56669",
        "56664",
        "56671",
        "56670",
        "56763",
        "56675",
        "56761",
    ],
}


# 水文：英文镜像目录下的相对路径（data-exogenous/20251229_joint_fund_fluid_data/）
HYDROLOGY_SPECS_BY_RADON_STATION: Dict[str, List[dict]] = {
    "甘孜": [
        {
            "path": "hydrology/ganzi_spring_water_temperature_daily.txt",
            "column": "spring_water_temperature",
            "aggregation": "daily_mean",
        }
    ],
    "姑咱海子": [
        {
            "path": "hydrology/guzanhaizi_spring_conductivity_daily.txt",
            "column": "spring_conductivity",
            "aggregation": "daily_mean",
        }
    ],
    "昭觉": [
        {
            "path": "hydrology/zhaojue_station_water_temperature_daily.txt",
            "column": "station_water_temperature",
            "aggregation": "daily_mean",
        }
    ],
    "盐源": [
        {
            "path": "hydrology/yanyuan_station_water_temperature_hourly.txt",
            "column": "station_water_temperature",
            "aggregation": "daily_mean",
        },
        {
            "path": "hydrology/yanyuan_station_water_level_hourly.dig",
            "column": "station_water_level",
            "aggregation": "daily_mean",
        },
    ],
    "攀枝花05井": [
        {
            "path": "hydrology/panzhihua05_well_water_temperature_hourly.txt",
            "column": "well_water_temperature",
            "aggregation": "daily_mean",
        },
        {
            "path": "hydrology/panzhihua05_well_water_level_hourly.txt",
            "column": "well_water_level",
            "aggregation": "daily_mean",
        },
    ],
    "西昌32井": [
        {
            "path": "hydrology/xichang32_well_water_level_hourly.txt",
            "column": "well_water_level",
            "aggregation": "daily_mean",
        },
        {
            "path": "hydrology/xichang32_well_conductivity_daily.txt",
            "column": "well_conductivity",
            "aggregation": "daily_mean",
        },
        {
            "path": "hydrology/xichang32_well_water_temperature_mid_hourly.txt",
            "column": "well_water_temperature_mid",
            "aggregation": "daily_mean",
        },
        {
            "path": "hydrology/xichang32_well_water_temperature_deep_hourly.txt",
            "column": "well_water_temperature_deep",
            "aggregation": "daily_mean",
        },
    ],
}
