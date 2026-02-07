"""
异常检测模块
实现LOF和IForest等算法进行地震前兆异常检测
参考: Zhu et al., 2024 - Water Resources Research
"""

from .detectors import (
    LOFDetector,
    IForestDetector,
    detect_anomalies_lof,
    detect_anomalies_iforest
)

from .validation import (
    validate_prediction,
    merge_continuous_anomalies,
    compute_earthquake_metrics,
    print_earthquake_metrics
)

__all__ = [
    'LOFDetector',
    'IForestDetector',
    'detect_anomalies_lof',
    'detect_anomalies_iforest',
    'validate_prediction',
    'merge_continuous_anomalies',
    'compute_earthquake_metrics',
    'print_earthquake_metrics'
]
