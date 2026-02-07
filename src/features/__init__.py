"""
特征工程模块
提供多尺度比值特征、时间编码和PCA降维功能
"""

from .extended_features import (
    add_time_features,
    add_ratio_features,
    apply_pca,
    get_feature_sets,
    process_extended_features,
    create_feature_matrix
)

__all__ = [
    'add_time_features',
    'add_ratio_features',
    'apply_pca',
    'get_feature_sets',
    'process_extended_features',
    'create_feature_matrix'
]
