"""
异常检测器实现
包含LOF和IForest算法

参考: Zhu et al., 2024 - Anomaly Detection Using Machine Learning in Hydrochemical Data
"""

import numpy as np
import pandas as pd
from sklearn.neighbors import LocalOutlierFactor
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Dict, List, Optional, Union
from abc import ABC, abstractmethod


class BaseDetector(ABC):
    """异常检测器基类"""

    def __init__(self, contamination: float = 0.1, random_state: int = 42):
        """
        Args:
            contamination: 异常比例P，论文推荐0.08-0.1
            random_state: 随机种子
        """
        self.contamination = contamination
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.is_fitted = False

    @abstractmethod
    def fit(self, X: np.ndarray) -> 'BaseDetector':
        """训练检测器"""
        pass

    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测异常标签 (-1: 异常, 1: 正常)"""
        pass

    @abstractmethod
    def get_anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """获取异常分数"""
        pass

    def fit_predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """训练并预测"""
        self.fit(X)
        predictions = self.predict(X)
        scores = self.get_anomaly_scores(X)
        return predictions == -1, scores  # True表示异常

    def add_time_features(
        self,
        df: pd.DataFrame,
        date_column: str = 'date'
    ) -> pd.DataFrame:
        """
        添加时间特征（论文关键发现：时间特征显著提升预测性能）

        Args:
            df: 数据框
            date_column: 日期列名

        Returns:
            添加时间特征后的数据框
        """
        df = df.copy()
        df['year'] = df[date_column].dt.year
        df['month'] = df[date_column].dt.month
        df['day_of_year'] = df[date_column].dt.dayofyear
        return df


class LOFDetector(BaseDetector):
    """
    Local Outlier Factor检测器

    论文结论: LOF在地震预测中表现最佳，R-score可达0.6+
    """

    def __init__(
        self,
        contamination: float = 0.1,
        n_neighbors: int = 20,
        random_state: int = 42
    ):
        """
        Args:
            contamination: 异常比例P
            n_neighbors: 近邻数k
            random_state: 随机种子
        """
        super().__init__(contamination, random_state)
        self.n_neighbors = n_neighbors
        self.model = None
        self._X_train = None

    def fit(self, X: np.ndarray) -> 'LOFDetector':
        """训练LOF检测器"""
        X_scaled = self.scaler.fit_transform(X)
        self._X_train = X_scaled

        # LOF不支持novelty模式下的fit_predict，所以直接用非novelty模式
        self.model = LocalOutlierFactor(
            n_neighbors=self.n_neighbors,
            contamination=self.contamination,
            novelty=False
        )
        # 直接fit_predict来获取训练数据的结果
        self._train_predictions = self.model.fit_predict(X_scaled)
        self._train_scores = -self.model.negative_outlier_factor_
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测异常标签"""
        if not self.is_fitted:
            raise ValueError("检测器未训练，请先调用fit方法")

        # 对于训练数据，返回缓存的结果
        X_scaled = self.scaler.transform(X)
        if np.array_equal(X_scaled, self._X_train):
            return self._train_predictions

        # 对于新数据，需要使用novelty模式
        model_novelty = LocalOutlierFactor(
            n_neighbors=self.n_neighbors,
            contamination=self.contamination,
            novelty=True
        )
        model_novelty.fit(self._X_train)
        return model_novelty.predict(X_scaled)

    def get_anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """获取异常分数（越高越异常）"""
        if not self.is_fitted:
            raise ValueError("检测器未训练，请先调用fit方法")

        X_scaled = self.scaler.transform(X)
        if np.array_equal(X_scaled, self._X_train):
            return self._train_scores

        # 对于新数据
        model_novelty = LocalOutlierFactor(
            n_neighbors=self.n_neighbors,
            contamination=self.contamination,
            novelty=True
        )
        model_novelty.fit(self._X_train)
        return -model_novelty.decision_function(X_scaled)


class IForestDetector(BaseDetector):
    """
    Isolation Forest检测器

    论文结论: IForest整体表现稳定，是LOF的良好替代
    """

    def __init__(
        self,
        contamination: float = 0.1,
        n_estimators: int = 100,
        random_state: int = 42
    ):
        """
        Args:
            contamination: 异常比例P
            n_estimators: 树的数量
            random_state: 随机种子
        """
        super().__init__(contamination, random_state)
        self.n_estimators = n_estimators
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1
        )

    def fit(self, X: np.ndarray) -> 'IForestDetector':
        """训练IForest检测器"""
        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled)
        self.is_fitted = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测异常标签"""
        if not self.is_fitted:
            raise ValueError("检测器未训练，请先调用fit方法")
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)

    def get_anomaly_scores(self, X: np.ndarray) -> np.ndarray:
        """获取异常分数（越高越异常）"""
        if not self.is_fitted:
            raise ValueError("检测器未训练，请先调用fit方法")
        X_scaled = self.scaler.transform(X)
        # decision_function返回越高表示越正常，取负号
        return -self.model.decision_function(X_scaled)


def detect_anomalies_lof(
    df: pd.DataFrame,
    features: List[str],
    contamination: float = 0.1,
    n_neighbors: int = 20,
    add_time_features: bool = True
) -> Tuple[np.ndarray, np.ndarray, LOFDetector]:
    """
    使用LOF检测异常的便捷函数

    Args:
        df: 数据框，必须包含'date'列
        features: 用于检测的特征列名
        contamination: 异常比例P
        n_neighbors: 近邻数
        add_time_features: 是否添加时间特征

    Returns:
        (is_anomaly: bool数组, anomaly_scores: float数组, detector: 检测器实例)
    """
    df_work = df.copy()

    # 添加时间特征
    if add_time_features and 'date' in df_work.columns:
        df_work['year'] = df_work['date'].dt.year
        df_work['month'] = df_work['date'].dt.month
        df_work['day_of_year'] = df_work['date'].dt.dayofyear
        feature_cols = features + ['year', 'month', 'day_of_year']
    else:
        feature_cols = features

    # 处理缺失值
    valid_mask = df_work[feature_cols].notna().all(axis=1)
    X = df_work.loc[valid_mask, feature_cols].values

    # 创建并训练检测器
    detector = LOFDetector(
        contamination=contamination,
        n_neighbors=n_neighbors
    )

    is_anomaly, scores = detector.fit_predict(X)

    # 将结果映射回原始数据框的索引
    full_anomaly = np.zeros(len(df), dtype=bool)
    full_scores = np.full(len(df), np.nan)
    full_anomaly[valid_mask] = is_anomaly
    full_scores[valid_mask] = scores

    return full_anomaly, full_scores, detector


def detect_anomalies_iforest(
    df: pd.DataFrame,
    features: List[str],
    contamination: float = 0.1,
    n_estimators: int = 100,
    add_time_features: bool = True,
    random_state: int = 42
) -> Tuple[np.ndarray, np.ndarray, IForestDetector]:
    """
    使用Isolation Forest检测异常的便捷函数

    Args:
        df: 数据框，必须包含'date'列
        features: 用于检测的特征列名
        contamination: 异常比例P
        n_estimators: 树的数量
        add_time_features: 是否添加时间特征
        random_state: 随机种子

    Returns:
        (is_anomaly: bool数组, anomaly_scores: float数组, detector: 检测器实例)
    """
    df_work = df.copy()

    # 添加时间特征
    if add_time_features and 'date' in df_work.columns:
        df_work['year'] = df_work['date'].dt.year
        df_work['month'] = df_work['date'].dt.month
        df_work['day_of_year'] = df_work['date'].dt.dayofyear
        feature_cols = features + ['year', 'month', 'day_of_year']
    else:
        feature_cols = features

    # 处理缺失值
    valid_mask = df_work[feature_cols].notna().all(axis=1)
    X = df_work.loc[valid_mask, feature_cols].values

    # 创建并训练检测器
    detector = IForestDetector(
        contamination=contamination,
        n_estimators=n_estimators,
        random_state=random_state
    )

    is_anomaly, scores = detector.fit_predict(X)

    # 将结果映射回原始数据框的索引
    full_anomaly = np.zeros(len(df), dtype=bool)
    full_scores = np.full(len(df), np.nan)
    full_anomaly[valid_mask] = is_anomaly
    full_scores[valid_mask] = scores

    return full_anomaly, full_scores, detector
