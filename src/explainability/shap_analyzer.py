"""SHAP可解释性分析模块"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from typing import List, Optional
from pathlib import Path


class SHAPAnalyzer:
    """SHAP可解释性分析"""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        feature_names: List[str]
    ):
        self.model = model
        self.device = device
        self.feature_names = feature_names
        self.model.eval()

    def _predict_fn(self, x: np.ndarray) -> np.ndarray:
        """SHAP需要的预测函数"""
        x_tensor = torch.FloatTensor(x).to(self.device)
        with torch.no_grad():
            outputs, _ = self.model(x_tensor)
            probs = torch.sigmoid(outputs).cpu().numpy()
        return probs.flatten()

    def compute_shap_values(
        self,
        data: np.ndarray,
        background_data: np.ndarray,
        n_background: int = 100
    ) -> np.ndarray:
        """
        计算SHAP值

        Args:
            data: 要解释的数据 (N, seq_len, features)
            background_data: 背景数据 (M, seq_len, features)
            n_background: 背景样本数量

        Returns:
            SHAP值 (N, seq_len, features)
        """
        # 选择背景样本
        if len(background_data) > n_background:
            idx = np.random.choice(len(background_data), n_background, replace=False)
            background = background_data[idx]
        else:
            background = background_data

        # 使用Kernel SHAP (兼容性更好)
        explainer = shap.KernelExplainer(
            self._predict_fn,
            background.reshape(len(background), -1)
        )

        # 计算SHAP值
        shap_values = explainer.shap_values(
            data.reshape(len(data), -1)
        )

        # 重塑为原始形状
        shap_values = shap_values.reshape(data.shape)

        return shap_values

    def compute_feature_importance(self, shap_values: np.ndarray) -> np.ndarray:
        """
        计算特征重要性 (平均SHAP值绝对值)

        Args:
            shap_values: (N, seq_len, features)

        Returns:
            特征重要性 (features,)
        """
        # 平均时间维度和样本维度
        importance = np.abs(shap_values).mean(axis=(0, 1))
        return importance

    def plot_feature_importance(
        self,
        shap_values: np.ndarray,
        save_path: Optional[Path] = None
    ):
        """绘制特征重要性图"""
        importance = self.compute_feature_importance(shap_values)

        # 排序
        idx = np.argsort(importance)[::-1]
        sorted_features = [self.feature_names[i] for i in idx]
        sorted_importance = importance[idx]

        fig, ax = plt.subplots(figsize=(10, 6))
        y_pos = np.arange(len(sorted_features))
        ax.barh(y_pos, sorted_importance, color='steelblue')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sorted_features)
        ax.invert_yaxis()
        ax.set_xlabel('Mean |SHAP value|')
        ax.set_title('Feature Importance for Earthquake Precursor Detection')

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def plot_temporal_shap(
        self,
        shap_values: np.ndarray,
        sample_idx: int = 0,
        save_path: Optional[Path] = None
    ):
        """绘制时间-特征SHAP热图"""
        sample_shap = shap_values[sample_idx]  # (seq_len, features)

        fig, ax = plt.subplots(figsize=(14, 8))
        im = ax.imshow(sample_shap.T, aspect='auto', cmap='RdBu_r')

        ax.set_xlabel('Time Steps (days before prediction)')
        ax.set_ylabel('Features')
        ax.set_yticks(range(len(self.feature_names)))
        ax.set_yticklabels(self.feature_names)
        ax.set_title('SHAP Value Heatmap')

        plt.colorbar(im, ax=ax, label='SHAP value')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
