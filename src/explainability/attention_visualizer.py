"""Attention可视化模块"""

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Optional, List
from pathlib import Path


class AttentionVisualizer:
    """注意力权重可视化"""

    def __init__(self, model: torch.nn.Module, device: torch.device):
        self.model = model
        self.device = device

    def get_attention_weights(self, x: torch.Tensor) -> np.ndarray:
        """获取注意力权重"""
        self.model.eval()
        with torch.no_grad():
            x = x.to(self.device)
            _, attention = self.model(x, return_attention=True)
            if attention is not None:
                return attention.cpu().numpy()
        return None

    def plot_temporal_attention(
        self,
        x: torch.Tensor,
        sample_idx: int = 0,
        title: str = "Temporal Attention Weights",
        save_path: Optional[Path] = None
    ):
        """绘制时间注意力权重"""
        attention = self.get_attention_weights(x)

        if attention is None:
            print("模型不支持注意力可视化")
            return

        weights = attention[sample_idx]  # (seq_len,)

        fig, ax = plt.subplots(figsize=(14, 4))
        ax.bar(range(len(weights)), weights, color='steelblue', alpha=0.8)

        ax.set_xlabel('Time Steps (days)')
        ax.set_ylabel('Attention Weight')
        ax.set_title(title)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def plot_attention_heatmap(
        self,
        x: torch.Tensor,
        feature_names: List[str],
        save_path: Optional[Path] = None
    ):
        """绘制注意力热图(多样本)"""
        attention = self.get_attention_weights(x)

        if attention is None or len(attention.shape) < 2:
            print("模型不支持注意力热图")
            return

        fig, ax = plt.subplots(figsize=(14, 8))
        im = ax.imshow(attention, aspect='auto', cmap='viridis')

        ax.set_xlabel('Time Steps')
        ax.set_ylabel('Samples')
        ax.set_title('Attention Weights Heatmap')

        plt.colorbar(im, ax=ax, label='Attention Weight')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()

    def analyze_earthquake_case(
        self,
        x: torch.Tensor,
        eq_name: str,
        days_before: int,
        save_path: Optional[Path] = None
    ):
        """分析特定地震案例的注意力"""
        attention = self.get_attention_weights(x.unsqueeze(0))

        if attention is None:
            print(f"无法分析{eq_name}地震案例")
            return

        weights = attention[0]

        fig, ax = plt.subplots(figsize=(14, 5))

        # 绘制注意力权重
        colors = ['red' if i >= len(weights) - days_before else 'steelblue'
                  for i in range(len(weights))]
        ax.bar(range(len(weights)), weights, color=colors, alpha=0.8)

        # 标记地震时间
        ax.axvline(x=len(weights) - 1, color='red', linestyle='--',
                   label='Earthquake Date', linewidth=2)

        ax.set_xlabel('Days')
        ax.set_ylabel('Attention Weight')
        ax.set_title(f'{eq_name} Earthquake: Temporal Attention Analysis')
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.close()
