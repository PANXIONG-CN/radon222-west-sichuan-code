"""方案C: CNN+LSTM+Attention混合模型(核心模型)"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

from .base import BaseModel


class MultiScaleCNN(nn.Module):
    """多尺度CNN特征提取"""

    def __init__(self, in_channels: int, out_channels: int = 128, kernel_sizes: list = [3, 5, 7]):
        super().__init__()

        self.conv_layers = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(in_channels, out_channels // 2, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(out_channels // 2),
                nn.GELU(),
                nn.Conv1d(out_channels // 2, out_channels, kernel_size=k, padding=k // 2),
                nn.BatchNorm1d(out_channels),
                nn.GELU()
            )
            for k in kernel_sizes
        ])

        # 融合多尺度特征
        self.fusion = nn.Sequential(
            nn.Conv1d(out_channels * len(kernel_sizes), out_channels * 2, kernel_size=1),
            nn.BatchNorm1d(out_channels * 2),
            nn.GELU()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, features)

        Returns:
            (batch, seq_len, out_channels*2)
        """
        x = x.transpose(1, 2)  # (B, F, T)

        # 多尺度卷积
        conv_outputs = [conv(x) for conv in self.conv_layers]

        # 拼接
        x = torch.cat(conv_outputs, dim=1)  # (B, out*3, T)

        # 融合
        x = self.fusion(x)  # (B, out*2, T)

        return x.transpose(1, 2)  # (B, T, out*2)


class TemporalAttention(nn.Module):
    """时间注意力层"""

    def __init__(self, hidden_size: int):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, hidden)

        Returns:
            context: (batch, hidden)
            attention_weights: (batch, seq_len)
        """
        # 计算注意力权重
        attn_weights = self.attention(x)  # (B, T, 1)
        attn_weights = F.softmax(attn_weights, dim=1)

        # 加权聚合
        context = (x * attn_weights).sum(dim=1)  # (B, hidden)

        return context, attn_weights.squeeze(-1)


class FeatureAttention(nn.Module):
    """特征注意力层"""

    def __init__(self, hidden_size: int):
        super().__init__()

        self.attention = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, hidden_size),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, hidden)

        Returns:
            (batch, hidden) 特征加权后的向量
        """
        # 计算特征注意力权重
        attn_weights = self.attention(x)  # (B, hidden)

        # 特征加权
        return x * attn_weights


class HybridCNNLSTMAttention(BaseModel):
    """
    CNN特征提取 + LSTM时序建模 + 层级注意力

    架构:
    Input(batch, seq_len, features)
      -> MultiScaleCNN (多尺度特征提取)
      -> BiLSTM (时序建模)
      -> TemporalAttention (时间注意力)
      -> FeatureAttention (特征注意力)
      -> Classifier

    这是本研究的核心模型，充分利用RTX 5090的32GB显存
    """

    def __init__(self, config: dict):
        super().__init__(config)

        self.conv_channels = config.get('conv_channels', [64, 128])
        self.kernel_sizes = config.get('kernel_sizes', [3, 5, 7])

        # 多尺度CNN特征提取
        self.cnn = MultiScaleCNN(
            in_channels=self.input_size,
            out_channels=self.conv_channels[-1],
            kernel_sizes=self.kernel_sizes
        )

        # CNN输出维度
        cnn_out_dim = self.conv_channels[-1] * 2

        # 双向LSTM
        self.lstm = nn.LSTM(
            input_size=cnn_out_dim,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0,
            bidirectional=True
        )

        lstm_out_dim = self.hidden_size * 2

        # 时间注意力
        self.temporal_attention = TemporalAttention(lstm_out_dim)

        # 特征注意力
        self.feature_attention = FeatureAttention(lstm_out_dim)

        # 分类器
        self.classifier = nn.Sequential(
            nn.LayerNorm(lstm_out_dim),
            nn.Linear(lstm_out_dim, self.hidden_size),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden_size, 1)
        )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for name, param in self.named_parameters():
            if 'weight' in name:
                if 'lstm' in name:
                    nn.init.orthogonal_(param)
                elif len(param.shape) >= 2:
                    nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)

    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        前向传播

        Args:
            x: (batch, seq_len, features)
            return_attention: 是否返回注意力权重

        Returns:
            logits: (batch, 1)
            attention_weights: (batch, seq_len) 时间注意力权重
        """
        # CNN特征提取
        cnn_out = self.cnn(x)  # (B, T, cnn_out)

        # LSTM时序建模
        lstm_out, _ = self.lstm(cnn_out)  # (B, T, H*2)

        # 时间注意力
        context, temporal_attn = self.temporal_attention(lstm_out)  # (B, H*2), (B, T)

        # 特征注意力
        context = self.feature_attention(context)  # (B, H*2)

        # 分类
        logits = self.classifier(context)  # (B, 1)

        if return_attention:
            return logits, temporal_attn
        return logits, None
