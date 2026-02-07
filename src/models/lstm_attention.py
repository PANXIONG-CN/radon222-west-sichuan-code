"""方案A: LSTM-Attention模型"""

import torch
import torch.nn as nn
from typing import Tuple, Optional

from .base import BaseModel


class LSTMAttentionModel(BaseModel):
    """
    双向LSTM + 多头自注意力机制

    架构:
    Input(batch, seq_len, features)
      -> BiLSTM(hidden_size=256, num_layers=4)
      -> MultiHeadSelfAttention(heads=8)
      -> GlobalAveragePooling
      -> Classifier(hidden*2 -> hidden -> 1)
    """

    def __init__(self, config: dict):
        super().__init__(config)

        self.n_heads = config.get('n_heads', 8)

        # 双向LSTM
        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden_size,
            num_layers=self.num_layers,
            batch_first=True,
            dropout=self.dropout if self.num_layers > 1 else 0,
            bidirectional=True
        )

        # 多头自注意力
        self.attention = nn.MultiheadAttention(
            embed_dim=self.hidden_size * 2,
            num_heads=self.n_heads,
            dropout=self.dropout,
            batch_first=True
        )

        # 分类器
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.hidden_size * 2),
            nn.Linear(self.hidden_size * 2, self.hidden_size),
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
            attention_weights: (batch, seq_len, seq_len) 或 None
        """
        # LSTM编码
        lstm_out, _ = self.lstm(x)  # (B, T, H*2)

        # 自注意力
        attn_out, attn_weights = self.attention(
            lstm_out, lstm_out, lstm_out,
            need_weights=return_attention
        )  # (B, T, H*2), (B, T, T)

        # 全局平均池化
        context = attn_out.mean(dim=1)  # (B, H*2)

        # 分类
        logits = self.classifier(context)  # (B, 1)

        if return_attention:
            return logits, attn_weights
        return logits, None
