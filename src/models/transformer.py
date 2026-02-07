"""方案B: Transformer时序模型"""

import torch
import torch.nn as nn
import math
from typing import Tuple, Optional

from .base import BaseModel


class PositionalEncoding(nn.Module):
    """可学习的位置编码"""

    def __init__(self, d_model: int, max_len: int = 100, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        # 可学习的位置编码
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, d_model)
        """
        seq_len = x.size(1)
        x = x + self.pos_embedding[:, :seq_len, :]
        return self.dropout(x)


class RadonTransformer(BaseModel):
    """
    Transformer时序分类模型

    架构:
    Input(batch, seq_len, features)
      -> LinearProjection(features -> d_model)
      -> PositionalEncoding
      -> [CLS] token
      -> TransformerEncoder(layers=4, heads=8)
      -> [CLS] token pooling
      -> Classifier
    """

    def __init__(self, config: dict):
        super().__init__(config)

        self.d_model = config.get('d_model', 256)
        self.n_heads = config.get('n_heads', 8)
        self.dim_feedforward = config.get('dim_feedforward', 1024)

        # 输入投影
        self.input_projection = nn.Linear(self.input_size, self.d_model)

        # [CLS] token
        self.cls_token = nn.Parameter(torch.randn(1, 1, self.d_model))

        # 位置编码
        self.pos_encoding = PositionalEncoding(
            self.d_model,
            max_len=self.sequence_length + 1,
            dropout=self.dropout
        )

        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=self.n_heads,
            dim_feedforward=self.dim_feedforward,
            dropout=self.dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True  # Pre-LN
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=self.num_layers
        )

        # 分类头
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.d_model),
            nn.Linear(self.d_model, self.d_model // 2),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.d_model // 2, 1)
        )

        # 初始化权重
        self._init_weights()

    def _init_weights(self):
        """初始化权重"""
        for name, param in self.named_parameters():
            if 'weight' in name and len(param.shape) >= 2:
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
            return_attention: 是否返回注意力权重(Transformer不直接返回)

        Returns:
            logits: (batch, 1)
            attention_weights: None (Transformer不易提取单一注意力)
        """
        B = x.shape[0]

        # 投影
        x = self.input_projection(x)  # (B, T, d_model)

        # 添加CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, T+1, d_model)

        # 位置编码
        x = self.pos_encoding(x)

        # Transformer编码
        x = self.transformer(x)  # (B, T+1, d_model)

        # 取CLS token输出
        cls_output = x[:, 0]  # (B, d_model)

        # 分类
        logits = self.classifier(cls_output)  # (B, 1)

        # Transformer的注意力权重较难提取，返回None
        return logits, None
