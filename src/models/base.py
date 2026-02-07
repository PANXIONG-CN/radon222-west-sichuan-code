"""模型基类"""

import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Tuple, Optional


class BaseModel(nn.Module, ABC):
    """所有模型的基类"""

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.input_size = len(config.get('feature_columns', []))
        self.hidden_size = config.get('hidden_size', 256)
        self.num_layers = config.get('num_layers', 4)
        self.dropout = config.get('dropout', 0.3)
        self.sequence_length = config.get('sequence_length', 60)

    @abstractmethod
    def forward(
        self,
        x: torch.Tensor,
        return_attention: bool = False
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        前向传播

        Args:
            x: 输入张量 (batch, seq_len, features)
            return_attention: 是否返回注意力权重

        Returns:
            (logits, attention_weights) 或 (logits, None)
        """
        pass

    def count_parameters(self) -> int:
        """统计可训练参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_attention_weights(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """获取注意力权重(用于可视化)"""
        self.eval()
        with torch.no_grad():
            _, attention = self.forward(x, return_attention=True)
        return attention

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(params={self.count_parameters():,})"
