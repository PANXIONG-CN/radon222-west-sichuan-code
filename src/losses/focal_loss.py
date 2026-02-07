"""Focal Loss实现"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    Focal Loss for 类别不平衡问题

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    Args:
        alpha: 正类权重, 默认0.75 (正类稀少时增大)
        gamma: 聚焦参数, 默认2.0 (越大越关注难样本)
        reduction: 'mean', 'sum', 或 'none'
    """

    def __init__(
        self,
        alpha: float = 0.75,
        gamma: float = 2.0,
        reduction: str = 'mean'
    ):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Args:
            inputs: (batch, 1) logits (未经sigmoid)
            targets: (batch, 1) 标签 (0或1)

        Returns:
            损失值
        """
        # Sigmoid获取概率
        p = torch.sigmoid(inputs)

        # 计算BCE
        bce_loss = F.binary_cross_entropy_with_logits(
            inputs, targets, reduction='none'
        )

        # 计算pt (正确分类的概率)
        p_t = p * targets + (1 - p) * (1 - targets)

        # 计算alpha_t
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)

        # 计算focal权重
        focal_weight = alpha_t * (1 - p_t) ** self.gamma

        # 加权损失
        focal_loss = focal_weight * bce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss
