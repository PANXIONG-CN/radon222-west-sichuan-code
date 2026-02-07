"""模型模块"""

from .base import BaseModel
from .lstm_attention import LSTMAttentionModel
from .transformer import RadonTransformer
from .cnn_lstm_attention import HybridCNNLSTMAttention

__all__ = [
    'BaseModel',
    'LSTMAttentionModel',
    'RadonTransformer',
    'HybridCNNLSTMAttention'
]


def create_model(model_name: str, config: dict) -> BaseModel:
    """
    创建模型

    Args:
        model_name: 模型名称 ('lstm_attention', 'transformer', 'cnn_lstm_attention')
        config: 配置字典

    Returns:
        模型实例
    """
    models = {
        'lstm_attention': LSTMAttentionModel,
        'transformer': RadonTransformer,
        'cnn_lstm_attention': HybridCNNLSTMAttention,
        'hybrid': HybridCNNLSTMAttention  # 别名
    }

    if model_name not in models:
        raise ValueError(f"未知模型: {model_name}, 可选: {list(models.keys())}")

    return models[model_name](config)
