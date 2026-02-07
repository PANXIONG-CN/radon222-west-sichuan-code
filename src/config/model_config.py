"""模型配置模块"""

# 优化配置 (防过拟合 + 适配RTX 5090)
MODEL_CONFIG = {
    # 序列配置
    'sequence_length': 60,       # 输入序列长度(天)
    'prediction_window': 30,     # 预测窗口(天)

    # 模型配置 - 适中规模防止过拟合
    'hidden_size': 256,          # 512 -> 256 (减小防过拟合)
    'num_layers': 4,             # 6 -> 4 (减小防过拟合)
    'n_heads': 8,                # 16 -> 8
    'dropout': 0.5,              # 0.3 -> 0.5 (增强正则化)

    # 训练配置
    'batch_size': 512,           # 1024 -> 512 (更稳定训练)
    'learning_rate': 1e-4,       # 2e-4 -> 1e-4 (更保守)
    'weight_decay': 0.05,        # 0.01 -> 0.05 (增强L2正则化)
    'epochs': 100,
    'patience': 20,              # 15 -> 20 (给AUC早停更多耐心)

    # 早停配置
    'early_stop_metric': 'auc',  # 使用AUC早停而非loss

    # 震级阈值
    'min_magnitude': 4.0,

    # Focal Loss - 提高正类权重
    'focal_alpha': 0.85,         # 0.75 -> 0.85 更重视正类
    'focal_gamma': 2.0,          # 聚焦参数

    # 特征列 (优化后 - 删除高相关冗余特征)
    # 原14特征 -> 7核心特征
    # 删除: value(与zscore完全相关), mean_7d/mean_15d/mean_30d(与zscore>0.97相关)
    # 删除: residual_zscore(与residual_15d完全相关), std_7d(与std_15d>0.82相关)
    # 删除: hurst_30d(100%缺失)
    'feature_columns': [
        'zscore',                # Z-score (代表原始值趋势)
        'residual_15d',          # 15天残差 (短期异常)
        'std_15d',               # 15天标准差 (中期波动)
        'std_30d',               # 30天标准差 (长期波动)
        'daily_change_rate',     # 日变化率 (瞬时变化)
        'hurst_60d',             # 60天Hurst指数 (记忆性)
        'hurst_90d'              # 90天Hurst指数 (长期记忆性)
    ],

    # 是否使用PCA降维
    'use_pca': False,
    'pca_components': 5,

    # 随机种子
    'seed': 42
}

# LSTM-Attention模型配置
LSTM_ATTENTION_CONFIG = {
    **MODEL_CONFIG,
    'model_name': 'lstm_attention',
    'bidirectional': True,
}

# Transformer模型配置
TRANSFORMER_CONFIG = {
    **MODEL_CONFIG,
    'model_name': 'transformer',
    'd_model': 256,              # 匹配hidden_size
    'dim_feedforward': 1024,     # 减小防过拟合
}

# CNN-LSTM-Attention混合模型配置
HYBRID_CONFIG = {
    **MODEL_CONFIG,
    'model_name': 'cnn_lstm_attention',
    'conv_channels': [64, 128],  # 减小防过拟合
    'kernel_sizes': [3, 5, 7],
}

# 数据划分配置 (时间序列)
DATA_SPLIT_CONFIG = {
    'train_end': '2012-12-31',    # 训练集截止
    'val_end': '2018-12-31',      # 验证集截止
    # 测试集: 2019-01-01 之后
}
