"""评估指标模块"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from typing import Dict, Tuple


def find_optimal_threshold(
    labels: np.ndarray,
    predictions: np.ndarray,
    metric: str = 'f1'
) -> Tuple[float, float]:
    """
    寻找最优分类阈值

    Args:
        labels: 真实标签
        predictions: 预测概率
        metric: 优化目标 ('f1', 'ts', 'youden')

    Returns:
        (最优阈值, 最优分数)
    """
    best_threshold = 0.5
    best_score = 0

    # 搜索阈值范围 (对于不平衡数据，重点搜索低阈值区域)
    thresholds = np.concatenate([
        np.arange(0.01, 0.1, 0.01),   # 精细搜索低阈值
        np.arange(0.1, 0.5, 0.02),    # 中等搜索
        np.arange(0.5, 0.95, 0.05)    # 粗略搜索高阈值
    ])

    for thresh in thresholds:
        pred_binary = (predictions >= thresh).astype(int)

        if metric == 'f1':
            score = f1_score(labels, pred_binary, zero_division=0)
        elif metric == 'ts':
            # 威胁评分
            cm = confusion_matrix(labels, pred_binary)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                score = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0
            else:
                score = 0
        elif metric == 'youden':
            # Youden's J = Sensitivity + Specificity - 1
            rec = recall_score(labels, pred_binary, zero_division=0)
            cm = confusion_matrix(labels, pred_binary)
            if cm.shape == (2, 2):
                tn, fp, fn, tp = cm.ravel()
                spec = tn / (tn + fp) if (tn + fp) > 0 else 0
                score = rec + spec - 1
            else:
                score = rec - 1
        else:
            score = f1_score(labels, pred_binary, zero_division=0)

        if score > best_score:
            best_score = score
            best_threshold = thresh

    return best_threshold, best_score


def compute_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    threshold: float = None,
    find_best_threshold: bool = False
) -> Dict[str, float]:
    """
    计算评估指标

    Args:
        labels: 真实标签 (N,)
        predictions: 预测概率 (N,)
        threshold: 分类阈值 (None则自动寻找最优)
        find_best_threshold: 是否自动寻找最优阈值

    Returns:
        指标字典
    """
    # 自动寻找最优阈值
    if threshold is None or find_best_threshold:
        threshold, _ = find_optimal_threshold(labels, predictions, metric='f1')

    # 二值化预测
    pred_binary = (predictions >= threshold).astype(int)

    # 基本指标
    metrics = {
        'threshold': threshold,  # 记录使用的阈值
        'accuracy': accuracy_score(labels, pred_binary),
        'precision': precision_score(labels, pred_binary, zero_division=0),
        'recall': recall_score(labels, pred_binary, zero_division=0),  # POD
        'f1': f1_score(labels, pred_binary, zero_division=0),
    }

    # AUC
    if len(np.unique(labels)) > 1:
        metrics['auc'] = roc_auc_score(labels, predictions)
    else:
        metrics['auc'] = 0.5

    # 混淆矩阵指标
    cm = confusion_matrix(labels, pred_binary)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()

        # 虚报率 FAR = FP / (FP + TN)
        metrics['far'] = fp / (fp + tn) if (fp + tn) > 0 else 0

        # 漏报率 MAR = FN / (FN + TP)
        metrics['mar'] = fn / (fn + tp) if (fn + tp) > 0 else 0

        # 威胁评分 TS = TP / (TP + FP + FN)
        metrics['ts'] = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0

        # 命中率 POD (与recall相同)
        metrics['pod'] = metrics['recall']

    else:
        metrics['far'] = 0
        metrics['mar'] = 0
        metrics['ts'] = 0
        metrics['pod'] = 0

    return metrics


def print_metrics(metrics: Dict[str, float], prefix: str = "") -> None:
    """打印评估指标"""
    print(f"{prefix}评估指标:")
    if 'threshold' in metrics:
        print(f"  分类阈值 (Threshold): {metrics['threshold']:.4f}")
    print(f"  准确率 (Accuracy): {metrics['accuracy']:.4f}")
    print(f"  精确率 (Precision): {metrics['precision']:.4f}")
    print(f"  召回率 (Recall/POD): {metrics['recall']:.4f}")
    print(f"  F1分数: {metrics['f1']:.4f}")
    print(f"  AUC-ROC: {metrics['auc']:.4f}")
    print(f"  虚报率 (FAR): {metrics['far']:.4f}")
    print(f"  漏报率 (MAR): {metrics['mar']:.4f}")
    print(f"  威胁评分 (TS): {metrics['ts']:.4f}")
