"""通用训练器模块"""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts
import numpy as np
from pathlib import Path
from tqdm import tqdm
import json
from typing import Dict, Optional, Tuple

from ..models.base import BaseModel
from ..losses.focal_loss import FocalLoss
from .metrics import compute_metrics, print_metrics


class EarlyStopping:
    """早停机制"""

    def __init__(self, patience: int = 10, mode: str = 'min', min_delta: float = 0.0):
        self.patience = patience
        self.mode = mode
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_model_state = None

    def __call__(self, score: float, model: nn.Module) -> bool:
        if self.mode == 'min':
            score = -score

        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(model)
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.save_checkpoint(model)
            self.counter = 0

        return self.early_stop

    def save_checkpoint(self, model: nn.Module):
        self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    def load_best_model(self, model: nn.Module) -> nn.Module:
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)
        return model


class Trainer:
    """通用训练器"""

    def __init__(
        self,
        model: BaseModel,
        config: Dict,
        device: torch.device,
        output_dir: Optional[Path] = None
    ):
        self.model = model.to(device)
        self.device = device
        self.config = config
        self.output_dir = Path(output_dir) if output_dir else None

        # Focal Loss
        self.criterion = FocalLoss(
            alpha=config.get('focal_alpha', 0.75),
            gamma=config.get('focal_gamma', 2.0)
        )

        # 优化器
        self.optimizer = AdamW(
            model.parameters(),
            lr=config.get('learning_rate', 1e-4),
            weight_decay=config.get('weight_decay', 0.01)
        )

        # 学习率调度
        self.scheduler = CosineAnnealingWarmRestarts(
            self.optimizer,
            T_0=10,
            T_mult=2
        )

        # 早停 - 使用AUC而非loss (mode='max'表示AUC越大越好)
        early_stop_metric = config.get('early_stop_metric', 'auc')  # 'auc' or 'loss'
        self.early_stop_metric = early_stop_metric
        self.early_stopping = EarlyStopping(
            patience=config.get('patience', 15),
            mode='max' if early_stop_metric == 'auc' else 'min'
        )

        # 混合精度训练
        self.scaler = torch.amp.GradScaler('cuda')

        # 梯度累积
        self.gradient_accumulation_steps = config.get('gradient_accumulation', 1)

        # 历史记录
        self.history = {'train_loss': [], 'val_loss': [], 'val_metrics': []}

    def train_epoch(self, train_loader: DataLoader) -> float:
        """训练一个epoch"""
        self.model.train()
        total_loss = 0
        self.optimizer.zero_grad()

        pbar = tqdm(train_loader, desc='Training', leave=False)
        for i, (batch_x, batch_y) in enumerate(pbar):
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)

            # 混合精度前向
            with torch.amp.autocast('cuda'):
                outputs, _ = self.model(batch_x)
                loss = self.criterion(outputs, batch_y)
                loss = loss / self.gradient_accumulation_steps

            # 反向传播
            self.scaler.scale(loss).backward()

            if (i + 1) % self.gradient_accumulation_steps == 0:
                # 梯度裁剪
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)

                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

            total_loss += loss.item() * self.gradient_accumulation_steps
            pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        return total_loss / len(train_loader)

    def validate(self, val_loader: DataLoader) -> Tuple[float, Dict[str, float]]:
        """验证"""
        self.model.eval()
        all_preds = []
        all_labels = []
        total_loss = 0

        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                outputs, _ = self.model(batch_x)
                loss = self.criterion(outputs, batch_y)

                total_loss += loss.item()
                all_preds.extend(torch.sigmoid(outputs).cpu().numpy().flatten())
                all_labels.extend(batch_y.cpu().numpy().flatten())

        val_loss = total_loss / len(val_loader)
        metrics = compute_metrics(np.array(all_labels), np.array(all_preds))
        metrics['loss'] = val_loss

        return val_loss, metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        epochs: int = None
    ) -> Dict:
        """训练模型"""
        epochs = epochs or self.config.get('epochs', 100)

        print(f"\n开始训练 {self.model.__class__.__name__}")
        print(f"  参数量: {self.model.count_parameters():,}")
        print(f"  设备: {self.device}")
        print(f"  训练批次: {len(train_loader)}")
        print(f"  验证批次: {len(val_loader)}")

        for epoch in range(epochs):
            # 训练
            train_loss = self.train_epoch(train_loader)

            # 验证
            val_loss, val_metrics = self.validate(val_loader)

            # 学习率调度
            self.scheduler.step()

            # 记录
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_metrics'].append(val_metrics)

            # 日志
            print(f"Epoch {epoch+1}/{epochs}: "
                  f"Train Loss={train_loss:.4f}, "
                  f"Val Loss={val_loss:.4f}, "
                  f"AUC={val_metrics['auc']:.4f}, "
                  f"POD={val_metrics['recall']:.4f}, "
                  f"TS={val_metrics['ts']:.4f}")

            # 早停检查 (使用AUC或loss)
            early_stop_score = val_metrics['auc'] if self.early_stop_metric == 'auc' else val_loss
            if self.early_stopping(early_stop_score, self.model):
                print(f"Early stopping at epoch {epoch+1} (best {self.early_stop_metric})")
                break

        # 加载最佳模型
        self.model = self.early_stopping.load_best_model(self.model)

        return self.history

    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """评估模型"""
        val_loss, metrics = self.validate(test_loader)
        print_metrics(metrics, prefix="\n测试集")
        return metrics

    def save_model(self, path: Path):
        """保存模型"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'history': self.history
        }, path)
        print(f"模型已保存: {path}")

    def save_results(self, metrics: Dict, path: Path):
        """保存结果"""
        results = {
            'config': self.config,
            'metrics': {k: float(v) for k, v in metrics.items()},
            'history': {
                'train_loss': [float(x) for x in self.history['train_loss']],
                'val_loss': [float(x) for x in self.history['val_loss']],
            }
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"结果已保存: {path}")
