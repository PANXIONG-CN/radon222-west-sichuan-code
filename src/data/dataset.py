"""PyTorch数据集模块"""

import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import Dict, List, Tuple, Optional


class RadonDataset(Dataset):
    """水氡时序数据集"""

    def __init__(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        augment: bool = False
    ):
        """
        Args:
            features: 特征数组 (N, seq_len, n_features)
            labels: 标签数组 (N,)
            augment: 是否进行数据增强
        """
        self.features = torch.FloatTensor(features)
        self.labels = torch.FloatTensor(labels).unsqueeze(1)
        self.augment = augment

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.features[idx]
        y = self.labels[idx]

        if self.augment:
            x = self._augment(x)

        return x, y

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        """时序数据增强"""
        # 高斯噪声
        if torch.rand(1).item() < 0.5:
            noise = torch.randn_like(x) * 0.01
            x = x + noise

        return x


class MultiStationDataset(Dataset):
    """多站点联合数据集"""

    def __init__(
        self,
        station_data: Dict[str, Dict],
        split: str = 'train',
        augment: bool = False
    ):
        """
        Args:
            station_data: {station_name: {'train': {'X': array, 'y': array}, ...}}
            split: 'train', 'val', 或 'test'
            augment: 是否增强
        """
        all_X = []
        all_y = []

        for station_name, data in station_data.items():
            if split in data:
                all_X.append(data[split]['X'])
                all_y.append(data[split]['y'])

        if len(all_X) == 0:
            raise ValueError(f"没有找到{split}数据")

        self.features = torch.FloatTensor(np.concatenate(all_X, axis=0))
        self.labels = torch.FloatTensor(np.concatenate(all_y, axis=0)).unsqueeze(1)
        self.augment = augment and (split == 'train')

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.features[idx]
        y = self.labels[idx]

        if self.augment:
            x = self._augment(x)

        return x, y

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        """时序数据增强"""
        # 高斯噪声
        if torch.rand(1).item() < 0.5:
            noise = torch.randn_like(x) * 0.01
            x = x + noise

        # 时间扰动 (轻微)
        if torch.rand(1).item() < 0.3:
            shift = torch.randint(-2, 3, (1,)).item()
            if shift != 0:
                x = torch.roll(x, shifts=shift, dims=0)

        return x


def create_dataloaders(
    station_data: Dict[str, Dict],
    batch_size: int = 256,
    num_workers: int = 4,
    augment_train: bool = True
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    创建数据加载器

    Args:
        station_data: 多站点数据
        batch_size: 批大小
        num_workers: 工作进程数
        augment_train: 是否增强训练数据

    Returns:
        (train_loader, val_loader, test_loader)
    """
    train_dataset = MultiStationDataset(station_data, split='train', augment=augment_train)
    val_dataset = MultiStationDataset(station_data, split='val', augment=False)
    test_dataset = MultiStationDataset(station_data, split='test', augment=False)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    print(f"\n数据加载器创建完成:")
    print(f"  训练集: {len(train_dataset)} 样本, {len(train_loader)} 批次")
    print(f"  验证集: {len(val_dataset)} 样本, {len(val_loader)} 批次")
    print(f"  测试集: {len(test_dataset)} 样本, {len(test_loader)} 批次")
    print(f"  正类比例: 训练 {train_dataset.labels.mean():.4f}, "
          f"验证 {val_dataset.labels.mean():.4f}, 测试 {test_dataset.labels.mean():.4f}")

    return train_loader, val_loader, test_loader
