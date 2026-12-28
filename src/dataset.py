import os
import torch
from pathlib import Path
from torchvision import datasets, transforms
from torch.utils.data import Subset, random_split


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = Path(os.environ.get("MNIST_DATA_ROOT", PROJECT_ROOT / "data"))


def get_datasets(augment=False, split_seed=42):

    # 1. 定义验证集的 transform
    val_transform = transforms.ToTensor()

    # 2. 根据 augment 定义训练集的 transform
    if augment:
        train_transform = transforms.Compose([
            transforms.RandomAffine(
                degrees=0,
                translate=(0.1, 0.1),
                fill=0
            ),
            transforms.ToTensor()
        ])
    else:
        train_transform = transforms.ToTensor()

    # 3. 创建两个 MNIST 数据集实例
    train_dataset = datasets.MNIST(
        root=DATA_ROOT,
        train=True,
        transform=train_transform,
        download=True
    )

    val_dataset = datasets.MNIST(
        root=DATA_ROOT,
        train=True,
        transform=val_transform,
        download=True
    )

    # 4. 创建用于划分数据集的独立随机数生成器
    split_generator = torch.Generator().manual_seed(split_seed)

    # 5. 使用 random_split 获取训练集和验证集索引
    train_split, val_split = random_split(
        train_dataset,
        [54000, 6000],
        generator=split_generator
    )

    # 6. 使用 Subset 构建训练集和验证集
    train_subset = Subset(train_dataset, train_split.indices)
    val_subset = Subset(val_dataset, val_split.indices)

    return train_subset, val_subset