#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PatchCNN 训练脚本

训练 5-6 通道 PatchCNN 模型用于 RRT* 采样质量评分。

使用方法：
    # 训练 5 通道模型
    python train_patchcnn.py --dataset ./dataset/dataset_5ch.pkl --epochs 50 --batch_size 64
    
    # 训练 6 通道模型（含采样历史）
    python train_patchcnn.py --dataset ./dataset/dataset_6ch.pkl --epochs 50 --batch_size 64
"""

import sys
import os
from pathlib import Path
import argparse
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from tqdm import tqdm
import matplotlib.pyplot as plt

# 添加项目路径
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "python_motion_planning-2.0" / "src"))

from python_motion_planning.path_planner.sample_search.nn_sampling_patch import PatchCNN


class PatchDataset(Dataset):
    """补丁数据集"""
    
    def __init__(self, patches: np.ndarray, labels: np.ndarray):
        """
        Args:
            patches: (N, C, 25, 25) 特征补丁
            labels: (N,) 质量评分
        """
        self.patches = torch.from_numpy(patches).float()
        self.labels = torch.from_numpy(labels).float().unsqueeze(1)  # (N, 1)
    
    def __len__(self):
        return len(self.patches)
    
    def __getitem__(self, idx):
        return self.patches[idx], self.labels[idx]


def load_dataset(dataset_path: str):
    """加载数据集"""
    print(f"加载数据集：{dataset_path}")
    
    if dataset_path.endswith('.pkl'):
        with open(dataset_path, 'rb') as f:
            dataset = pickle.load(f)
        patches = dataset['patches']
        labels = dataset['labels']
        num_channels = dataset['num_channels']
    elif dataset_path.endswith('.npz'):
        data = np.load(dataset_path)
        patches = data['patches']
        labels = data['labels']
        num_channels = patches.shape[1]
    else:
        raise ValueError(f"不支持的数据集格式：{dataset_path}")
    
    print(f"  样本数：{len(patches)}")
    print(f"  通道数：{num_channels}")
    print(f"  补丁形状：{patches.shape}")
    print(f"  标签范围：[{labels.min():.3f}, {labels.max():.3f}]")
    
    return patches, labels, num_channels


def train_epoch(model, dataloader, criterion, optimizer, device):
    """训练一个 epoch"""
    model.train()
    total_loss = 0.0
    
    for patches, labels in dataloader:
        patches = patches.to(device)
        labels = labels.to(device)
        
        # 前向传播
        outputs = model(patches)
        loss = criterion(outputs, labels)
        
        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    """验证"""
    model.eval()
    total_loss = 0.0
    
    with torch.no_grad():
        for patches, labels in dataloader:
            patches = patches.to(device)
            labels = labels.to(device)
            
            outputs = model(patches)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
    
    return total_loss / len(dataloader)


def plot_training_history(train_losses, val_losses, save_path):
    """绘制训练历史"""
    plt.figure(figsize=(10, 6))
    plt.plot(train_losses, label='Train Loss', linewidth=2)
    plt.plot(val_losses, label='Val Loss', linewidth=2)
    plt.xlabel('Epoch', fontsize=12)
    plt.ylabel('Loss (MSE)', fontsize=12)
    plt.title('Training History', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"训练曲线已保存到：{save_path}")


def count_parameters(model):
    """统计模型参数数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(
    dataset_path: str,
    epochs: int = 50,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    val_split: float = 0.2,
    device: str = "cuda",
    output_dir: str = "./models",
    save_best: bool = True
):
    """
    训练 PatchCNN 模型
    
    Args:
        dataset_path: 数据集路径
        epochs: 训练轮数
        batch_size: 批大小
        learning_rate: 学习率
        val_split: 验证集比例
        device: 设备 ("cuda" 或 "cpu")
        output_dir: 输出目录
        save_best: 是否保存最佳模型
    """
    # 创建输出目录
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # 设置设备
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA 不可用，使用 CPU")
        device = "cpu"
    device = torch.device(device)
    print(f"使用设备：{device}")
    
    # 加载数据集
    patches, labels, num_channels = load_dataset(dataset_path)
    
    # 创建数据集
    full_dataset = PatchDataset(patches, labels)
    
    # 划分训练集和验证集
    val_size = int(len(full_dataset) * val_split)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(
        full_dataset, [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    print(f"\n数据集划分：")
    print(f"  训练集：{len(train_dataset)} 样本")
    print(f"  验证集：{len(val_dataset)} 样本")
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=4
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, num_workers=4
    )
    
    # 创建模型
    model = PatchCNN(in_channels=num_channels).to(device)
    print(f"\n模型架构：")
    print(f"  输入通道：{num_channels}")
    print(f"  参数数量：{count_parameters(model):,}")
    
    # 损失函数和优化器
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, verbose=True
    )
    
    # 训练循环
    print(f"\n开始训练：{epochs} 个 epoch")
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # 训练
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)
        
        # 验证
        val_loss = validate(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        
        # 学习率调度
        scheduler.step(val_loss)
        
        # 打印进度
        print(f"Epoch [{epoch+1}/{epochs}] "
              f"Train Loss: {train_loss:.6f} | "
              f"Val Loss: {val_loss:.6f} | "
              f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        
        # 保存最佳模型
        if save_best and val_loss < best_val_loss:
            best_val_loss = val_loss
            model_path = output_path / f"patchcnn_{num_channels}ch_best.pt"
            torch.save(model.state_dict(), model_path)
            print(f"  → 保存最佳模型：{model_path}")
    
    # 保存最终模型
    final_model_path = output_path / f"patchcnn_{num_channels}ch_final.pt"
    torch.save(model.state_dict(), final_model_path)
    print(f"\n最终模型已保存到：{final_model_path}")
    
    # 绘制训练曲线
    plot_path = output_path / f"training_history_{num_channels}ch.png"
    plot_training_history(train_losses, val_losses, plot_path)
    
    # 保存训练历史
    history = {
        'train_losses': train_losses,
        'val_losses': val_losses,
        'best_val_loss': best_val_loss,
        'num_channels': num_channels,
        'epochs': epochs,
        'batch_size': batch_size,
        'learning_rate': learning_rate
    }
    history_path = output_path / f"training_history_{num_channels}ch.pkl"
    with open(history_path, 'wb') as f:
        pickle.dump(history, f)
    
    print(f"\n训练完成！")
    print(f"  最佳验证损失：{best_val_loss:.6f}")
    print(f"  最终训练损失：{train_losses[-1]:.6f}")
    print(f"  最终验证损失：{val_losses[-1]:.6f}")


def main():
    parser = argparse.ArgumentParser(description="训练 PatchCNN 模型")
    parser.add_argument("--dataset", type=str, required=True, help="数据集路径")
    parser.add_argument("--epochs", type=int, default=50, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=64, help="批大小")
    parser.add_argument("--learning_rate", type=float, default=0.001, help="学习率")
    parser.add_argument("--val_split", type=float, default=0.2, help="验证集比例")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="设备")
    parser.add_argument("--output_dir", type=str, default="./models", help="输出目录")
    parser.add_argument("--no_save_best", action="store_true", help="不保存最佳模型")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)
    
    # 训练模型
    train_model(
        dataset_path=args.dataset,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        val_split=args.val_split,
        device=args.device,
        output_dir=args.output_dir,
        save_best=not args.no_save_best
    )


if __name__ == "__main__":
    main()
