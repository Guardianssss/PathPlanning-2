#!/bin/bash
# PatchCNN 快速开始脚本
# 
# 此脚本将：
# 1. 生成 5 通道和 6 通道数据集
# 2. 训练两个模型
# 3. 输出训练结果

echo "=========================================="
echo "PatchCNN 快速开始脚本"
echo "=========================================="
echo ""

# 步骤 1：生成 5 通道数据集
echo "[1/4] 生成 5 通道数据集..."
python generate_nn_dataset.py \
    --num_maps 50 \
    --samples_per_map 500 \
    --map_size 100 \
    --output_dir ./dataset \
    --seed 42

if [ $? -ne 0 ]; then
    echo "错误：5 通道数据集生成失败"
    exit 1
fi

echo ""
echo "[2/4] 生成 6 通道数据集（含采样历史）..."
python generate_nn_dataset.py \
    --num_maps 50 \
    --samples_per_map 500 \
    --map_size 100 \
    --use_sampling_history \
    --output_dir ./dataset \
    --seed 42

if [ $? -ne 0 ]; then
    echo "错误：6 通道数据集生成失败"
    exit 1
fi

# 步骤 2：训练 5 通道模型
echo ""
echo "[3/4] 训练 5 通道模型..."
python train_patchcnn.py \
    --dataset ./dataset/dataset_5ch.pkl \
    --epochs 30 \
    --batch_size 64 \
    --learning_rate 0.001 \
    --device cuda \
    --output_dir ./models \
    --seed 42

if [ $? -ne 0 ]; then
    echo "错误：5 通道模型训练失败"
    exit 1
fi

# 步骤 3：训练 6 通道模型
echo ""
echo "[4/4] 训练 6 通道模型..."
python train_patchcnn.py \
    --dataset ./dataset/dataset_6ch.pkl \
    --epochs 30 \
    --batch_size 64 \
    --learning_rate 0.001 \
    --device cuda \
    --output_dir ./models \
    --seed 42

if [ $? -ne 0 ]; then
    echo "错误：6 通道模型训练失败"
    exit 1
fi

echo ""
echo "=========================================="
echo "训练完成！"
echo "=========================================="
echo ""
echo "生成的文件："
echo "  数据集："
echo "    - ./dataset/dataset_5ch.pkl"
echo "    - ./dataset/dataset_6ch.pkl"
echo ""
echo "  模型："
echo "    - ./models/patchcnn_5ch_best.pt"
echo "    - ./models/patchcnn_6ch_best.pt"
echo ""
echo "  训练曲线："
echo "    - ./models/training_history_5ch.png"
echo "    - ./models/training_history_6ch.png"
echo ""
echo "使用示例："
echo "  python demo-2D-wind.py --use_nn_sampling --model_path ./models/patchcnn_6ch_best.pt"
echo ""
