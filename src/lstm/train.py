"""LSTM 动作识别训练主流程（从旧 v2 单文件脚本迁移）。"""
import json
import math
import shutil
from collections import Counter
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from ultralytics import YOLO

from src.common.features import create_hands_model
from src.lstm.config import (
    Config,
    LABEL_MAP,
    LABEL_MAP_INVERSE,
    save_config,
)
from src.lstm.dataset import ActionDataset, FeatureAugmentation
from src.lstm.extract import extract_features_from_video
from src.lstm.loss import FocalLoss
from src.lstm.model import ActionLSTM

# 权重文件名（去 v2 后缀）
WEIGHT_LOSS_NAME = "best_lstm_fine_loss.pt"
WEIGHT_ACC_NAME = "best_lstm_fine_acc.pt"
WEIGHT_DEFAULT_NAME = "best_lstm_fine.pt"


# =============================================================================
# 类别权重计算
# =============================================================================

def calculate_class_weights(labels):
    """计算归一化类别权重（用于 Focal Loss alpha 或 CrossEntropyLoss weight）。"""
    class_counts = [0] * len(LABEL_MAP)
    for label_idx in labels:
        class_counts[label_idx] += 1

    total = len(labels)
    weights = []
    for count in class_counts:
        if count > 0:
            weights.append(total / (len(class_counts) * count))
        else:
            weights.append(1.0)

    max_weight = max(weights)
    weights = [w / max_weight for w in weights]
    return torch.FloatTensor(weights)


# =============================================================================
# 学习率调度器
# =============================================================================

def create_scheduler(optimizer, warmup_epochs, total_epochs, min_lr_ratio=0.001):
    """[7] Warmup + Cosine Annealing 学习率调度。

    前 warmup_epochs 轮: 从 0 线性增加到 initial_lr
    后 (total_epochs - warmup_epochs) 轮: 余弦衰减到 initial_lr * min_lr_ratio
    """
    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            # 线性 warmup
            return (epoch + 1) / warmup_epochs
        else:
            # Cosine annealing
            progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
            return min_lr_ratio + (1 - min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


# =============================================================================
# 训练 & 验证
# =============================================================================

def train_one_epoch(model, loader, criterion, optimizer, scaler, cfg, aug=None):
    """[6][10] 支持 AMP + 梯度累积的单轮训练。

    Returns:
        avg_loss, accuracy, per_class_correct, per_class_total
    """
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    per_class_correct = [0] * cfg.NUM_CLASSES
    per_class_total = [0] * cfg.NUM_CLASSES

    optimizer.zero_grad()
    accum_counter = 0

    for batch_x, batch_y in loader:
        batch_x = batch_x.to(cfg.DEVICE)
        batch_y = batch_y.to(cfg.DEVICE)

        # [6] AMP 前向
        with torch.cuda.amp.autocast(enabled=cfg.USE_AMP):
            outputs = model(batch_x)
            loss = criterion(outputs, batch_y)

        # [10] 梯度累积: loss 按累积步数缩放
        loss = loss / cfg.ACCUM_STEPS

        # [6] AMP 反向
        if cfg.USE_AMP:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        accum_counter += 1

        # [10] 累积到指定步数后更新
        if accum_counter % cfg.ACCUM_STEPS == 0:
            if cfg.USE_AMP:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad()

        total_loss += loss.item() * cfg.ACCUM_STEPS  # 恢复原始 loss 用于日志
        _, predicted = torch.max(outputs, 1)
        total += batch_y.size(0)
        correct += (predicted == batch_y).sum().item()

        # Per-class 统计
        for cls_idx in range(cfg.NUM_CLASSES):
            mask = (batch_y == cls_idx)
            per_class_total[cls_idx] += mask.sum().item()
            per_class_correct[cls_idx] += (predicted[mask] == cls_idx).sum().item()

    # 处理最后不完整累积
    if accum_counter % cfg.ACCUM_STEPS != 0:
        if cfg.USE_AMP:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
        optimizer.zero_grad()

    avg_loss = total_loss / len(loader)
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy, per_class_correct, per_class_total


def validate(model, loader, criterion, cfg):
    """验证: 返回 loss, accuracy, per-class 统计, 混淆矩阵, 预测/标签列表。"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    per_class_correct = [0] * cfg.NUM_CLASSES
    per_class_total = [0] * cfg.NUM_CLASSES
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(cfg.DEVICE)
            batch_y = batch_y.to(cfg.DEVICE)

            with torch.cuda.amp.autocast(enabled=cfg.USE_AMP):
                outputs = model(batch_x)
                loss = criterion(outputs, batch_y)

            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            total += batch_y.size(0)
            correct += (predicted == batch_y).sum().item()

            for cls_idx in range(cfg.NUM_CLASSES):
                mask = (batch_y == cls_idx)
                per_class_total[cls_idx] += mask.sum().item()
                per_class_correct[cls_idx] += (predicted[mask] == cls_idx).sum().item()

            all_preds.extend(predicted.cpu().tolist())
            all_labels.extend(batch_y.cpu().tolist())

    avg_loss = total_loss / len(loader) if len(loader) > 0 else 0.0
    accuracy = correct / total if total > 0 else 0.0
    return avg_loss, accuracy, per_class_correct, per_class_total, all_preds, all_labels


def compute_confusion_matrix(all_preds, all_labels, num_classes):
    """计算 N×N 混淆矩阵。"""
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(all_labels, all_preds):
        cm[t][p] += 1
    return cm


def print_metrics(phase, loss, acc, per_class_correct, per_class_total, cfg):
    """[11] 打印详细指标: loss, accuracy, per-class precision/recall/F1。"""
    print(f"\n  {phase} ── Loss: {loss:.4f}  Acc: {acc:.4f}")

    # Per-class metrics
    for cls_idx in range(cfg.NUM_CLASSES):
        tp = per_class_correct[cls_idx]
        denom = per_class_total[cls_idx]
        recall = tp / denom if denom > 0 else 0.0

        # Precision 需要从混淆矩阵计算，这里用简化版
        label_name = LABEL_MAP_INVERSE.get(cls_idx, f"class_{cls_idx}")
        print(f"    {label_name:30s}  recall: {recall:.3f}  ({tp}/{denom})")


def print_confusion_matrix(cm, cfg):
    """打印混淆矩阵。"""
    print("\n  混淆矩阵 (行=真实, 列=预测):")
    header = ["bg", "S1", "S2", "S3", "S4", "S5"]
    print(f"         " + "".join(f"{h:>6s}" for h in header[:cfg.NUM_CLASSES]))
    for i in range(cfg.NUM_CLASSES):
        row = "".join(f"{cm[i][j]:6d}" for j in range(cfg.NUM_CLASSES))
        print(f"    {header[i]:>4s} {row}")


# =============================================================================
# 主训练流程
# =============================================================================

def train_lstm(epochs: int | None = None):
    print("=" * 70)
    print("LSTM 动作识别模型训练 —— 改进版 v2")
    print("=" * 70)

    cfg = Config()

    if epochs is not None:
        cfg.NUM_EPOCHS = epochs
        print(f"  覆盖训练轮数: {cfg.NUM_EPOCHS} (--epochs)")

    # ── 打印改进点启用状态 ──
    print(f"\n改进点状态:")
    print(f"  [1] 多尺度窗口训练: SOURCE_WINDOWS={cfg.SOURCE_WINDOWS}, TARGET={cfg.TARGET_FRAMES}")
    print(f"  [2] 双向 LSTM:       {'✓ 启用' if cfg.BIDIRECTIONAL else '✗ 禁用'}")
    print(f"  [3] 时序差分特征:     {'✓ 启用' if cfg.USE_DELTA else '✗ 禁用'}")
    print(f"  [4] Focal Loss:       {'✓ 启用' if cfg.USE_FOCAL_LOSS else '✗ 使用 CrossEntropy'}")
    print(f"  [5] 视频级验证划分:   VAL_VIDEO_RATIO={cfg.VAL_VIDEO_RATIO}")
    print(f"  [6] 混合精度 (AMP):   {'✓ 启用' if cfg.USE_AMP else '✗ 禁用'}")
    print(f"  [7] Warmup+Cosine:    WARMUP={cfg.WARMUP_EPOCHS}, MIN_LR={cfg.MIN_LR}")
    print(f"  [8] Layer Normalization: {'✓ 启用' if cfg.USE_LAYER_NORM else '✗ 禁用'}")
    print(f"  [9] 数据增强:         {'✓ 启用' if cfg.AUG_PROB > 0 else '✗ 禁用'}")
    print(f"  [10] 梯度累积:        ACCUM={cfg.ACCUM_STEPS}, 有效BS={cfg.BATCH_SIZE * cfg.ACCUM_STEPS}")
    print(f"  [11] 多指标监控:      ✓ 启用")
    print(f"  [12] 双检查点:        ✓ 启用")

    print(f"\n配置:")
    print(f"  设备: {cfg.DEVICE}")
    print(f"  视频目录: {cfg.VIDEO_DIR}")
    print(f"  标注文件: {cfg.TIMELINE_CSV}")
    print(f"  输出目录: {cfg.OUTPUT_DIR}")
    print(f"  最大窗口: {cfg.MAX_WINDOW_SIZE}")
    print(f"  目标帧数: {cfg.TARGET_FRAMES}")
    print(f"  步长: {cfg.STRIDE}")
    print(f"  批量大小: {cfg.BATCH_SIZE} (有效: {cfg.BATCH_SIZE * cfg.ACCUM_STEPS})")
    print(f"  学习率: {cfg.LEARNING_RATE}")
    print(f"  训练轮数: {cfg.NUM_EPOCHS}")
    print(f"  早停耐心: {cfg.PATIENCE}")

    cfg.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not cfg.TIMELINE_CSV.exists():
        print(f"\n错误: 标注文件不存在: {cfg.TIMELINE_CSV}")
        return

    # ── Step 1: 加载模型 ──
    print("\n" + "-" * 50)
    print("Step 1: 加载模型")
    print("-" * 50)

    if cfg.YOLO_MODEL_PATH.exists():
        print(f"加载 YOLO 模型: {cfg.YOLO_MODEL_PATH}")
        yolo = YOLO(str(cfg.YOLO_MODEL_PATH))
    else:
        print("YOLO 模型不存在，使用预训练 yolov8s.pt")
        yolo = YOLO("yolov8s.pt")

    print("初始化 MediaPipe Hands...")
    hands_model = create_hands_model()

    # ── Step 2: 读取标注 ──
    print("\n" + "-" * 50)
    print("Step 2: 读取标注数据")
    print("-" * 50)

    timeline_df = pd.read_csv(cfg.TIMELINE_CSV)
    print(f"标注文件包含 {len(timeline_df)} 条记录")

    available_videos = list(cfg.VIDEO_DIR.glob("*.mp4"))
    print(f"视频目录包含 {len(available_videos)} 个视频文件")

    if not available_videos:
        print("\n错误: 视频目录为空")
        return

    # ── Step 3: 提取特征 ──
    print("\n" + "-" * 50)
    print("Step 3: 提取训练特征 (max_window={}, stride={})".format(cfg.MAX_WINDOW_SIZE, cfg.STRIDE))
    print("-" * 50)

    all_sequences = []
    all_labels = []
    all_video_ids = []  # [5] 记录每个样本来源的视频索引

    for vid_idx, video_path in enumerate(tqdm(available_videos, desc="处理视频", unit="个")):
        video_annotations = timeline_df.loc[timeline_df["video_name"] == video_path.name]

        if video_annotations.empty:
            print(f"\n跳过 (无标注): {video_path.name}")
            continue

        video_annotations = video_annotations.sort_values(["start_sec", "end_sec"])

        seqs, lbls = extract_features_from_video(
            video_path, video_annotations, yolo, hands_model,
            cfg.MAX_WINDOW_SIZE, cfg.STRIDE, cfg.DEVICE,
        )

        if seqs:
            all_sequences.extend(seqs)
            all_labels.extend(lbls)
            all_video_ids.extend([vid_idx] * len(seqs))

    hands_model.close()

    if not all_sequences:
        print("\n错误: 未能提取任何训练样本")
        return

    all_sequences = np.array(all_sequences)   # (N, MAX_WINDOW_SIZE, 146)
    all_labels = np.array(all_labels)
    all_video_ids = np.array(all_video_ids)

    print(f"\n特征提取完成:")
    print(f"  总样本数: {len(all_sequences)}")
    print(f"  特征形状: {all_sequences.shape}")
    print(f"  涉及视频: {len(np.unique(all_video_ids))} 个")
    print(f"  类别分布:")
    for label_idx, label_name in LABEL_MAP_INVERSE.items():
        count = (all_labels == label_idx).sum()
        percentage = count / len(all_labels) * 100
        print(f"    {label_name:30s}: {count:5d} ({percentage:.1f}%)")

    # ── Step 4: [5] 数据集划分 ──
    print("\n" + "-" * 50)
    print("Step 4: 数据集划分")
    print("-" * 50)

    np.random.seed(cfg.RANDOM_SEED)
    unique_videos = np.unique(all_video_ids)
    n_unique = len(unique_videos)

    # 视频级划分至少需要 3 个视频才能保证训练/验证各有样本；
    # 视频数不足时回退为帧级随机划分 (与原始脚本一致)。
    USE_VIDEO_SPLIT = n_unique >= 3

    if USE_VIDEO_SPLIT:
        np.random.shuffle(unique_videos)
        n_val_videos = max(1, int(n_unique * cfg.VAL_VIDEO_RATIO))
        # 确保训练集至少保留 1 个视频
        if n_val_videos >= n_unique:
            n_val_videos = n_unique - 1
        val_videos = set(unique_videos[:n_val_videos])
        train_videos = set(unique_videos[n_val_videos:])

        train_mask = np.array([vid in train_videos for vid in all_video_ids])
        val_mask = np.array([vid in val_videos for vid in all_video_ids])

        train_seq = all_sequences[train_mask]
        train_lbl = all_labels[train_mask]
        train_vid = all_video_ids[train_mask]
        val_seq = all_sequences[val_mask]
        val_lbl = all_labels[val_mask]
        val_vid = all_video_ids[val_mask]

        print(f"  划分方式: 视频级 ({n_unique} 个视频)")
        print(f"  训练集: {len(train_seq)} 样本 ({len(train_videos)} 个视频)")
        print(f"  验证集: {len(val_seq)} 样本 ({len(val_videos)} 个视频)")
        print(f"  训练视频: {sorted(train_videos)}")
        print(f"  验证视频: {sorted(val_videos)}")
    else:
        # 回退: 帧级随机划分 (划分逻辑现单一实现于 src/lstm/train.py 训练主流程)
        print(f"  划分方式: 帧级随机 (仅 {n_unique} 个视频，不足3个，回退)")
        indices = np.arange(len(all_sequences))
        np.random.shuffle(indices)
        split_idx = int(len(indices) * (1 - cfg.VAL_VIDEO_RATIO))
        train_indices = indices[:split_idx]
        val_indices = indices[split_idx:]

        train_seq = all_sequences[train_indices]
        train_lbl = all_labels[train_indices]
        train_vid = all_video_ids[train_indices]
        val_seq = all_sequences[val_indices]
        val_lbl = all_labels[val_indices]
        val_vid = all_video_ids[val_indices]

        print(f"  训练集: {len(train_seq)} 样本")
        print(f"  验证集: {len(val_seq)} 样本")

    # ── [9] 数据增强 ──
    aug = FeatureAugmentation(
        noise_std=cfg.AUG_NOISE_STD,
        time_mask_ratio=cfg.AUG_TIME_MASK_RATIO,
        feat_mask_ratio=cfg.AUG_FEAT_MASK_RATIO,
        prob=cfg.AUG_PROB,
    )

    # ── 创建 Dataset / DataLoader ──
    train_dataset = ActionDataset(
        train_seq, train_lbl, train_vid,
        augment=True, source_windows=cfg.SOURCE_WINDOWS,
        target_frames=cfg.TARGET_FRAMES, aug_config=aug,
    )
    val_dataset = ActionDataset(
        val_seq, val_lbl, val_vid,
        augment=False, source_windows=cfg.SOURCE_WINDOWS,
        target_frames=cfg.TARGET_FRAMES, aug_config=None,
    )

    train_loader = DataLoader(train_dataset, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=cfg.BATCH_SIZE, shuffle=False, num_workers=0)

    # ── Step 5: 初始化模型 ──
    print("\n" + "-" * 50)
    print("Step 5: 初始化模型")
    print("-" * 50)

    model = ActionLSTM(
        input_size=cfg.RAW_INPUT_SIZE,
        hidden_size=cfg.HIDDEN_SIZE,
        num_layers=cfg.NUM_LAYERS,
        num_classes=cfg.NUM_CLASSES,
        dropout=cfg.DROPOUT,
        bidirectional=cfg.BIDIRECTIONAL,
        use_layer_norm=cfg.USE_LAYER_NORM,
        use_delta=cfg.USE_DELTA,
    ).to(cfg.DEVICE)

    # 计算实际 LSTM 输入维度和参数量
    lstm_input = cfg.RAW_INPUT_SIZE * 2 if cfg.USE_DELTA else cfg.RAW_INPUT_SIZE
    lstm_output = cfg.HIDDEN_SIZE * 2 if cfg.BIDIRECTIONAL else cfg.HIDDEN_SIZE

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  LSTM 输入维度: {lstm_input} (raw={cfg.RAW_INPUT_SIZE}, delta={cfg.USE_DELTA})")
    print(f"  LSTM 输出维度: {lstm_output} (hidden={cfg.HIDDEN_SIZE}, bidirectional={cfg.BIDIRECTIONAL})")
    print(f"  模型参数量: {total_params:,} (可训练: {trainable_params:,})")

    # ── [4] Loss & [7] Optimizer & Scheduler ──
    class_weights = calculate_class_weights(all_labels).to(cfg.DEVICE)
    print(f"  类别权重: {class_weights.cpu().numpy().round(3)}")

    if cfg.USE_FOCAL_LOSS:
        criterion = FocalLoss(alpha=class_weights, gamma=cfg.FOCAL_GAMMA)
        print(f"  Loss: FocalLoss (gamma={cfg.FOCAL_GAMMA})")
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print(f"  Loss: CrossEntropyLoss (weighted)")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.LEARNING_RATE, weight_decay=cfg.WEIGHT_DECAY,
    )
    scheduler = create_scheduler(
        optimizer, cfg.WARMUP_EPOCHS, cfg.NUM_EPOCHS,
        min_lr_ratio=cfg.MIN_LR / cfg.LEARNING_RATE,
    )
    print(f"  Optimizer: AdamW, Scheduler: Warmup({cfg.WARMUP_EPOCHS}e) + CosineAnnealing")

    # [6] AMP scaler
    scaler = torch.cuda.amp.GradScaler(enabled=cfg.USE_AMP)

    # ── Step 6: 训练循环 ──
    print("\n" + "-" * 50)
    print("Step 6: 开始训练")
    print("-" * 50)

    best_val_loss = float("inf")
    best_val_acc = 0.0
    patience_counter = 0
    best_epoch_loss = 0
    best_epoch_acc = 0

    for epoch in range(cfg.NUM_EPOCHS):
        # 训练
        train_loss, train_acc, train_pc_correct, train_pc_total = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, cfg, aug,
        )

        # 验证
        val_loss, val_acc, val_pc_correct, val_pc_total, val_preds, val_labels = validate(
            model, val_loader, criterion, cfg,
        )

        # 学习率调度
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]

        # 日志
        print(
            f"\nEpoch [{epoch+1:3d}/{cfg.NUM_EPOCHS}] "
            f"LR: {current_lr:.2e} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

        # [11] 详细指标 (每10轮或最佳模型时打印)
        if (epoch + 1) % 10 == 0 or val_loss < best_val_loss or val_acc > best_val_acc:
            print_metrics("Train", train_loss, train_acc, train_pc_correct, train_pc_total, cfg)
            print_metrics("Val",   val_loss, val_acc,   val_pc_correct,   val_pc_total,   cfg)

        # [12] 按 val_loss 保存
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch_loss = epoch + 1
            patience_counter = 0

            torch.save(model.state_dict(), cfg.OUTPUT_DIR / WEIGHT_LOSS_NAME)
            print(f"  -> 保存最佳 loss 模型 (Val Loss: {val_loss:.4f})")

            # 打印混淆矩阵
            cm = compute_confusion_matrix(val_preds, val_labels, cfg.NUM_CLASSES)
            print_confusion_matrix(cm, cfg)
        else:
            patience_counter += 1

        # [12] 按 val_acc 保存
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch_acc = epoch + 1
            torch.save(model.state_dict(), cfg.OUTPUT_DIR / WEIGHT_ACC_NAME)
            print(f"  -> 保存最佳 acc 模型  (Val Acc:  {val_acc:.4f})")

        # 早停
        if patience_counter >= cfg.PATIENCE:
            print(f"\n早停: 验证 loss 连续 {cfg.PATIENCE} 轮未下降")
            break

    # ── Step 7: 保存配置 & 最终模型 ──
    print("\n" + "-" * 50)
    print("Step 7: 保存配置和模型")
    print("-" * 50)

    # 复制最佳 loss 模型为默认加载名
    best_loss_path = cfg.OUTPUT_DIR / WEIGHT_LOSS_NAME
    default_path = cfg.OUTPUT_DIR / WEIGHT_DEFAULT_NAME
    if best_loss_path.exists():
        shutil.copy(best_loss_path, default_path)

    config_data = {
        # 模型结构 (推理时 ai_sop_gui.py 需要读取)
        "input_size": cfg.RAW_INPUT_SIZE,       # 原始输入维度 (build_feature_row 输出)
        "lstm_input_size": lstm_input,           # LSTM 实际输入维度 (含 delta)
        "hidden_size": cfg.HIDDEN_SIZE,
        "num_layers": cfg.NUM_LAYERS,
        "num_classes": cfg.NUM_CLASSES,
        "dropout": cfg.DROPOUT,
        "bidirectional": cfg.BIDIRECTIONAL,
        "use_delta": cfg.USE_DELTA,
        "use_layer_norm": cfg.USE_LAYER_NORM,
        "target_frames": cfg.TARGET_FRAMES,
        "source_windows": cfg.SOURCE_WINDOWS,

        # 标签映射
        "label_map": [{"id": v, "label": k} for k, v in LABEL_MAP.items()],

        # 训练信息
        "training_info": {
            "best_epoch_loss": best_epoch_loss,
            "best_val_loss": float(best_val_loss),
            "best_epoch_acc": best_epoch_acc,
            "best_val_acc": float(best_val_acc),
            "train_samples": len(train_seq),
            "val_samples": len(val_seq),
            "max_window_size": cfg.MAX_WINDOW_SIZE,
            "stride": cfg.STRIDE,
            "focal_loss": cfg.USE_FOCAL_LOSS,
            "focal_gamma": cfg.FOCAL_GAMMA,
            "augmentation": cfg.AUG_PROB > 0,
        },
    }

    config_path = cfg.OUTPUT_DIR / "config.json"
    save_config(config_path, config_data)

    print(f"配置文件已保存: {config_path}")
    print(f"模型权重已保存: {default_path}")
    print(f"  - 最佳 loss 模型: {best_loss_path}  (epoch {best_epoch_loss}, loss={best_val_loss:.4f})")
    acc_path = cfg.OUTPUT_DIR / WEIGHT_ACC_NAME
    if acc_path.exists():
        print(f"  - 最佳 acc  模型: {acc_path}  (epoch {best_epoch_acc}, acc={best_val_acc:.4f})")

    print("\n" + "=" * 70)
    print("训练完成!")
    print(f"最佳验证 Loss: {best_val_loss:.4f} (Epoch {best_epoch_loss})")
    print(f"最佳验证 Acc:  {best_val_acc:.4f} (Epoch {best_epoch_acc})")
    print(f"模型输出目录: {cfg.OUTPUT_DIR}")
    print("=" * 70)
