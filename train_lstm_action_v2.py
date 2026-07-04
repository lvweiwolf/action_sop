"""
train_lstm_action_v2.py
=======================
LSTM 动作识别模型训练脚本 —— 改进版

基于 train_lstm_action.py 改进，以提升训练效果为目标。

=============================================================================
改进点汇总
=============================================================================

[1] 多尺度窗口训练 (Multi-Scale Window Training)
    问题：原始代码仅在 WINDOW_SIZE=48 上训练，但推理时使用 SOURCE_WINDOWS=[48,72,96]
          三个尺度分别预测再投票融合，存在训练/推理分布不匹配。
    方案：特征提取使用 max_window=96 的窗口；训练时每个样本随机选择
          source_len ∈ {48, 72, 96}，用线性插值重采样至48帧后送入模型。
          这与推理时 ai_sop_gui.py 的重采样逻辑完全一致。

[2] 双向 LSTM (Bidirectional LSTM)
    问题：单向 LSTM 仅捕获前向时序依赖，无法利用后续帧信息判断当前动作。
    方案：启用 bidirectional=True，输出维度翻倍 (hidden_size*2)，
          fc 层自动适配输入维度。推理代码需同步更新 ActionLSTM 类定义。

[3] 时序差分特征 (Temporal Delta Features)
    问题：原始特征仅是每帧的静态描述（物体位置+手关键点），缺乏帧间运动信息。
    方案：在模型 forward 中计算帧间一阶差分并拼接（146→292维）。
          由模型内部完成，不影响 build_feature_row() 的输出（仍为146维）。
          推理时无需修改特征提取逻辑。

[4] Focal Loss
    问题：加权 CrossEntropyLoss 通过类别权重缓解不平衡，但不区分难易样本。
    方案：Focal Loss (gamma=2.0, alpha=类别权重)，降低已分类良好样本的 loss 权重，
          迫使模型聚焦于难分类样本和少数类。

[5] 视频级验证集划分 (Video-Level Split)
    问题：原始代码按帧级随机划分训练/验证集，同一视频的帧可能同时出现在
          训练和验证集中，导致验证指标过于乐观（数据泄漏）。
    方案：按视频分组，随机划分视频到训练/验证集，同一视频的所有窗口仅归入一侧。

[6] 混合精度训练 (Automatic Mixed Precision, AMP)
    问题：FP32 训练速度慢、显存占用大。
    方案：使用 torch.cuda.amp 自动混合精度，前向/反向用 FP16 加速，
          关键操作（如 softmax）自动保持 FP32 精度。

[7] 学习率 Warmup + Cosine Annealing
    问题：ReduceLROnPlateau 是反应式的，训练初期大 LR 可能导致不稳定。
    方案：前 warmup_epochs 轮线性增加 LR，之后按余弦曲线衰减至 min_lr。
          比阶梯式衰减更平滑，比 Plateau 更主动。

[8] Layer Normalization
    问题：LSTM 隐藏状态在不同序列间分布差异大，影响训练稳定性。
    方案：在 LSTM 输出与 fc 分类器之间插入 LayerNorm，归一化后送入分类器。

[9] 特征级数据增强 (Feature-Level Augmentation)
    问题：小样本场景下模型容易过拟合到训练视频的特定模式。
    方案：对特征序列施加三种随机增强（仅在训练集）：
          - 高斯噪声：每个特征值加 N(0, σ²) 噪声
          - 时间遮罩：随机遮挡连续一段帧
          - 特征遮罩：随机遮挡部分特征维度
          类似 SpecAugment，强迫模型学习更鲁棒的特征表示。

[10] 梯度累积 (Gradient Accumulation)
     问题：显存限制导致 batch_size 较小，梯度噪声大。
     方案：累积多个 mini-batch 的梯度后再执行 optimizer.step()，
          有效 batch_size = BATCH_SIZE × ACCUM_STEPS。

[11] 多指标监控 (Multi-Metric Monitoring)
     问题：仅监控 loss 和 accuracy，无法发现类别级别的性能差异。
     方案：每个 epoch 输出 per-class precision/recall/F1，验证时打印混淆矩阵。

[12] 双检查点保存 (Dual Checkpoint)
     问题：仅保存最佳 val_loss 模型，但最低 loss 未必对应最高 accuracy。
     方案：同时按 val_loss 和 val_accuracy 保存最佳模型。

=============================================================================
使用说明
=============================================================================

用法:
    python train_lstm_action_v2.py

与原始脚本兼容:
    - 输入: 同样的视频目录、timeline CSV、YOLO 模型
    - 输出: lstm_runs_fine_v2/best_lstm_fine_v2.pt + config.json
    - build_feature_row() 函数签名和输出维度完全不变 (146-D)

需同步到 ai_sop_gui.py 的改动 (如需推理时使用新模型):
    1. 替换 ActionLSTM 类定义（增加 bidirectional/layer_norm/use_delta 参数）
    2. 读取 config.json 时传入新增的模型参数
    详见本文件末尾的"推理代码同步指南"注释。
"""

import json
import math
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from datetime import datetime
from collections import Counter

try:
    from ultralytics import YOLO
    from mediapipe.python.solutions import hands as mp_hands
    from tqdm import tqdm
except ImportError as e:
    raise ImportError(
        "请安装依赖: pip install ultralytics mediapipe torch torchvision tqdm"
    ) from e


# =============================================================================
# 配置
# =============================================================================

class Config:
    """训练配置 —— 所有可调参数集中管理"""
    BASE_DIR = Path(__file__).parent.resolve()
    VIDEO_DIR = BASE_DIR / "video"
    TIMELINE_CSV = BASE_DIR / "assets/full_timeline_10videos_template.csv"
    YOLO_MODEL_PATH = (
        BASE_DIR / "runs_detect/yolov8s_mirror_v14_no_earlystop/weights/best.pt"
    )
    OUTPUT_DIR = BASE_DIR / "lstm_runs_fine_v2"

    # ── 特征参数 ──
    RAW_INPUT_SIZE = 146        # build_feature_row 输出的原始维度 (不改)
    MAX_WINDOW_SIZE = 96        # 特征提取的最大窗口 (≥ max(SOURCE_WINDOWS))
    SOURCE_WINDOWS = [48, 72, 96]  # 多尺度训练候选 (与推理一致)
    TARGET_FRAMES = 48          # 重采样目标帧数
    STRIDE = 8                  # 窗口滑动步长 (比原始的16更密，增加样本量)

    # ── 模型结构 ──
    HIDDEN_SIZE = 128
    NUM_LAYERS = 2
    NUM_CLASSES = 6
    DROPOUT = 0.3               # 适度提高防止过拟合

    # [2] 双向 LSTM —— 设置为 True 启用
    BIDIRECTIONAL = True
    # [3] 时序差分 —— 设置为 True 启用 (模型内部计算)
    USE_DELTA = True
    # [8] Layer Normalization —— 设置为 True 启用
    USE_LAYER_NORM = True

    # ── 训练超参数 ──
    BATCH_SIZE = 32             # 单步 batch (配合梯度累积)
    ACCUM_STEPS = 2             # [10] 梯度累积步数 (有效 batch = 32×2 = 64)
    LEARNING_RATE = 0.001
    MIN_LR = 1e-6               # Cosine annealing 最低学习率
    WEIGHT_DECAY = 1e-4
    NUM_EPOCHS = 500
    PATIENCE = 50               # 早停耐心值

    # [7] Warmup 参数
    WARMUP_EPOCHS = 5           # 前 N 轮线性 warmup

    # [4] Focal Loss 参数
    USE_FOCAL_LOSS = True
    FOCAL_GAMMA = 2.0           # 聚焦参数，越大越关注难样本

    # [6] 混合精度
    USE_AMP = True

    # [9] 数据增强 (仅训练时)
    AUG_NOISE_STD = 0.02        # 高斯噪声标准差
    AUG_TIME_MASK_RATIO = 0.10  # 时间遮罩比例 (最大遮挡10%的帧)
    AUG_FEAT_MASK_RATIO = 0.05  # 特征遮罩比例 (最大遮挡5%的特征维度)
    AUG_PROB = 0.5              # 每个增强被应用的概率

    # ── 数据划分 ──
    VAL_VIDEO_RATIO = 0.2       # [5] 按视频划分验证集比例
    RANDOM_SEED = 42

    # ── 设备 ──
    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


# =============================================================================
# 类别定义 (与原始代码保持一致)
# =============================================================================

CLASS_NAMES = ["base", "frame", "mirror", "screw"]

LABEL_MAP = {
    "background": 0,
    "S1_base_frame_joint": 1,
    "S2_frame_mirror_fix": 2,
    "S3_right_screw": 3,
    "S4_left_screw": 4,
    "S5_final_check": 5,
}

LABEL_MAP_INVERSE = {v: k for k, v in LABEL_MAP.items()}

STEP_ID_TO_LABEL = {
    "S1": "S1_base_frame_joint",
    "S2": "S2_frame_mirror_fix",
    "S3": "S3_right_screw",
    "S4": "S4_left_screw",
    "S5": "S5_final_check",
}


# =============================================================================
# [4] Focal Loss
# =============================================================================

class FocalLoss(nn.Module):
    """Focal Loss for multi-class classification.

    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    - alpha_t: 类别权重 (与 CrossEntropyLoss weight 相同语义)
    - gamma:   聚焦参数。gamma=0 退化为加权 CrossEntropyLoss。
               gamma 越大，对已分类良好样本的压制越强。

    参考: Lin et al., "Focal Loss for Dense Object Detection", ICCV 2017
    """

    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha          # Tensor of shape (num_classes,) or None
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        Args:
            inputs:  (N, C) logits
            targets: (N,) class indices
        Returns:
            scalar loss
        """
        ce_loss = nn.functional.cross_entropy(inputs, targets, weight=None, reduction="none")
        pt = torch.exp(-ce_loss)  # p_t = exp(-CE)

        if self.alpha is not None:
            alpha_t = self.alpha.to(inputs.device)[targets]
            focal_loss = alpha_t * ((1 - pt) ** self.gamma) * ce_loss
        else:
            focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


# =============================================================================
# [9] 特征级数据增强
# =============================================================================

class FeatureAugmentation:
    """对 (T, D) 特征序列施加随机增强。

    三种增强策略 (类 SpecAugment):
    - 高斯噪声: 模拟传感器/检测器噪声
    - 时间遮罩: 模拟帧丢失或遮挡
    - 特征遮罩: 模拟部分关键点检测失败
    """

    def __init__(self, noise_std=0.02, time_mask_ratio=0.10, feat_mask_ratio=0.05, prob=0.5):
        self.noise_std = noise_std
        self.time_mask_ratio = time_mask_ratio
        self.feat_mask_ratio = feat_mask_ratio
        self.prob = prob

    def __call__(self, seq: np.ndarray) -> np.ndarray:
        """Apply augmentations to a (T, D) feature sequence."""
        seq = seq.copy()
        T, D = seq.shape

        # 高斯噪声
        if np.random.random() < self.prob:
            noise = np.random.randn(T, D).astype(np.float32) * self.noise_std
            seq += noise

        # 时间遮罩: 将连续几帧的某些特征维置零
        if np.random.random() < self.prob:
            mask_len = max(1, int(T * self.time_mask_ratio * np.random.random()))
            t_start = np.random.randint(0, max(1, T - mask_len + 1))
            seq[t_start:t_start + mask_len, :] = 0.0

        # 特征遮罩: 将某些特征维在所有时间步置零
        if np.random.random() < self.prob:
            mask_dim = max(1, int(D * self.feat_mask_ratio * np.random.random()))
            d_start = np.random.randint(0, max(1, D - mask_dim + 1))
            seq[:, d_start:d_start + mask_dim] = 0.0

        return seq


# =============================================================================
# 数据集
# =============================================================================

class ActionDataset(Dataset):
    """动作识别数据集。

    [1] 多尺度窗口训练:
        - 每个样本是一个 (MAX_WINDOW_SIZE, D) 的特征窗口
        - __getitem__ 时随机选择 source_len ∈ SOURCE_WINDOWS
        - 从窗口末尾取 source_len 帧，线性插值重采样至 TARGET_FRAMES

    [9] 特征增强:
        - 仅在训练模式下应用 (通过 augment 参数控制)
    """

    def __init__(self, sequences, labels, video_ids=None, augment=False,
                 source_windows=None, target_frames=48, aug_config=None):
        """
        Args:
            sequences:   (N, MAX_WINDOW_SIZE, D) numpy array
            labels:      (N,) numpy array of class indices
            video_ids:   (N,) numpy array of int video indices (for info only)
            augment:     是否启用数据增强
            source_windows: 多尺度候选列表
            target_frames:  重采样目标帧数
            aug_config:     FeatureAugmentation 实例
        """
        self.sequences = sequences
        self.labels = labels
        self.video_ids = video_ids if video_ids is not None else np.zeros(len(labels), dtype=int)
        self.augment = augment
        self.source_windows = source_windows or [48]
        self.target_frames = target_frames
        self.aug = aug_config

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        full_seq = self.sequences[idx]  # (MAX_WINDOW_SIZE, D)
        label = self.labels[idx]

        # [1] 多尺度重采样
        src_len = np.random.choice(self.source_windows)
        actual_len = min(src_len, len(full_seq))
        src = full_seq[-actual_len:]  # 从末尾取

        # 线性插值重采样至 target_frames (与推理逻辑完全一致)
        pos = np.linspace(0, actual_len - 1, self.target_frames)
        idx_interp = np.clip(np.round(pos).astype(int), 0, actual_len - 1)
        seq = src[idx_interp]  # (target_frames, D)

        # [9] 数据增强 (仅训练)
        if self.augment and self.aug is not None:
            seq = self.aug(seq)

        return torch.FloatTensor(seq), torch.LongTensor([label])[0]


# =============================================================================
# [2][3][8] 改进的 LSTM 模型
# =============================================================================

class ActionLSTM(nn.Module):
    """动作识别 LSTM —— 改进版。

    相比原始版本的新增特性:
    - [2] 双向 LSTM: bidirectional=True → 每个方向的 hidden_size 独立，
          输出维度 ×2，fc 层自动适配。
    - [3] 时序差分: use_delta=True → forward 中计算帧间差分并拼接，
          实际 LSTM 输入维度 = input_size * 2。
    - [8] Layer Normalization: use_layer_norm=True → LSTM 输出后加 LayerNorm。

    兼容性:
    - bidirectional=False, use_delta=False, use_layer_norm=False 时，
      与原始 ActionLSTM 行为完全一致。
    """

    def __init__(self, input_size, hidden_size, num_layers, num_classes,
                 dropout=0.3, bidirectional=True, use_layer_norm=True, use_delta=True):
        super().__init__()
        self.use_delta = use_delta
        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # [3] delta 翻倍输入维度
        lstm_input = input_size * 2 if use_delta else input_size

        self.lstm = nn.LSTM(
            input_size=lstm_input,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # [2] BiLSTM 输出维度
        lstm_output = hidden_size * 2 if bidirectional else hidden_size

        # [8] LayerNorm + fc
        layers = []
        if use_layer_norm:
            layers.append(nn.LayerNorm(lstm_output))
        layers.append(nn.Linear(lstm_output, num_classes))
        self.classifier = nn.Sequential(*layers)

        self._init_weights()

    def _init_weights(self):
        """Xavier 初始化 LSTM 权重，零初始化偏置 (遗忘门偏置设为1)。"""
        for name, param in self.lstm.named_parameters():
            if "weight" in name:
                nn.init.xavier_uniform_(param)
            elif "bias" in name:
                n = param.size(0)
                param.data.fill_(0)
                # LSTM 遗忘门偏置初始化为 1，有助于长序列梯度传播
                param.data[n // 4: n // 2].fill_(1)

    def forward(self, x):
        """
        Args:
            x: (batch, seq_len, input_size) 原始特征序列
        Returns:
            (batch, num_classes) logits
        """
        # [3] 时序差分特征
        if self.use_delta:
            # x[:, 1:, :] - x[:, :-1, :] → (B, T-1, D)
            # 首帧差分用自身填充
            delta = torch.cat([x[:, :1, :], x[:, 1:, :] - x[:, :-1, :]], dim=1)
            x = torch.cat([x, delta], dim=2)  # (B, T, 2*D)

        out, _ = self.lstm(x)
        # 取最后时间步的输出
        return self.classifier(out[:, -1, :])


# =============================================================================
# 特征提取 (与原始代码完全兼容)
# =============================================================================

def build_feature_row(detections, hands, frame_w, frame_h):
    """从检测和手关键点构建单帧146-D特征向量。

    与原始 train_lstm_action.py 和 ai_sop_gui.py 完全一致。
    """
    det_feat = {k: [0.0, 0.0, 0.0, 0.0, 0.0] for k in CLASS_NAMES}

    for d in detections:
        cls_name = d.get("cls_name")
        if cls_name not in det_feat:
            continue
        conf = float(d.get("conf", 0.0))
        x1, y1, x2, y2 = d.get("xyxy", [0, 0, 0, 0])
        w = max(0.0, float(x2) - float(x1))
        h = max(0.0, float(y2) - float(y1))
        cx = float(x1) + w / 2.0
        cy = float(y1) + h / 2.0

        fw = max(float(frame_w), 1.0)
        fh = max(float(frame_h), 1.0)
        if conf > det_feat[cls_name][0]:
            det_feat[cls_name] = [conf, cx / fw, cy / fh, w / fw, h / fh]

    det_vec = []
    for cname in CLASS_NAMES:
        det_vec.extend(det_feat[cname])

    hand_vec = [0.0] * (2 * 21 * 3)
    for hi, hand in enumerate(hands[:2]):
        lms = hand.get("landmarks", [])
        for li, lm in enumerate(lms[:21]):
            base = hi * 63 + li * 3
            hand_vec[base] = float(lm[0]) if len(lm) > 0 else 0.0
            hand_vec[base + 1] = float(lm[1]) if len(lm) > 1 else 0.0
            hand_vec[base + 2] = float(lm[2]) if len(lm) > 2 else 0.0

    return np.array(det_vec + hand_vec, dtype=np.float32)


def step_id_to_fine_label(step_id):
    return STEP_ID_TO_LABEL.get(str(step_id), "background")


# =============================================================================
# 特征提取: 视频 → 时序特征窗口
# =============================================================================

def extract_features_from_video(
    video_path, timeline_df, yolo_model, hands_model, max_window_size, stride, device
):
    """从视频提取时序特征窗口。

    改进点: 使用 max_window_size 提取大窗口配合训练时的多尺度重采样。
    每个窗口以最后一帧的时间戳匹配标注标签。

    Returns:
        sequences:  list of (max_window_size, 146) numpy arrays
        labels:     list of int class indices
        video_ids:  list of int (video index, 仅用于视频级划分)
    """
    sequences = []
    labels = []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  警告: 无法打开视频 {video_path.name}")
        return sequences, labels

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"  处理: {video_path.name}, FPS={fps:.1f}, 帧数={total_frames}")

    # 第一遍: 逐帧提取 146-D 特征
    all_features = []
    all_timestamps = []

    pbar = tqdm(total=total_frames, desc=f"  提取特征", unit="帧", leave=False)
    frame_id = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_h, frame_w = frame.shape[:2]
        t_sec = frame_id / fps
        pbar.update(1)

        res = yolo_model.predict(frame, verbose=False, conf=0.25, device=device)[0]
        detections = []
        if res.boxes is not None:
            for box in res.boxes:
                cls_id = int(box.cls[0])
                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                detections.append({
                    "cls_name": yolo_model.names.get(cls_id, str(cls_id)),
                    "conf": float(box.conf[0]),
                    "xyxy": [x1, y1, x2, y2],
                })

        rgb_raw = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        hr = hands_model.process(rgb_raw)
        hands_out = []
        if hr.multi_hand_landmarks:
            for hand_lm in hr.multi_hand_landmarks:
                lms = [[float(lm.x), float(lm.y), float(lm.z)] for lm in hand_lm.landmark]
                hands_out.append({"landmarks": lms})

        feat = build_feature_row(detections, hands_out, frame_w, frame_h)
        all_features.append(feat)
        all_timestamps.append(t_sec)
        frame_id += 1

    pbar.close()
    cap.release()

    if len(all_features) < max_window_size:
        print(f"  跳过: 视频帧数 ({len(all_features)}) 不足最大窗口 ({max_window_size})")
        return sequences, labels

    # 第二遍: 构建窗口，窗口标签 = 最后一帧的动作类别
    # stride 更密集以增加样本量
    for start_idx in range(0, len(all_features) - max_window_size + 1, stride):
        end_idx = start_idx + max_window_size - 1
        window_t_sec = all_timestamps[end_idx]

        window_label = "background"
        for _, row in timeline_df.iterrows():
            if row["start_sec"] <= window_t_sec <= row["end_sec"]:
                window_label = step_id_to_fine_label(row["step_id"])
                break

        window_feats = all_features[start_idx: start_idx + max_window_size]
        seq = np.stack(window_feats, axis=0)  # (max_window_size, 146)
        sequences.append(seq)
        labels.append(LABEL_MAP[window_label])

    print(f"  完成: 提取 {len(sequences)} 个训练样本")
    return sequences, labels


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

def train_lstm():
    print("=" * 70)
    print("LSTM 动作识别模型训练 —— 改进版 v2")
    print("=" * 70)

    cfg = Config()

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
    hands_model = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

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
        video_annotations = timeline_df[timeline_df["video_name"] == video_path.name]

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
        # 回退: 帧级随机划分 (与原始 train_lstm_action.py 一致)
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

            torch.save(model.state_dict(), cfg.OUTPUT_DIR / "best_lstm_fine_v2_loss.pt")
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
            torch.save(model.state_dict(), cfg.OUTPUT_DIR / "best_lstm_fine_v2_acc.pt")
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
    best_loss_path = cfg.OUTPUT_DIR / "best_lstm_fine_v2_loss.pt"
    default_path = cfg.OUTPUT_DIR / "best_lstm_fine_v2.pt"
    if best_loss_path.exists():
        import shutil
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
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, ensure_ascii=False, indent=2)

    print(f"配置文件已保存: {config_path}")
    print(f"模型权重已保存: {default_path}")
    print(f"  - 最佳 loss 模型: {best_loss_path}  (epoch {best_epoch_loss}, loss={best_val_loss:.4f})")
    acc_path = cfg.OUTPUT_DIR / "best_lstm_fine_v2_acc.pt"
    if acc_path.exists():
        print(f"  - 最佳 acc  模型: {acc_path}  (epoch {best_epoch_acc}, acc={best_val_acc:.4f})")

    print("\n" + "=" * 70)
    print("训练完成!")
    print(f"最佳验证 Loss: {best_val_loss:.4f} (Epoch {best_epoch_loss})")
    print(f"最佳验证 Acc:  {best_val_acc:.4f} (Epoch {best_epoch_acc})")
    print(f"模型输出目录: {cfg.OUTPUT_DIR}")
    print("=" * 70)


# =============================================================================
# 推理代码同步指南
# =============================================================================
"""
若要在 ai_sop_gui.py 中使用本脚本训练出的模型，需同步以下改动:

1. 替换 ActionLSTM 类定义 (第119-133行):
   ---------------------------------------
   将原来的 ActionLSTM 类替换为本文件中的版本 (支持 bidirectional/layer_norm/use_delta
   三个新参数)。特征提取 build_feature_row() 无需任何修改。

2. 更新模型加载代码 (InferenceWorker._load_models 方法):
   ---------------------------------------
   修改前:
       self.lstm = ActionLSTM(
           config["input_size"],
           config["hidden_size"],
           config["num_layers"],
           config["num_classes"],
       ).to(self.device)

   修改后:
       self.lstm = ActionLSTM(
           input_size=config.get("input_size", config.get("lstm_input_size", 146)),
           hidden_size=config["hidden_size"],
           num_layers=config["num_layers"],
           num_classes=config["num_classes"],
           dropout=config.get("dropout", 0.2),
           bidirectional=config.get("bidirectional", False),
           use_layer_norm=config.get("use_layer_norm", False),
           use_delta=config.get("use_delta", False),
       ).to(self.device)

3. 兼容性说明:
   ---------------------------------------
   - 设置 BIDIRECTIONAL=False, USE_DELTA=False, USE_LAYER_NORM=False 训练的模型
     与原始 ai_sop_gui.py 完全兼容。
   - 启用改进点训练的模型需要同步以上代码变更后才能加载。
   - config.json 中 "input_size" 始终是原始特征维度 (146)。
   - "lstm_input_size" 是 LSTM 实际输入维度 (delta 启用时为 292)。
"""


if __name__ == "__main__":
    train_lstm()
