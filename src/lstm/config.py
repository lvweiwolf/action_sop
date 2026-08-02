"""LSTM 训练配置、类别常量、标签映射与 config.json 读写（单一来源）。"""
import json
from pathlib import Path

import torch

from src.common.paths import BASE_DIR

# ── 模块级常量（训练与推理共用） ──
CLASS_NAMES = ["base", "frame", "mirror", "screw"]
SOURCE_WINDOWS = [48, 72, 96]
TARGET_FRAMES = 48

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


def step_id_to_fine_label(step_id):
    """步骤 id（S1~S5）→ 细标签；未知返回 background。"""
    return STEP_ID_TO_LABEL.get(str(step_id), "background")


class Config:
    """训练配置 —— 所有可调参数集中管理（值与 v2 训练脚本逐项一致）。"""

    BASE_DIR = BASE_DIR
    VIDEO_DIR = BASE_DIR / "video"
    TIMELINE_CSV = BASE_DIR / "assets/full_timeline_10videos_template.csv"
    YOLO_MODEL_PATH = (
        BASE_DIR / "runs_detect/yolov8s_mirror_v14_no_earlystop/weights/best.pt"
    )
    OUTPUT_DIR = BASE_DIR / "lstm_runs_fine"

    # ── 特征参数 ──
    RAW_INPUT_SIZE = 146            # build_feature_row 输出的原始维度 (不改)
    MAX_WINDOW_SIZE = 96            # 特征提取的最大窗口 (≥ max(SOURCE_WINDOWS))
    SOURCE_WINDOWS = SOURCE_WINDOWS  # 多尺度训练候选 (与推理一致)
    TARGET_FRAMES = TARGET_FRAMES    # 重采样目标帧数
    STRIDE = 8                      # 窗口滑动步长

    # ── 模型结构 ──
    HIDDEN_SIZE = 128
    NUM_LAYERS = 2
    NUM_CLASSES = 6
    DROPOUT = 0.3

    BIDIRECTIONAL = True
    USE_DELTA = True
    USE_LAYER_NORM = True

    # ── 训练超参数 ──
    BATCH_SIZE = 32
    ACCUM_STEPS = 2
    LEARNING_RATE = 0.001
    MIN_LR = 1e-6
    WEIGHT_DECAY = 1e-4
    NUM_EPOCHS: int = 500   # 训练轮数（train_lstm.py --epochs 可覆盖）
    PATIENCE = 50

    WARMUP_EPOCHS = 5

    USE_FOCAL_LOSS = True
    FOCAL_GAMMA = 2.0

    USE_AMP = True

    AUG_NOISE_STD = 0.02
    AUG_TIME_MASK_RATIO = 0.10
    AUG_FEAT_MASK_RATIO = 0.05
    AUG_PROB = 0.5

    VAL_VIDEO_RATIO = 0.2
    RANDOM_SEED = 42

    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"


def save_config(config_path: Path, config_data: dict) -> None:
    """将配置字典写入 config.json（ensure_ascii=False, indent=2）。"""
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_data, f, ensure_ascii=False, indent=2)


def load_config(config_path: Path) -> dict:
    """读取 config.json 并返回字典。"""
    return json.loads(Path(config_path).read_text(encoding="utf-8"))
