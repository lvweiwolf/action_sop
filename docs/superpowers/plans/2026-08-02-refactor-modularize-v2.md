# AI-SOP 模块化重构（只保留 v2）实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 将 AI-SOP 项目重构为 `src/` 包结构（common/lstm/yolo/gui 四包），删除 v1 版本，拆分 LSTM/YOLO 训练与测试为独立模块，输出目录与权重去 v2 后缀，补充单元测试。

**Architecture:** 单一来源消除重复 —— `ActionLSTM` 唯一在 `src/lstm/model.py`，`build_feature_row` 唯一在 `src/common/features.py`，标签映射与 config.json 读写唯一在 `src/lstm/config.py`，路径常量唯一在 `src/common/paths.py`。训练、GUI 均从这些模块导入。根目录保留薄入口 `train_lstm.py` / `train_yolo.py` / `ai_sop_gui.py`。

**Tech Stack:** Python 3.12, PyTorch, ultralytics(YOLOv8), mediapipe, pandas/numpy, PyQt5, pytest, uv。

**设计文档:** `docs/superpowers/specs/2026-08-02-refactor-modularize-v2-design.md`（已批准）

## Global Constraints

- 依赖管理用 `uv`（`uv run pytest`、`uv run python ...`），不新增第三方依赖。
- 所有可执行入口（train_lstm.py / train_yolo.py / ai_sop_gui.py / check_cudnn.py）必须在 `import torch` **之前**调用 `sanitize_path_for_torch()`。
- MediaPipe 以 `mediapipe.python.solutions.hands` / `.drawing_utils` 导入。
- 注释、UI 字符串、文档为中文；标识符为英文。
- `E:/Git/action_sop` 绝对路径只允许出现在 `src/common/paths.py` 一处。
- 训练/推理行为零变化（除命名、路径、权重文件名）；所有默认超参逐项保留（见设计文档第 5 节）。
- 输出目录与权重文件名去 v2 后缀：`lstm_runs_fine_v2/ → lstm_runs_fine/`、`runs_gui_v2/ → runs_gui/`、`best_lstm_fine_v2*.pt → best_lstm_fine*.pt`。
- `src/` 通过 pyproject.toml 的 `[tool.pytest.ini_options] pythonpath = ["."]` 被测试导入（无需安装包）。
- 每个任务结束时提交一次，提交信息用 `feat:` / `refactor:` / `chore:` 前缀。

---

### Task 1: src/ 包骨架 + 路径与环境模块

**Files:**
- Create: `src/__init__.py`（空）
- Create: `src/common/__init__.py`（空）
- Create: `src/common/paths.py`
- Create: `src/common/pytorch_env.py`
- Modify: `tests/test_cudnn.py`（第 8 行导入改为 `from src.common.pytorch_env import sanitize_path_for_torch`，第 10 行调用改为 `sanitize_path_for_torch()`，删除 `import _pytorch_env`）
- Modify: `check_cudnn.py`（第 8-10 行同样替换）
- Test: `tests/test_cudnn.py`（已有 PathSanitizeTest 4 个用例，验证迁移后行为）

**Interfaces:**
- Consumes: 无
- Produces:
  - `src/common/paths.py` 模块级常量：`BASE_DIR: Path`、`VIDEO_DIR`、`TIMELINE_CSV`、`YOLO_MODEL_PATH`、`LSTM_MODEL_PATH`、`LSTM_CONFIG_PATH`、`LSTM_RUNS_DIR`、`RUNS_GUI_DIR`、`RUNS_DETECT_DIR`、`UI_BG_PATH`、`DATA_YAML`（全部为 `Path`）
  - `src/common/pytorch_env.py` 函数：`sanitize_path_for_torch() -> None`

- [ ] **Step 1: 创建 src/ 包骨架与两个模块文件**

创建 `src/__init__.py`、`src/common/__init__.py`（空文件）。

`src/common/paths.py` 完整内容：

```python
"""集中管理所有路径常量（唯一允许出现 E:/Git/action_sop 绝对路径的文件）。

约定：GUI 与训练脚本统一从这里取路径，避免各文件各自拼路径。
"""
from pathlib import Path

# 项目根（保留历史硬编码约定，勿改为相对路径）
BASE_DIR = Path(r"E:/Git/action_sop")

# 数据与标注
VIDEO_DIR = BASE_DIR / "video"
TIMELINE_CSV = BASE_DIR / "assets/full_timeline_10videos_template.csv"
DATA_YAML = BASE_DIR / "yolo" / "data.yaml"

# 模型与权重
YOLO_MODEL_PATH = BASE_DIR / "runs_detect/yolov8s_mirror_v14_no_earlystop/weights/best.pt"
LSTM_MODEL_PATH = BASE_DIR / "lstm_runs_fine/best_lstm_fine.pt"
LSTM_CONFIG_PATH = BASE_DIR / "lstm_runs_fine/config.json"

# 输出目录
LSTM_RUNS_DIR = BASE_DIR / "lstm_runs_fine"
RUNS_GUI_DIR = BASE_DIR / "runs_gui"
RUNS_DETECT_DIR = BASE_DIR / "runs_detect"

# UI 资源
UI_BG_PATH = BASE_DIR / "assets/背景图片.jpg"
```

`src/common/pytorch_env.py` 完整内容（从根目录 `_pytorch_env.py` 原样迁移，保留 docstring）：

```python
"""PyTorch Windows 环境修复：import torch 之前调用。

背景：PATH 中系统级 CUDA/cuDNN 目录（如 NVIDIA/CUDNN/v9.23）会抢先加载与
torch 自带 cuDNN（torch/lib，9.20）版本不一致的子库 DLL，导致
CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH。本模块从进程 PATH 剔除相关目录。

- 按路径段精确匹配（大小写不敏感），避免误伤含 "cudnn" 子串的无关目录；
- 过滤结果为空时保留原 PATH，避免破坏环境。
"""
import os

_CUDA_PATH_BLOCKLIST = ("cudnn", "nvidia gpu computing toolkit")


def sanitize_path_for_torch() -> None:
    """从 os.environ["PATH"] 剔除系统级 CUDA/cuDNN 目录（仅 Windows）。"""
    if os.name != "nt":
        return
    old = os.environ.get("PATH", "")
    clean = [
        p for p in old.split(os.pathsep)
        if p and not any(
            seg == b
            for seg in p.lower().replace("\\", "/").split("/")
            for b in _CUDA_PATH_BLOCKLIST
        )
    ]
    os.environ["PATH"] = os.pathsep.join(clean) or old
```

- [ ] **Step 2: 更新 tests/test_cudnn.py 与 check_cudnn.py 的导入**

`tests/test_cudnn.py` 第 5-10 行改为：

```python
import os
import unittest

from src.common.pytorch_env import sanitize_path_for_torch

sanitize_path_for_torch()

import torch
```

并把文件中 `_pytorch_env.sanitize_path_for_torch()` 的三处调用改为 `sanitize_path_for_torch()`。

`check_cudnn.py` 第 8-10 行改为：

```python
from src.common.pytorch_env import sanitize_path_for_torch

sanitize_path_for_torch()
```

（根目录 `_pytorch_env.py` 本任务保留不删，Task 7 统一删除。）

- [ ] **Step 3: 运行测试验证**

Run: `uv run pytest tests/test_cudnn.py -v`
Expected: 4 个 `PathSanitizeTest` 用例 PASS（`CudnnSmokeTest` 无 GPU 时 SKIP），`import src.common.pytorch_env` 无错误。

- [ ] **Step 4: 提交**

```bash
git add src/ tests/test_cudnn.py check_cudnn.py
git commit -m "refactor: 建立 src/ 包骨架，集中路径常量，迁移 pytorch_env 模块"
```

---

### Task 2: common/features.py —— 唯一一份 build_feature_row + MediaPipe/YOLO 封装

**Files:**
- Create: `src/common/features.py`
- Test: `tests/test_features.py`

**Interfaces:**
- Consumes: `src.lstm.config.CLASS_NAMES`（Task 3 完成后由 config 提供；本任务先在本文件内定义同值常量，Task 3 Step 3 改为导入）
- Produces:
  - `build_feature_row(detections: list, hands: list, frame_w: float, frame_h: float) -> np.ndarray`（146-D float32）
  - `create_hands_model() -> mp_hands.Hands`（MediaPipe Hands 初始化，参数固定）
  - `detect_objects(yolo_model, frame: np.ndarray, conf: float = 0.25, device=None) -> list[dict]`（返回 `[{"cls_name", "conf", "xyxy"}]`）
  - `landmarks_to_list(hand_lm) -> list[list[float]]`（21×3 坐标列表）

- [ ] **Step 1: 写失败测试**

`tests/test_features.py` 完整内容：

```python
"""build_feature_row 单元测试（146-D 特征构建）。"""
import numpy as np
import pytest

from src.common.features import build_feature_row


def test_output_dim_is_146():
    row = build_feature_row([], [], 640, 480)
    assert row.shape == (146,)
    assert row.dtype == np.float32


def test_empty_inputs_default_to_zero():
    row = build_feature_row([], [], 640, 480)
    assert np.all(row == 0.0)


def test_detection_fills_first_20_slots():
    # 检测块: 每类 [conf, cx/w, cy/h, w/fw, h/fh]，base 是第 0 类
    detections = [{"cls_name": "base", "conf": 0.9, "xyxy": [0, 0, 100, 200]}]
    row = build_feature_row(detections, [], 640, 480)
    assert row[0] == pytest.approx(0.9)
    assert row[1] == pytest.approx(50.0 / 640.0)
    assert row[2] == pytest.approx(100.0 / 480.0)
    assert row[3] == pytest.approx(100.0 / 640.0)
    assert row[4] == pytest.approx(200.0 / 480.0)


def test_lower_conf_does_not_override_higher():
    detections = [
        {"cls_name": "base", "conf": 0.5, "xyxy": [0, 0, 10, 10]},
        {"cls_name": "base", "conf": 0.8, "xyxy": [0, 0, 50, 60]},
    ]
    row = build_feature_row(detections, [], 640, 480)
    assert row[0] == pytest.approx(0.8)


def test_hands_fill_slots_20_to_145():
    # 一只手的第 1 个关键点: slot 20-22
    hands = [{"landmarks": [[0.1, 0.2, 0.3]] * 21}]
    row = build_feature_row([], hands, 640, 480)
    assert row[20] == pytest.approx(0.1)
    assert row[21] == pytest.approx(0.2)
    assert row[22] == pytest.approx(0.3)
    # 两只手时第二只手从 slot 83 开始
    hands2 = [{"landmarks": [[0.1, 0.2, 0.3]] * 21}] * 2
    row2 = build_feature_row([], hands2, 640, 480)
    assert row2[83] == pytest.approx(0.1)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_features.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'src.common.features'`

- [ ] **Step 3: 实现 src/common/features.py**

从 `ai_sop_gui_v2.py:201-232`（或 `train_lstm_action_v2.py:447-483`，两者逐行相同）迁移 `build_feature_row`，并加三个封装函数。完整内容：

```python
"""帧级特征构建（唯一一份 146-D 特征定义，训练与 GUI 共用）。

维度结构: 4 类 YOLO 检测 × 5 维 [conf, cx/w, cy/h, w/fw, h/fh] = 20 维
         + 2 只手 × 21 关键点 × 3 坐标 (x, y, z) = 126 维
         = 146 维
"""
import numpy as np

CLASS_NAMES = ["base", "frame", "mirror", "screw"]

_HAND_DIMS = 2 * 21 * 3


def create_hands_model():
    """创建 MediaPipe Hands 模型（训练与 GUI 使用相同参数）。"""
    from mediapipe.python.solutions import hands as mp_hands

    return mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def detect_objects(yolo_model, frame: np.ndarray, conf: float = 0.25, device=None) -> list:
    """运行 YOLO 检测，返回检测列表 [{"cls_name", "conf", "xyxy"}]。"""
    res = yolo_model.predict(frame, verbose=False, conf=conf, device=device)[0]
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
    return detections


def landmarks_to_list(hand_lm) -> list:
    """将 MediaPipe 单个手的关键点对象转为 [[x, y, z], ...] 列表。"""
    return [[float(lm.x), float(lm.y), float(lm.z)] for lm in hand_lm.landmark]


def build_feature_row(detections, hands, frame_w, frame_h):
    """从检测和手关键点构建单帧 146-D 特征向量。"""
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

    hand_vec = [0.0] * _HAND_DIMS
    for hi, hand in enumerate(hands[:2]):
        lms = hand.get("landmarks", [])
        for li, lm in enumerate(lms[:21]):
            base = hi * 63 + li * 3
            hand_vec[base] = float(lm[0]) if len(lm) > 0 else 0.0
            hand_vec[base + 1] = float(lm[1]) if len(lm) > 1 else 0.0
            hand_vec[base + 2] = float(lm[2]) if len(lm) > 2 else 0.0

    return np.array(det_vec + hand_vec, dtype=np.float32)
```

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_features.py -v`
Expected: 5 个用例全部 PASS

- [ ] **Step 5: 提交**

```bash
git add src/common/features.py tests/test_features.py
git commit -m "feat: 提取唯一 build_feature_row 与 YOLO/MediaPipe 封装到 common"
```

---

### Task 3: lstm/config.py + model.py + loss.py（模型与配置单一来源）

**Files:**
- Create: `src/lstm/__init__.py`（空）
- Create: `src/lstm/config.py`
- Create: `src/lstm/model.py`
- Create: `src/lstm/loss.py`
- Modify: `src/common/features.py`（`CLASS_NAMES` 改为从 `src.lstm.config` 导入）
- Test: `tests/test_model.py`

**Interfaces:**
- Consumes: `src.common.paths.BASE_DIR`
- Produces:
  - `src/lstm/config.py`:
    - 模块常量 `CLASS_NAMES = ["base", "frame", "mirror", "screw"]`、`SOURCE_WINDOWS = [48, 72, 96]`、`TARGET_FRAMES = 48`
    - `LABEL_MAP`、`LABEL_MAP_INVERSE`、`STEP_ID_TO_LABEL`
    - `step_id_to_fine_label(step_id) -> str`
    - `class Config`（超参类，字段与 `train_lstm_action_v2.py:123-183` 完全一致，但 `BASE_DIR` 来自 `src.common.paths`，`OUTPUT_DIR = BASE_DIR / "lstm_runs_fine"`）
    - `save_config(config_path: Path, config_data: dict) -> None`
    - `load_config(config_path: Path) -> dict`
  - `src/lstm/model.py`: `class ActionLSTM(nn.Module)`（含 `_init_weights`，默认参数 `dropout=0.3, bidirectional=True, use_layer_norm=True, use_delta=True`）
  - `src/lstm/loss.py`: `class FocalLoss(nn.Module)`

- [ ] **Step 1: 写失败测试**

`tests/test_model.py` 完整内容：

```python
"""ActionLSTM / 标签映射 / config 读写 单元测试。"""
import json

import torch

from src.lstm.config import (
    LABEL_MAP,
    load_config,
    save_config,
    step_id_to_fine_label,
)
from src.lstm.model import ActionLSTM


def test_step_id_to_fine_label_mapping():
    assert step_id_to_fine_label("S1") == "S1_base_frame_joint"
    assert step_id_to_fine_label("S5") == "S5_final_check"
    assert step_id_to_fine_label("S6") == "background"
    assert step_id_to_fine_label(None) == "background"


def test_forward_shape_with_delta_and_bidirectional():
    model = ActionLSTM(input_size=146, hidden_size=32, num_layers=1, num_classes=6)
    model.eval()
    x = torch.randn(2, 48, 146)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 6)


def test_forward_without_improvements_matches_v1():
    model = ActionLSTM(
        input_size=146, hidden_size=32, num_layers=1, num_classes=6,
        dropout=0.0, bidirectional=False, use_layer_norm=False, use_delta=False,
    )
    model.eval()
    x = torch.randn(2, 48, 146)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2, 6)


def test_config_save_load_roundtrip(tmp_path):
    cfg_path = tmp_path / "config.json"
    data = {
        "input_size": 146,
        "hidden_size": 128,
        "num_layers": 2,
        "num_classes": 6,
        "dropout": 0.3,
        "bidirectional": True,
        "use_delta": True,
        "use_layer_norm": True,
        "target_frames": 48,
        "source_windows": [48, 72, 96],
        "label_map": [{"id": v, "label": k} for k, v in LABEL_MAP.items()],
    }
    save_config(cfg_path, data)
    assert load_config(cfg_path) == data
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert raw["label_map"][0] == {"id": 0, "label": "background"}
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_model.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'src.lstm.config'`

- [ ] **Step 3: 实现三个模块**

`src/lstm/config.py` 完整内容：

```python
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
    NUM_EPOCHS = 500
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
```

`src/lstm/model.py` 完整内容（从 `train_lstm_action_v2.py:366-440` 迁移，含 `_init_weights`）：

```python
"""ActionLSTM —— 唯一一份模型定义（训练与推理共用）。

特性（由 config.json 控制）:
- bidirectional:  双向 LSTM
- use_delta:      forward 中自动计算帧间差分并拼接 (146→292 维)
- use_layer_norm: LSTM 输出后加 LayerNorm

全部关闭时与 v1 的单向 ActionLSTM 行为完全一致。
"""
import torch
import torch.nn as nn


class ActionLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers, num_classes,
                 dropout=0.3, bidirectional=True, use_layer_norm=True, use_delta=True):
        super().__init__()
        self.use_delta = use_delta
        self.bidirectional = bidirectional
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # delta 翻倍输入维度
        lstm_input = input_size * 2 if use_delta else input_size

        self.lstm = nn.LSTM(
            input_size=lstm_input,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # BiLSTM 输出维度
        lstm_output = hidden_size * 2 if bidirectional else hidden_size

        # LayerNorm + fc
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
                param.data[n // 4: n // 2].fill_(1)

    def forward(self, x):
        """x: (batch, seq_len, input_size) → (batch, num_classes) logits"""
        if self.use_delta:
            delta = torch.cat([x[:, :1, :], x[:, 1:, :] - x[:, :-1, :]], dim=1)
            x = torch.cat([x, delta], dim=2)

        out, _ = self.lstm(x)
        return self.classifier(out[:, -1, :])
```

`src/lstm/loss.py` 完整内容（从 `train_lstm_action_v2.py:216-255` 迁移）：

```python
"""Focal Loss —— 多分类难易样本加权。"""
import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    """FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    - alpha_t: 类别权重 (与 CrossEntropyLoss weight 相同语义)
    - gamma:   聚焦参数。gamma=0 退化为加权 CrossEntropyLoss。
    """

    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha = alpha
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
        pt = torch.exp(-ce_loss)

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
```

`src/common/features.py` 顶部的 `CLASS_NAMES = ["base", "frame", "mirror", "screw"]` 改为：

```python
from src.lstm.config import CLASS_NAMES
```

（删除 features.py 内的 `CLASS_NAMES` 定义。）

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_model.py tests/test_features.py -v`
Expected: 全部 PASS

- [ ] **Step 5: 提交**

```bash
git add src/lstm/ src/common/features.py tests/test_model.py
git commit -m "feat: 提取 ActionLSTM/FocalLoss/标签映射/config 读写到 lstm 包"
```

---

### Task 4: lstm/dataset.py + extract.py（数据集与特征提取）

**Files:**
- Create: `src/lstm/dataset.py`
- Create: `src/lstm/extract.py`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Consumes: `src.lstm.config`（`Config`、`LABEL_MAP`、`step_id_to_fine_label`）；`src.common.features`（`build_feature_row`、`detect_objects`、`landmarks_to_list`）
- Produces:
  - `src/lstm/dataset.py`:
    - `resample_to_frames(seq: np.ndarray, target_frames: int) -> np.ndarray`
    - `class FeatureAugmentation`（同 `train_lstm_action_v2.py:262-299`）
    - `class ActionDataset`（同 `train_lstm_action_v2.py:306-359`，`__getitem__` 内重采样改用 `resample_to_frames`）
  - `src/lstm/extract.py`:
    - `extract_features_from_video(video_path, timeline_df, yolo_model, hands_model, max_window_size, stride, device) -> (list, list)`（同 `train_lstm_action_v2.py:494-586`，内部改用 `detect_objects`/`landmarks_to_list`/`build_feature_row`）

- [ ] **Step 1: 写失败测试**

`tests/test_dataset.py` 完整内容：

```python
"""重采样插值 / 数据增强 / ActionDataset 单元测试。"""
import numpy as np

from src.lstm.dataset import ActionDataset, FeatureAugmentation, resample_to_frames


def test_resample_to_frames_target_length():
    seq = np.random.randn(96, 146).astype(np.float32)
    out = resample_to_frames(seq, 48)
    assert out.shape == (48, 146)


def test_resample_short_sequence_clips_within_bounds():
    seq = np.random.randn(20, 146).astype(np.float32)
    out = resample_to_frames(seq, 48)
    assert out.shape == (48, 146)
    assert out[-1][0] == seq[19][0]  # 末帧裁剪到序列末尾


def test_dataset_getitem_shape_and_label():
    rng = np.random.RandomState(0)
    seqs = rng.randn(3, 96, 146).astype(np.float32)
    labels = np.array([1, 2, 3])
    ds = ActionDataset(seqs, labels, source_windows=[96], target_frames=48)
    x, y = ds[0]
    assert tuple(x.shape) == (48, 146)
    assert y.item() == 1


def test_augmentation_keeps_shape_and_dtype():
    aug = FeatureAugmentation(noise_std=0.02, time_mask_ratio=0.10, feat_mask_ratio=0.05, prob=1.0)
    seq = np.random.randn(48, 146).astype(np.float32)
    out = aug(seq)
    assert out.shape == (48, 146)
    assert out.dtype == np.float32
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_dataset.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'src.lstm.dataset'`

- [ ] **Step 3: 实现 dataset.py 与 extract.py**

`src/lstm/dataset.py` 完整内容：

```python
"""动作识别数据集、特征增强与窗口重采样。

多尺度窗口训练:
- 每个样本是 (MAX_WINDOW_SIZE, D) 的特征窗口
- __getitem__ 随机选择 source_len ∈ SOURCE_WINDOWS
- 从窗口末尾取 source_len 帧，线性插值重采样至 TARGET_FRAMES
  （与推理端 GUI 的重采样逻辑一致）
"""
import numpy as np
import torch
from torch.utils.data import Dataset


def resample_to_frames(seq: np.ndarray, target_frames: int) -> np.ndarray:
    """线性插值重采样到 target_frames 帧（训练与推理共用）。

    seq: (T, D) → (target_frames, D)，短序列会在末尾处裁剪取值。
    """
    n = len(seq)
    pos = np.linspace(0, n - 1, target_frames)
    idx = np.clip(np.round(pos).astype(int), 0, n - 1)
    return seq[idx]


class FeatureAugmentation:
    """对 (T, D) 特征序列施加随机增强（类 SpecAugment）。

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


class ActionDataset(Dataset):
    """动作识别数据集（多尺度窗口 + 可选特征增强）。"""

    def __init__(self, sequences, labels, video_ids=None, augment=False,
                 source_windows=None, target_frames=48, aug_config=None):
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

        # 多尺度重采样
        src_len = np.random.choice(self.source_windows)
        actual_len = min(src_len, len(full_seq))
        src = full_seq[-actual_len:]  # 从末尾取
        seq = resample_to_frames(src, self.target_frames)

        # 数据增强 (仅训练)
        if self.augment and self.aug is not None:
            seq = self.aug(seq)

        return torch.FloatTensor(seq), torch.LongTensor([label])[0]
```

`src/lstm/extract.py` 完整内容（从 `train_lstm_action_v2.py:494-586` 迁移，内部改用公共封装）：

```python
"""训练期特征提取：视频 → 时序特征窗口。"""
import cv2
import numpy as np
from tqdm import tqdm

from src.common.features import build_feature_row, detect_objects, landmarks_to_list
from src.lstm.config import LABEL_MAP, step_id_to_fine_label


def extract_features_from_video(
    video_path, timeline_df, yolo_model, hands_model, max_window_size, stride, device
):
    """从视频提取时序特征窗口。

    使用 max_window_size 提取大窗口配合训练时的多尺度重采样；
    每个窗口以最后一帧的时间戳匹配标注标签。

    Returns:
        sequences:  list of (max_window_size, 146) numpy arrays
        labels:     list of int class indices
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

        detections = detect_objects(yolo_model, frame, conf=0.25, device=device)
        hands_out = []
        if hands_model is not None:
            hr = hands_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if hr.multi_hand_landmarks:
                for hand_lm in hr.multi_hand_landmarks:
                    hands_out.append({"landmarks": landmarks_to_list(hand_lm)})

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
```

- [ ] **Step 4: 运行测试确认通过**

Run: `uv run pytest tests/test_dataset.py -v`
Expected: 4 个用例全部 PASS

- [ ] **Step 5: 提交**

```bash
git add src/lstm/dataset.py src/lstm/extract.py tests/test_dataset.py
git commit -m "feat: 提取数据集/增强/重采样与视频特征提取到 lstm 包"
```

---

### Task 5: lstm/train.py + lstm/predict.py + 薄入口 train_lstm.py

**Files:**
- Create: `src/lstm/train.py`
- Create: `src/lstm/predict.py`
- Create: `train_lstm.py`（项目根，薄入口）
- Test: `tests/test_predict.py`

**Interfaces:**
- Consumes: `src.lstm.config`（`Config`、`LABEL_MAP`、`LABEL_MAP_INVERSE`、`save_config`）；`src.lstm.model.ActionLSTM`；`src.lstm.loss.FocalLoss`；`src.lstm.dataset`（`ActionDataset`、`FeatureAugmentation`）；`src.lstm.extract.extract_features_from_video`；`src.common.features.create_hands_model`；`ultralytics.YOLO`
- Produces:
  - `src/lstm/train.py`:
    - `calculate_class_weights(labels) -> torch.FloatTensor`
    - `create_scheduler(optimizer, warmup_epochs, total_epochs, min_lr_ratio=0.001)`
    - `train_one_epoch(model, loader, criterion, optimizer, scaler, cfg, aug=None)`
    - `validate(model, loader, criterion, cfg)`
    - `compute_confusion_matrix(all_preds, all_labels, num_classes)`
    - `print_metrics(phase, loss, acc, per_class_correct, per_class_total, cfg)`
    - `print_confusion_matrix(cm, cfg)`
    - `train_lstm(epochs: int | None = None)`（主流程，从 `train_lstm_action_v2.py:789-1169` 迁移，修改点见下）
    - 模块常量 `WEIGHT_LOSS_NAME = "best_lstm_fine_loss.pt"`、`WEIGHT_ACC_NAME = "best_lstm_fine_acc.pt"`、`WEIGHT_DEFAULT_NAME = "best_lstm_fine.pt"`
  - `src/lstm/predict.py`: `load_model_from_config(config_path: Path, weights_path: Path, device: str) -> (ActionLSTM, dict)`
  - 根目录 `train_lstm.py`：argparse `--epochs` 可选参数，`main()` 调用 `train_lstm(epochs=args.epochs)`

- [ ] **Step 1: 写失败测试**

`tests/test_predict.py` 完整内容：

```python
"""load_model_from_config 单元测试（不依赖 GPU）。"""
import json

import torch

from src.lstm.model import ActionLSTM
from src.lstm.predict import load_model_from_config

_CONFIG = {
    "input_size": 146,
    "lstm_input_size": 292,
    "hidden_size": 32,
    "num_layers": 1,
    "num_classes": 6,
    "dropout": 0.3,
    "bidirectional": True,
    "use_delta": True,
    "use_layer_norm": True,
    "target_frames": 48,
    "source_windows": [48, 72, 96],
    "label_map": [
        {"id": 0, "label": "background"},
        {"id": 1, "label": "S1_base_frame_joint"},
    ],
}


def test_load_model_from_config_restores_structure(tmp_path):
    cfg_path = tmp_path / "config.json"
    w_path = tmp_path / "best.pt"
    cfg_path.write_text(json.dumps(_CONFIG), encoding="utf-8")

    ref = ActionLSTM(input_size=146, hidden_size=32, num_layers=1, num_classes=6)
    torch.save(ref.state_dict(), w_path)

    model, loaded_cfg = load_model_from_config(cfg_path, w_path, "cpu")
    assert loaded_cfg["hidden_size"] == 32
    assert loaded_cfg["bidirectional"] is True
    model.eval()
    x = torch.randn(1, 48, 146)
    with torch.no_grad():
        assert tuple(model(x).shape) == (1, 6)
```

- [ ] **Step 2: 运行测试确认失败**

Run: `uv run pytest tests/test_predict.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'src.lstm.predict'`

- [ ] **Step 3: 实现 src/lstm/predict.py**

```python
"""推理辅助：从 config.json 恢复模型结构与权重（GUI 复用）。"""
import json
from pathlib import Path

import torch

from src.lstm.model import ActionLSTM


def load_model_from_config(config_path, weights_path, device: str):
    """读取 config.json，构建 ActionLSTM 并加载权重。

    Returns:
        (model, config) —— model 已 eval 模式，config 为原始 dict
    """
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    model = ActionLSTM(
        input_size=config.get("input_size", 146),
        hidden_size=config["hidden_size"],
        num_layers=config["num_layers"],
        num_classes=config["num_classes"],
        dropout=config.get("dropout", 0.3),
        bidirectional=config.get("bidirectional", True),
        use_layer_norm=config.get("use_layer_norm", True),
        use_delta=config.get("use_delta", True),
    ).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    return model, config
```

- [ ] **Step 4: 实现 src/lstm/train.py**

从 `train_lstm_action_v2.py` 迁移以下函数（原样复制，函数体不变）：
- `calculate_class_weights`（593-609 行）
- `create_scheduler` + 内部 `lr_lambda`（616-631 行）
- `train_one_epoch`（638-711 行）
- `validate`（714-749 行）
- `compute_confusion_matrix`（752-757 行）
- `print_metrics`（760-772 行，内部引用 `LABEL_MAP_INVERSE`，改为 `from src.lstm.config import LABEL_MAP_INVERSE`）
- `print_confusion_matrix`（775-782 行）

然后迁移 `train_lstm` 主流程（789-1169 行），做以下**必要修改**：

1. 顶部导入：

```python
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
```

2. `def train_lstm(epochs: int | None = None):`，函数体开头 `cfg = Config()` 之后插入：

```python
    if epochs is not None:
        cfg.NUM_EPOCHS = epochs
        print(f"  覆盖训练轮数: {cfg.NUM_EPOCHS} (--epochs)")
```

3. YOLO 模型加载保持（`yolo = YOLO(str(cfg.YOLO_MODEL_PATH))` 或回退 `yolo = YOLO("yolov8s.pt")`）。

4. MediaPipe 初始化（原 843-849 行）替换为：

```python
    hands_model = create_hands_model()
```

5. 逐帧特征提取调用（原 884-887 行）改为调用已迁移的 `extract_features_from_video`（签名不变）。

6. 权重保存文件名（原 1087、1100、1114-1115、1160 行）全部替换为模块常量：

```python
    torch.save(model.state_dict(), cfg.OUTPUT_DIR / WEIGHT_LOSS_NAME)
    ...
    torch.save(model.state_dict(), cfg.OUTPUT_DIR / WEIGHT_ACC_NAME)
    ...
    best_loss_path = cfg.OUTPUT_DIR / WEIGHT_LOSS_NAME
    default_path = cfg.OUTPUT_DIR / WEIGHT_DEFAULT_NAME
    if best_loss_path.exists():
        shutil.copy(best_loss_path, default_path)
    ...
    acc_path = cfg.OUTPUT_DIR / WEIGHT_ACC_NAME
```

7. config_data 构造与写出（原 1120-1155 行）保持不变，最后的 `json.dump` 改为：

```python
    config_path = cfg.OUTPUT_DIR / "config.json"
    save_config(config_path, config_data)
```

8. 删除文件尾部"推理代码同步指南"注释块（原 1172-1212 行）——代码已统一，无需同步。

- [ ] **Step 5: 实现根目录薄入口 train_lstm.py**

```python
"""LSTM 动作识别模型训练入口（薄封装，逻辑在 src.lstm.train）。"""
import src.common.pytorch_env  # noqa: F401  先于 torch 生效

src.common.pytorch_env.sanitize_path_for_torch()

import argparse

from src.lstm.train import train_lstm  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="LSTM 动作识别模型训练")
    parser.add_argument(
        "--epochs", type=int, default=None,
        help="覆盖训练轮数（默认使用 Config.NUM_EPOCHS=500；冒烟测试可用 --epochs 1）",
    )
    args = parser.parse_args()
    train_lstm(epochs=args.epochs)


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: 运行测试确认通过**

Run: `uv run pytest tests/test_predict.py -v`
Expected: PASS

Run: `uv run python -c "from src.lstm.train import train_lstm; from src.lstm.predict import load_model_from_config; print('lstm 模块导入 OK')"`
Expected: 打印 `lstm 模块导入 OK`

- [ ] **Step 7: 提交**

```bash
git add src/lstm/train.py src/lstm/predict.py train_lstm.py tests/test_predict.py
git commit -m "feat: 提取训练主流程与推理加载到 lstm 包，新增 train_lstm 入口"
```

---

### Task 6: yolo/train.py + 薄入口 train_yolo.py

**Files:**
- Create: `src/yolo/__init__.py`（空）
- Create: `src/yolo/train.py`
- Create: `train_yolo.py`（项目根）
- Delete: `train_yolo_mirror.py`（`git rm`）

**Interfaces:**
- Consumes: `src.common.paths.DATA_YAML`、`RUNS_DETECT_DIR`
- Produces: `src/yolo/train.py: train_yolo() -> None`；根目录 `train_yolo.py` 薄入口

- [ ] **Step 1: 实现 src/yolo/train.py**

从 `train_yolo_mirror.py` 迁移（训练参数逐项保留），改用 paths 常量：

```python
"""YOLOv8 检测模型训练（镜像螺丝装配场景，4 类目标）。"""
from ultralytics import YOLO

from src.common.paths import DATA_YAML, RUNS_DETECT_DIR


def train_yolo():
    model = YOLO("yolov8s.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=80,
        imgsz=960,
        batch=8,
        workers=4,
        device=0,
        project=str(RUNS_DETECT_DIR),
        name="yolov8s_mirror_v14_no_earlystop",
        patience=0,  # 关闭 EarlyStopping，完整跑完 epochs
        pretrained=True,
        optimizer="auto",
        amp=True,
        cache=False,
        verbose=True,
    )


if __name__ == "__main__":
    train_yolo()
```

- [ ] **Step 2: 实现根目录薄入口 train_yolo.py**

```python
"""YOLOv8 训练入口（薄封装，逻辑在 src.yolo.train）。"""
import src.common.pytorch_env  # noqa: F401  先于 torch 生效

src.common.pytorch_env.sanitize_path_for_torch()

from src.yolo.train import train_yolo  # noqa: E402


if __name__ == "__main__":
    train_yolo()
```

- [ ] **Step 3: 删除旧文件并验证**

```bash
git rm train_yolo_mirror.py
```

Run: `uv run python -c "from src.yolo.train import train_yolo; print('yolo 模块导入 OK')"`
Expected: 打印 `yolo 模块导入 OK`

- [ ] **Step 4: 提交**

```bash
git add src/yolo/ train_yolo.py
git commit -m "refactor: YOLO 训练迁入 src/yolo/train.py，新增 train_yolo 入口"
```

---

### Task 7: GUI 拆分（draw / components / worker / app）

**Files:**
- Create: `src/gui/__init__.py`（空）
- Create: `src/gui/draw.py`
- Create: `src/gui/components.py`
- Create: `src/gui/worker.py`
- Create: `src/gui/app.py`
- Modify: `ai_sop_gui.py`（根目录：**先** `git rm` 删除旧 v1 文件，**再**创建新的薄入口文件）

**Interfaces:**
- Consumes: `src.common.paths`（`BASE_DIR`、`TIMELINE_CSV`、`YOLO_MODEL_PATH`、`LSTM_MODEL_PATH`、`LSTM_CONFIG_PATH`、`RUNS_GUI_DIR`、`UI_BG_PATH`）；`src.common.features`（`build_feature_row`、`create_hands_model`、`detect_objects`、`landmarks_to_list`）；`src.lstm.config`（`SOURCE_WINDOWS`、`TARGET_FRAMES`、`step_id_to_fine_label`）；`src.lstm.dataset.resample_to_frames`；`src.lstm.predict.load_model_from_config`；`ultralytics.YOLO`
- Produces:
  - `src/gui/draw.py`: 常量 `YOLO_BOX_THICKNESS=3`、`YOLO_TEXT_SIZE=38`、`YOLO_TEXT_OFFSET_Y=36`、`HAND_LANDMARK_THICKNESS=4`、`HAND_CONNECTION_THICKNESS=4`、`HAND_CIRCLE_RADIUS=5`、`ACTION_CN_MAP`、`YOLO_CN_MAP`；函数 `bgr_to_qimage`、`to_beijing_time_str`、`action_to_cn`、`_load_font`、`draw_yolo_boxes_cn`
  - `src/gui/components.py`: `AspectRatioLabel`、`ActionCard`
  - `src/gui/worker.py`: 常量 `S1_SWITCH_MARGIN=0.05`、`S1_SWITCH_MIN_CONF=0.40`、`CONFIRM_FRAMES_FIXED=8`、`STEP_MIN_STAGE_SEC=0.8`、`DEFAULT_ACTION_DEFS`；`@dataclass RuntimeParams`、`@dataclass ActionRuntime`、`class InferenceWorker(QThread)`
  - `src/gui/app.py`: `class MainWindow(QMainWindow)` + `def main()`

- [ ] **Step 1: 删除旧 v1 ai_sop_gui.py，创建 src/gui/draw.py**

```bash
git rm ai_sop_gui.py
```

`src/gui/draw.py` 完整内容（迁移自 `ai_sop_gui_v2.py:235-277` 与常量 82-87、96-109）：

```python
"""GUI 绘制工具：BGR/QImage 转换、中文字体、YOLO 检测框与中文文案。"""
from datetime import datetime, timedelta, timezone
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from PyQt5 import sip
from PyQt5.QtGui import QImage

# ── 绘制常量 ──
YOLO_BOX_THICKNESS = 3
YOLO_TEXT_SIZE = 38
YOLO_TEXT_OFFSET_Y = 36
HAND_LANDMARK_THICKNESS = 4
HAND_CONNECTION_THICKNESS = 4
HAND_CIRCLE_RADIUS = 5

ACTION_CN_MAP = {
    "S1_base_frame_joint": "安装底座与骨架连接处",
    "S2_frame_mirror_fix": "固定骨架与镜面",
    "S3_right_screw": "安装右边螺丝",
    "S4_left_screw": "安装左边螺丝",
    "S5_final_check": "安装完成检查",
    "background": "背景",
}
YOLO_CN_MAP = {
    "base": "底座",
    "frame": "骨架",
    "mirror": "镜面",
    "screw": "螺丝",
}


def bgr_to_qimage(frame: np.ndarray) -> QImage:
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    h, w, c = rgb.shape
    bytes_per_line = c * w
    return QImage(sip.voidptr(rgb.data), w, h, bytes_per_line, QImage.Format_RGB888).copy()


def to_beijing_time_str() -> str:
    tz = timezone(timedelta(hours=8))
    return datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")


def action_to_cn(label: str) -> str:
    return ACTION_CN_MAP.get(label, label)


def _load_font(font_size: int = YOLO_TEXT_SIZE) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for fp in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"]:
        try:
            return ImageFont.truetype(fp, font_size)
        except Exception:
            continue
    return ImageFont.load_default()


def draw_yolo_boxes_cn(frame: np.ndarray, boxes, names_map: dict):
    vis = frame.copy()
    if boxes is None:
        return vis

    pil_img = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil_img)
    font = _load_font(YOLO_TEXT_SIZE)

    for box in boxes:
        cls_id = int(box.cls[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        cls_name = names_map.get(cls_id, str(cls_id))
        cls_cn: str | Any = YOLO_CN_MAP.get(cls_name, cls_name)
        draw.rectangle([x1, y1, x2, y2], outline=(60, 220, 120), width=YOLO_BOX_THICKNESS)
        draw.text((x1, max(2, y1 - YOLO_TEXT_OFFSET_Y)), cls_cn, fill=(60, 220, 120), font=font)

    return cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
```

- [ ] **Step 2: 实现 src/gui/components.py**

从 `ai_sop_gui_v2.py` 迁移 `AspectRatioLabel`（652-670 行）与 `ActionCard`（673-725 行），原样复制（含所需 imports：`QFrame`、`QLabel`、`QVBoxLayout`、`QSizePolicy`、`QPixmap`、`Qt`、`Path`、`Optional`）。

- [ ] **Step 3: 实现 src/gui/worker.py**

迁移 `RuntimeParams`（112-120）、`ActionRuntime`（123-132）、`InferenceWorker`（280-649），做以下**必要修改**：

1. 顶部导入与常量（替换原 17-109 行中不迁移的部分）：

```python
"""推理线程：加载模型 → 逐帧检测 → 特征 → LSTM 多尺度推理 → 顺序门控。"""
import csv
import json
import shutil
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from PyQt5.QtCore import QThread, pyqtSignal
from ultralytics import YOLO

from src.common.features import (
    build_feature_row,
    create_hands_model,
    detect_objects,
    landmarks_to_list,
)
from src.common.paths import (
    LSTM_CONFIG_PATH,
    LSTM_MODEL_PATH,
    RUNS_GUI_DIR,
    TIMELINE_CSV,
    YOLO_MODEL_PATH,
)
from src.gui.draw import action_to_cn, bgr_to_qimage, to_beijing_time_str
from src.lstm.config import SOURCE_WINDOWS, TARGET_FRAMES, step_id_to_fine_label
from src.lstm.dataset import resample_to_frames
from src.lstm.predict import load_model_from_config

# ── 推理门控常量 ──
S1_SWITCH_MARGIN = 0.05
S1_SWITCH_MIN_CONF = 0.40
CONFIRM_FRAMES_FIXED = 8
STEP_MIN_STAGE_SEC = 0.8

DEFAULT_ACTION_DEFS = [
    ("第一步：安装底座与骨架连接处", "S1_base_frame_joint"),
    ("第二步：固定骨架与镜面", "S2_frame_mirror_fix"),
    ("第三步：安装右边螺丝", "S3_right_screw"),
    ("第四步：安装左边螺丝", "S4_left_screw"),
    ("第五步：安装完成检查", "S5_final_check"),
]
```

（删除本地 `ActionLSTM` 类与本地 `build_feature_row` 定义 —— 已从 src 导入。）

2. `_load_models`（原 317-343 行）改为：

```python
    def _load_models(self):
        self.lstm, config = load_model_from_config(LSTM_CONFIG_PATH, LSTM_MODEL_PATH, self.device)
        self.id2label = {int(x["id"]): x["label"] for x in config["label_map"]}
        self.label2id = {v: k for k, v in self.id2label.items()}

        self.yolo = YOLO(str(YOLO_MODEL_PATH))
        self.hands = create_hands_model()
```

3. `_build_actions`（原 345-371 行）中 `fine_label_from_row(r["step_id"], ...)` 调用改为：

```python
                        fine = step_id_to_fine_label(r["step_id"])
```

4. `run` 推理循环（原 402-617 行）中：
   - YOLO 预测 + 检测构建（436-453 行）替换为：

```python
                res = self.yolo.predict(frame, verbose=False, conf=self.params.yolo_conf, device=self.device)[0]
                if self.params.show_boxes:
                    vis = draw_yolo_boxes_cn(frame, res.boxes, self.yolo.names)
                else:
                    vis = frame.copy()

                detections = detect_objects(self.yolo, frame, conf=self.params.yolo_conf, device=self.device)
```

     （顶部导入补 `from src.gui.draw import draw_yolo_boxes_cn`。）
   - 手部处理（455-473 行）中 `lms = [[float(lm.x), float(lm.y), float(lm.z)] for lm in hand_lm.landmark]` 替换为 `lms = landmarks_to_list(hand_lm)`；绘制关键点逻辑（需 `hand_lm` 对象本身与 `mp_hands.HAND_CONNECTIONS`）保持：

```python
                rgb_raw = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                hands_out = []

                if self.hands:
                    hr = self.hands.process(rgb_raw)
                    landmarks = getattr(hr, "multi_hand_landmarks")

                    if landmarks:
                        for hidx, hand_lm in enumerate(landmarks):
                            if self.params.show_keypoints:
                                mp_draw.draw_landmarks(
                                    vis,
                                    hand_lm,
                                    list(mp_hands.HAND_CONNECTIONS),
                                    mp_draw.DrawingSpec(color=(0, 255, 140), thickness=HAND_LANDMARK_THICKNESS, circle_radius=HAND_CIRCLE_RADIUS),
                                    mp_draw.DrawingSpec(color=(0, 220, 120), thickness=HAND_CONNECTION_THICKNESS, circle_radius=HAND_CIRCLE_RADIUS),
                                )
                            lms = landmarks_to_list(hand_lm)
                            hands_out.append({"hand_index": hidx, "landmarks": lms})
```

     （顶部导入补 `from mediapipe.python.solutions import drawing_utils as mp_draw` 与 `hands as mp_hands`，绘制常量从 `src.gui.draw` 导入。）
   - 重采样（502-505 行）替换为：

```python
                        seq = resample_to_frames(feat_arr[-src_len:], TARGET_FRAMES)
```

   - `feat_queue = deque(maxlen=max(SOURCE_WINDOWS))`（416 行）与 `for src_len in SOURCE_WINDOWS`（498 行）保持（SOURCE_WINDOWS 已从 `src.lstm.config` 导入）。
   - 其余逻辑（投票、顺序门控、事件、日志）原样保留。

5. 方法 `_save_logs`（618-649 行）原样迁移。

- [ ] **Step 4: 实现 src/gui/app.py**

从 `ai_sop_gui_v2.py` 迁移 `MainWindow`（728-1117）与 `main`（1120-1125），做以下**必要修改**：

1. 顶部导入：

```python
"""GUI 主窗口（MainWindow）与应用入口。"""
import sys
from pathlib import Path
from typing import List, Optional

import cv2
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont, QImage, QPixmap
from PyQt5.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from src.common.paths import BASE_DIR, UI_BG_PATH
from src.gui.components import ActionCard
from src.gui.draw import ACTION_CN_MAP, bgr_to_qimage
from src.gui.worker import CONFIRM_FRAMES_FIXED, InferenceWorker, RuntimeParams
```

2. 窗口标题 `"AI-SOP 动作识别系统 V2"` 改为 `"AI-SOP 动作识别系统"`（两处：`setWindowTitle` 与 `lbl_title`，去 v2 后缀）。
3. `on_import_video` 中 `str(BASE_DIR / "video")` 保持。
4. `main()` 原样。

- [ ] **Step 5: 创建根目录薄入口 ai_sop_gui.py**

```python
"""AI-SOP 动作识别系统 GUI 入口（薄封装，逻辑在 src.gui.app）。"""
import src.common.pytorch_env  # noqa: F401  先于 torch 生效

src.common.pytorch_env.sanitize_path_for_torch()

from src.gui.app import main  # noqa: E402


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: 验证**

Run: `uv run python -c "from src.gui.app import MainWindow; from src.gui.worker import InferenceWorker; from src.gui.components import ActionCard; from src.gui.draw import draw_yolo_boxes_cn; print('gui 模块导入 OK')"`
Expected: 打印 `gui 模块导入 OK`

Run（offscreen 冒烟，验证 MainWindow 可实例化；若环境无法创建 QApplication 报错则记录并继续，不阻塞）:
`QT_QPA_PLATFORM=offscreen uv run python -c "from PyQt5.QtWidgets import QApplication; import sys; from src.gui.app import MainWindow; app = QApplication(sys.argv); w = MainWindow(); print('MainWindow 实例化 OK'); w.close()"`
Expected: 打印 `MainWindow 实例化 OK`

- [ ] **Step 7: 提交**

```bash
git add src/gui/ ai_sop_gui.py
git commit -m "refactor: GUI 拆分为 draw/components/worker/app 模块，新增 ai_sop_gui 入口"
```

---

### Task 8: 删除 v1、迁移输出目录与权重、清理旧文件

**Files:**
- Delete: `train_lstm_action.py`（v1 训练脚本，`git rm`）
- Delete: `train_lstm_action_v2.py`（旧 v2 单文件，逻辑已迁入 src，`git rm`）
- Delete: `ai_sop_gui_v2.py`（旧 v2 单文件，逻辑已迁入 src，`git rm`）
- Delete: `_pytorch_env.py`（根目录旧模块，已迁入 `src/common/pytorch_env.py`）
- Delete: `lstm_runs_fine/`（v1 旧权重目录，文件系统删除，未追踪）
- Move: `lstm_runs_fine_v2/` → `lstm_runs_fine/`（文件系统移动，未追踪）
- Rename: `lstm_runs_fine/best_lstm_fine_v2.pt → best_lstm_fine.pt`、`best_lstm_fine_v2_loss.pt → best_lstm_fine_loss.pt`、`best_lstm_fine_v2_acc.pt → best_lstm_fine_acc.pt`
- Move: `runs_gui_v2/` → `runs_gui/`（合并，文件系统移动，未追踪）

- [ ] **Step 1: 删除 v1 与旧 v2 单文件脚本**

```bash
git rm train_lstm_action.py train_lstm_action_v2.py ai_sop_gui_v2.py
rm _pytorch_env.py
```

- [ ] **Step 2: 迁移权重与输出目录**

```bash
# 删除 v1 旧权重目录
rm -rf lstm_runs_fine

# v2 权重目录迁移并去 v2 后缀
mv lstm_runs_fine_v2 lstm_runs_fine
mv lstm_runs_fine/best_lstm_fine_v2.pt lstm_runs_fine/best_lstm_fine.pt
mv lstm_runs_fine/best_lstm_fine_v2_loss.pt lstm_runs_fine/best_lstm_fine_loss.pt
mv lstm_runs_fine/best_lstm_fine_v2_acc.pt lstm_runs_fine/best_lstm_fine_acc.pt

# 合并 v2 GUI 输出到保留的 runs_gui/
mv runs_gui_v2/* runs_gui/
rmdir runs_gui_v2
```

验证：

```bash
ls lstm_runs_fine/
ls runs_gui/ | head
```

Expected: `lstm_runs_fine/` 包含 `config.json` 与 3 个 `best_lstm_fine*.pt`；`runs_gui/` 含迁移的子目录。

- [ ] **Step 3: 全仓检查残留引用**

```bash
grep -rn "lstm_runs_fine_v2\|runs_gui_v2\|best_lstm_fine_v2\|train_lstm_action_v2\|ai_sop_gui_v2\|_pytorch_env" --include="*.py" --include="*.md" .
```

Expected: 无匹配（docs/ 中的历史说明除外）。若仍有残留引用，修正为新的 `src` 模块路径。

- [ ] **Step 4: 提交**

```bash
git add -A
git commit -m "chore: 删除 v1 与旧 v2 单文件，迁移输出目录与权重去 v2 后缀"
```

---

### Task 9: 更新 AGENT.md 与 README.md

**Files:**
- Modify: `AGENT.md`
- Modify: `README.md`

- [ ] **Step 1: 更新 AGENT.md**

将 `## Commands` 改为：

```markdown
## Commands

```bash
uv sync                                # install deps (uv, not pip)
uv run python train_yolo.py            # train YOLO → runs_detect/
uv run python train_lstm.py            # train LSTM → lstm_runs_fine/ (--epochs N 可覆盖轮数)
uv run python ai_sop_gui.py            # GUI → runs_gui/
uv run python check_cudnn.py           # cuDNN env smoke check (CUDA conv2d)
uv run pytest                          # regression tests (tests/)
```
```

将 `## Architecture` 改写为：

```markdown
## Architecture

**Inference pipeline:** frame → YOLOv8 (4 classes, 20 dims) + MediaPipe Hands (126 dims) → 146-D vector via `src.common.features.build_feature_row()` → sliding deque → three source windows (48/72/96) resampled to 48 frames → LSTM → majority vote + 5-frame history. **Sequential gating:** expected step must clear LSTM threshold for `CONFIRM_FRAMES_FIXED` (8) consecutive frames; `STEP_MIN_STAGE_SEC` (0.8 s) blocks instant triggers.

**Module layout (单一来源):**
- `src/common/paths.py` — 所有路径常量（唯一出现 `E:/Git/action_sop` 的地方）
- `src/common/features.py` — `build_feature_row()` (146-D)、`detect_objects()`、`create_hands_model()`、`landmarks_to_list()`
- `src/lstm/` — `config.py`(Config/标签映射/config.json 读写)、`model.py`(ActionLSTM)、`loss.py`(FocalLoss)、`dataset.py`(ActionDataset/增强/重采样)、`extract.py`(视频特征提取)、`train.py`(训练主流程)、`predict.py`(load_model_from_config)
- `src/yolo/train.py` — YOLOv8 训练
- `src/gui/` — `app.py`(MainWindow/入口)、`worker.py`(InferenceWorker)、`components.py`(ActionCard 等)、`draw.py`(绘制/中文文案)
- 根目录 `train_lstm.py` / `train_yolo.py` / `ai_sop_gui.py` 为薄入口
```

将 `## Key files` 改为：

```markdown
**Key files:**
- `assets/full_timeline_10videos_template.csv` — annotations
- `yolo/data.yaml` — YOLO dataset config (train/val/test images, 4 classes)
- `lstm_runs_fine/{best_lstm_fine.pt,config.json}` — weights + hyperparams/label_map (6 classes: background + S1–S5)
```

将 `## Conventions` 中关于 `_pytorch_env`、路径与输出目录的条目改为：

```markdown
- 入口脚本与所有模块在 `import torch` 前调用 `src.common.pytorch_env.sanitize_path_for_torch()`；根目录 `_pytorch_env.py` 已迁移至 `src/common/pytorch_env.py`。
- 路径硬编码 `E:/Git/action_sop` 只存在于 `src/common/paths.py`。
- Import MediaPipe as `mediapipe.python.solutions.hands` / `.drawing_utils` (not `mp.solutions.hands`)。
- 输出目录：`runs_gui/`、`lstm_runs_fine/`、`runs_detect/`（已去 v2 后缀）。
```

- [ ] **Step 2: 更新 README.md**

- 第 6 节"目录结构（核心）"替换为：

```text
.
├─ train_lstm.py                    # LSTM 训练入口（薄封装）
├─ train_yolo.py                    # YOLO 训练入口（薄封装）
├─ ai_sop_gui.py                    # GUI 入口（薄封装）
├─ src/
│  ├─ common/                       # 共享：路径常量、146-D 特征、YOLO/MediaPipe 封装
│  ├─ lstm/                         # LSTM：config/model/loss/dataset/extract/train/predict
│  ├─ yolo/                         # YOLO 训练
│  └─ gui/                          # GUI：app/worker/components/draw
├─ assets/full_timeline_10videos_template.csv
├─ video/
├─ yolo/                            # train/val/test images + labels + data.yaml
├─ runs_detect/                     # YOLO训练输出
└─ lstm_runs_fine/                  # LSTM 权重与配置（best_lstm_fine.pt + config.json）
```

- 第 7 节命令中若提到 `train_lstm_action_v2.py` / `ai_sop_gui_v2.py` 统一改为新入口名（`python train_lstm.py` / `python ai_sop_gui.py`）。
- 第 3.3 节"以 requirements.txt 为准"改为"以 pyproject.toml 为准"（README 已过时，AGENT.md 已注明）。

- [ ] **Step 3: 提交**

```bash
git add AGENT.md README.md
git commit -m "docs: 更新 AGENT.md 与 README.md 反映 src/ 模块化结构"
```

---

### Task 10: 全量验证

**Files:** 无新文件；仅验证

- [ ] **Step 1: 全量测试**

Run: `uv run pytest -v`
Expected: 全部 PASS（test_cudnn 的 GPU 冒烟无 GPU 时 SKIP）

- [ ] **Step 2: 全模块导入检查**

Run:
```bash
uv run python -c "import src.common.paths, src.common.features, src.common.pytorch_env, src.lstm.config, src.lstm.model, src.lstm.loss, src.lstm.dataset, src.lstm.extract, src.lstm.train, src.lstm.predict, src.yolo.train, src.gui.app, src.gui.worker, src.gui.components, src.gui.draw; print('全部模块导入 OK')"
```
Expected: 打印 `全部模块导入 OK`

- [ ] **Step 3: 入口可启动性（不实际训练）**

Run: `uv run python train_lstm.py --help`
Expected: 打印 argparse 帮助（含 `--epochs`）

Run: `uv run python -c "import ast; ast.parse(open('train_yolo.py', encoding='utf-8').read()); print('train_yolo 语法 OK')"`
Expected: 打印 `train_yolo 语法 OK`

- [ ] **Step 4: 冒烟训练（可选，需 GPU 与数据；环境不允许则跳过并记录）**

Run: `uv run python train_lstm.py --epochs 1`
Expected: 开始特征提取与训练循环。若因缺 GPU/视频数据报错，记录错误并说明（不阻塞交付——行为红线由单测保证）。

- [ ] **Step 5: 最终提交（若验证中有文件修正）**

```bash
git add -A
git commit -m "chore: 重构收尾验证"
```

---

## Self-Review

**1. Spec coverage（对照设计文档章节）：**
- §3 目标目录结构 → Task 1（骨架/paths/pytorch_env）、Task 2（features）、Task 3（lstm config/model/loss）、Task 4（dataset/extract）、Task 5（train/predict/入口）、Task 6（yolo）、Task 7（gui）、Task 8（迁移）
- §5 行为保持红线 → 各任务明确"值逐项保留"；权重名去 v2 后缀在 Task 5（训练保存名）与 Task 8（实际迁移）落实
- §6 测试与验证 → Task 2/3/4/5 的 TDD 测试 + Task 10 全量验证
- §7 迁移步骤 1-8 → Task 1-10 一一对应
- v1 删除（脚本+权重）→ Task 8；`runs_gui/` 保留 → Task 8 用合并而非删除

**2. Placeholder scan:** 无 TBD/TODO；所有代码步骤均给出完整代码或精确的源文件行号迁移指令。Task 7 Step 1 的 `git rm ai_sop_gui.py` 顺序已显式说明（先删旧 v1 再建新薄入口）。

**3. Type consistency:**
- `build_feature_row(detections, hands, frame_w, frame_h) -> np.ndarray(146,)` 在 Task 2 定义，Task 4/7 使用，签名一致。
- `resample_to_frames(seq, target_frames) -> np.ndarray` 在 Task 4 定义，Task 7 worker 使用。
- `load_model_from_config(config_path, weights_path, device) -> (model, dict)` 在 Task 5 定义，Task 7 worker 使用。
- `step_id_to_fine_label(step_id) -> str` 在 Task 3 定义，Task 4 extract 与 Task 7 worker 使用。
- `create_hands_model()` / `detect_objects(...)` / `landmarks_to_list(...)` 在 Task 2 定义，Task 4/7 使用。
- `Config.NUM_EPOCHS` 可被 `train_lstm(epochs=...)` 覆盖，入口 `--epochs` 与签名一致。
