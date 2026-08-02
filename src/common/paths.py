"""集中管理所有路径常量（唯一允许出现 E:/Git/action_sop 绝对路径的文件）。

约定：GUI 与训练脚本统一从这里取路径，避免各文件各自拼路径。

目录结构（2026-08 重构）：
  data/         训练数据（videos / annotations / yolo 数据集）
  weights/      最终模型权重（yolo / lstm）—— YOLO/LSTM 训练输出也写入 weights/
  assets/       UI 资源（背景图、截图）
  runs_gui/     GUI 输出
"""
from pathlib import Path

# 项目根（保留历史硬编码约定，勿改为相对路径）
BASE_DIR = Path(r"E:/Git/action_sop")

# ── 训练数据 ──
DATA_DIR = BASE_DIR / "data"
DATA_VIDEO_DIR = DATA_DIR / "videos"                 # LSTM 训练视频
DATA_ANNOTATIONS_DIR = DATA_DIR / "annotations"      # 时序标注 CSV
TIMELINE_CSV = DATA_ANNOTATIONS_DIR / "full_timeline_10videos_template.csv"
DATA_YOLO_DIR = DATA_DIR / "yolo"                    # YOLO 数据集 (train/val/test)
DATA_YAML = DATA_YOLO_DIR / "data.yaml"

# ── 模型权重 ──
WEIGHTS_DIR = BASE_DIR / "weights"
WEIGHTS_YOLO_DIR = WEIGHTS_DIR / "yolo"
YOLO_MODEL_PATH = WEIGHTS_YOLO_DIR / "best.pt"
WEIGHTS_LSTM_DIR = WEIGHTS_DIR / "lstm"
LSTM_MODEL_PATH = WEIGHTS_LSTM_DIR / "best_lstm_fine.pt"
LSTM_CONFIG_PATH = WEIGHTS_LSTM_DIR / "config.json"

# ── 输出目录 ──
RUNS_GUI_DIR = BASE_DIR / "runs_gui"

# UI 资源
UI_BG_PATH = BASE_DIR / "assets/背景图片.jpg"
