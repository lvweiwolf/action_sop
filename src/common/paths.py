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
