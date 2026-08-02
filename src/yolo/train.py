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
