"""YOLOv8 检测模型训练（镜像螺丝装配场景，4 类目标）。"""
import shutil

from ultralytics import YOLO

from src.common.paths import DATA_YAML, WEIGHTS_YOLO_DIR

# YOLO 训练输出子目录名（与 model.train(name=...) 保持一致）
RUN_NAME = "yolov8s_mirror_v14_no_earlystop"


def train_yolo():
    model = YOLO("yolov8s.pt")
    model.train(
        data=str(DATA_YAML),
        epochs=80,
        imgsz=960,
        batch=8,
        workers=4,
        device=0,
        project=str(WEIGHTS_YOLO_DIR),
        name=RUN_NAME,
        patience=0,  # 关闭 EarlyStopping，完整跑完 epochs
        pretrained=True,
        optimizer="auto",
        amp=True,
        cache=False,
        verbose=True,
    )

    # 训练完成后，把最佳权重同步到 weights/yolo/best.pt（GUI 与 LSTM 训练加载该路径）
    best_pt = WEIGHTS_YOLO_DIR / RUN_NAME / "weights" / "best.pt"
    if best_pt.exists():
        dest = WEIGHTS_YOLO_DIR / "best.pt"
        shutil.copy(best_pt, dest)
        print(f"已同步最佳权重: {dest}")
    else:
        print(f"警告: 未找到训练输出 {best_pt}，跳过权重同步")


if __name__ == "__main__":
    train_yolo()
