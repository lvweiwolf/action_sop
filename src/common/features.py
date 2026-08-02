"""帧级特征构建（唯一一份 146-D 特征定义，训练与 GUI 共用）。

维度结构: 4 类 YOLO 检测 × 5 维 [conf, cx/w, cy/h, w/fw, h/fh] = 20 维
         + 2 只手 × 21 关键点 × 3 坐标 (x, y, z) = 126 维
         = 146 维
"""
import numpy as np

from src.lstm.config import CLASS_NAMES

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
