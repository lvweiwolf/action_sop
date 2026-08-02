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
