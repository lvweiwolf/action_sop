"""GUI 可复用组件：保持宽高比的视频标签与单步动作卡片。"""
from pathlib import Path
from typing import Optional

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QFrame, QLabel, QSizePolicy, QVBoxLayout


class AspectRatioLabel(QLabel):
    def __init__(self, text="", ratio_w=16, ratio_h=9, parent=None):
        super().__init__(text, parent)
        self.ratio_w = ratio_w
        self.ratio_h = ratio_h
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

    def set_ratio(self, ratio_w: int, ratio_h: int):
        if ratio_w <= 0 or ratio_h <= 0:
            return
        self.ratio_w = ratio_w
        self.ratio_h = ratio_h
        self.updateGeometry()

    def resizeEvent(self, a0):
        super().resizeEvent(a0)
        w = max(1, self.width())
        h = int(w * self.ratio_h / self.ratio_w)
        self.setFixedHeight(h)


class ActionCard(QFrame):
    def __init__(self, idx: int, name: str, parent=None):
        super().__init__(parent)
        self.idx = idx
        self.name = name

        self.setFrameShape(QFrame.StyledPanel)
        self.setMinimumSize(190, 185)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        self.lbl_title = QLabel(name)
        self.lbl_status = QLabel("状态: 未开始")
        self.lbl_image = AspectRatioLabel("截图", 16, 9)
        self.lbl_image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_meta = QLabel("--")

        layout.addWidget(self.lbl_title)
        layout.addWidget(self.lbl_status)
        layout.addWidget(self.lbl_image)
        layout.addWidget(self.lbl_meta)

    def apply_style(self, alpha: int):
        a = max(0, min(100, int(alpha)))
        card_bg = int(a * 1.6)
        self.setStyleSheet(
            f"QFrame {{ background: rgba(8,22,44,{card_bg}); border: 1px solid rgba(75,170,255,0.68); border-radius: 12px; }}"
        )
        self.lbl_title.setStyleSheet("color: #d7f2ff; font-weight: 700; font-size: 20px;")
        self.lbl_status.setStyleSheet("color: #bde8ff; font-size: 16px;")
        self.lbl_image.setStyleSheet(
            f"background: rgba(4,14,28,{max(20, card_bg-30)}); color: #9fdfff; border: 1px dashed rgba(90,190,255,0.68); border-radius: 8px;"
        )
        self.lbl_meta.setStyleSheet("color: #9fdfff; font-size: 15px;")

    def set_status(self, status: str, info: str = "--"):
        self.lbl_status.setText(f"状态: {status}")
        self.lbl_meta.setText(info)

    def set_snapshot(self, snapshot_path: Optional[str]):
        if not snapshot_path:
            return
        p = Path(snapshot_path)
        if not p.exists():
            return
        pix = QPixmap(str(p))
        if pix.isNull():
            return
        scaled = pix.scaled(self.lbl_image.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.lbl_image.setPixmap(scaled)
        self.lbl_image.setText("")
