"""GUI 主窗口（MainWindow）与应用入口。"""
import shutil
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

from src.common.paths import BASE_DIR, DATA_VIDEO_DIR, UI_BG_PATH
from src.gui.components import ActionCard
from src.gui.draw import ACTION_CN_MAP, bgr_to_qimage
from src.gui.worker import CONFIRM_FRAMES_FIXED, InferenceWorker, RuntimeParams


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("AI-SOP 动作识别系统")
        self.resize(1520, 920)
        self.video_path: Optional[Path] = None
        self.worker: Optional[InferenceWorker] = None
        self.last_run_dir: Optional[Path] = None
        self.panel_alpha = 72

        self.cards: List[ActionCard] = []
        self._apply_theme()
        self._build_ui()

    def _apply_theme(self):
        bg_path = UI_BG_PATH.as_posix() if UI_BG_PATH.exists() else ""
        a = max(0, min(100, int(self.panel_alpha)))
        self.setStyleSheet(
            f"""
            QMainWindow {{
                background: #020812;
            }}
            QWidget {{ background: transparent; color: #dff5ff; font-family: 'Microsoft YaHei'; font-size: 13px; }}
            # QWidget#root_bg {{
            #     border-image: url('{bg_path}') 0 0 0 0 stretch stretch;
            # }}
            QGroupBox {{ border: 1px solid rgba(60,160,240,0.78); border-radius: 12px; margin-top: 12px; padding-top: 12px; background-color: rgba(4,16,32,{a}); }}
            QGroupBox::title {{ subcontrol-origin: margin; left: 12px; padding: 0 8px; color: #9fe6ff; font-weight: 700; }}
            QLabel {{ color: #dff5ff; background: transparent; }}
            QLineEdit, QSpinBox {{ background-color: rgba(7,23,45,{max(20, a)}); border: 1px solid rgba(90,190,255,0.85); border-radius: 8px; padding: 6px; color: #eaf9ff; }}
            QProgressBar {{ border: 1px solid rgba(90,190,255,0.85); border-radius: 8px; text-align: center; background: rgba(7,23,45,{max(18, a-10)}); color: #e6f8ff; min-height: 18px; }}
            QProgressBar::chunk {{ background-color: rgba(0,224,255,0.95); border-radius: 8px; }}
            QPushButton {{ background-color: rgba(8,26,52,{max(24, a+4)}); border: 1px solid rgba(90,190,255,0.95); border-radius: 10px; padding: 7px 12px; color: #e8fbff; font-weight: 700; }}
            QPushButton:hover {{ background-color: rgba(12,40,80,{max(30, a+10)}); }}
            QPushButton:pressed {{ background-color: rgba(6,18,38,{max(20, a-8)}); }}
            QScrollArea {{ border: 1px solid rgba(60,160,240,0.72); border-radius: 10px; background: rgba(4,16,32,{max(16, a-16)}); }}
            QSlider::groove:horizontal {{ height: 6px; background: rgba(145,222,255,0.28); border-radius: 3px; }}
            QSlider::handle:horizontal {{ width: 14px; margin: -4px 0; border-radius: 7px; background: #00e6ff; border: 1px solid #9defff; }}
            """
        )

    def _build_ui(self):
        root = QWidget()
        root.setObjectName("root_bg")
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)
        main_layout.setContentsMargins(12, 12, 12, 12)
        main_layout.setSpacing(10)

        top_bar = QFrame()
        top_bar.setStyleSheet("QFrame{background:rgba(4,16,32,0.95);border:2px solid rgba(80,180,255,0.98);border-radius:18px;}")
        top_layout = QHBoxLayout(top_bar)
        top_layout.setContentsMargins(18, 14, 18, 14)
        top_layout.setSpacing(14)

        lbl_title = QLabel("AI-SOP 动作识别系统")
        lbl_title.setFont(QFont("Microsoft YaHei", 28, QFont.Bold))
        lbl_title.setStyleSheet("color:#baf2ff; padding: 10px 16px; border:1px solid rgba(80,180,255,0.98); border-radius:14px; background:rgba(8,30,56,0.82);")

        self.lbl_video = QLabel("视频: 未加载")
        self.lbl_video.setFont(QFont("Microsoft YaHei", 17, QFont.Bold))
        self.lbl_step = QLabel("当前步骤: 00/05")
        self.lbl_step.setFont(QFont("Microsoft YaHei", 17, QFont.Bold))
        self.progress = QProgressBar()
        self.progress.setMaximum(5)
        self.progress.setValue(0)
        self.progress.setFixedWidth(290)
        self.progress.setMinimumHeight(40)

        top_layout.addWidget(lbl_title)
        top_layout.addStretch(1)
        self.lbl_video.setStyleSheet("padding: 8px 14px; border:1px solid rgba(80,180,255,0.95); border-radius:12px; background:rgba(8,30,56,0.72);")
        self.lbl_step.setStyleSheet("padding: 8px 14px; border:1px solid rgba(80,180,255,0.95); border-radius:12px; background:rgba(8,30,56,0.72);")

        top_layout.addWidget(self.lbl_video)
        top_layout.addWidget(self.lbl_step)
        top_layout.addWidget(self.progress)

        mid_split = QSplitter(Qt.Orientation.Horizontal)
        mid_split.setChildrenCollapsible(False)

        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        self.video_label = QLabel("视频显示区")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setStyleSheet("background: rgba(2,10,24,0.72); color: #8fdfff; border: 1px solid rgba(80,180,255,0.72); border-radius: 12px;")
        self.video_label.setMinimumHeight(420)
        self.video_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        frame_info = QGroupBox("")
        frame_info.setStyleSheet("QGroupBox{background: rgba(4,16,32,0.94); border:2px solid rgba(80,180,255,0.95); border-radius:14px; margin-top:8px; padding-top:8px;}")
        fi = QGridLayout(frame_info)
        fi.setContentsMargins(16, 12, 16, 14)
        fi.setHorizontalSpacing(20)
        fi.setVerticalSpacing(12)

        self.lbl_frameinfo_title = QLabel("当前帧信息")
        self.lbl_frameinfo_title.setFont(QFont("Microsoft YaHei", 20, QFont.Bold))
        self.lbl_frameinfo_title.setStyleSheet("color:#bdf0ff; padding-bottom: 4px;")

        self.lbl_frame_val = QLabel("0")
        self.lbl_time_val = QLabel("0.00s")
        self.lbl_current_val = QLabel("-")
        self.lbl_expected_val = QLabel("-")
        self.lbl_conf_val = QLabel("0.000")
        self.lbl_hit_val = QLabel("0/5")
        self.lbl_top3_val = QLabel("-")
        self.lbl_top3_val.setWordWrap(True)

        info_font = QFont("Microsoft YaHei", 17)
        for w in [self.lbl_frame_val, self.lbl_time_val, self.lbl_current_val, self.lbl_expected_val, self.lbl_conf_val, self.lbl_hit_val, self.lbl_top3_val]:
            w.setFont(info_font)

        self.lbl_k_frame = QLabel("帧号:")
        self.lbl_k_time = QLabel("时间:")
        self.lbl_k_current = QLabel("当前动作:")
        self.lbl_k_expected = QLabel("预期动作:")
        self.lbl_k_conf = QLabel("预期置信度:")
        self.lbl_k_hit = QLabel("命中帧:")
        self.lbl_k_top3 = QLabel("Top3:")

        key_font = QFont("Microsoft YaHei", 16, QFont.Bold)
        for k in [self.lbl_k_frame, self.lbl_k_time, self.lbl_k_current, self.lbl_k_expected, self.lbl_k_conf, self.lbl_k_hit, self.lbl_k_top3]:
            k.setFont(key_font)
            k.setStyleSheet("color:#c7efff;")

        fi.addWidget(self.lbl_frameinfo_title, 0, 0, 1, 4)

        fi.addWidget(self.lbl_k_frame, 1, 0)
        fi.addWidget(self.lbl_frame_val, 1, 1)
        fi.addWidget(self.lbl_k_time, 1, 2)
        fi.addWidget(self.lbl_time_val, 1, 3)
        fi.addWidget(self.lbl_k_current, 2, 0)
        fi.addWidget(self.lbl_current_val, 2, 1, 1, 3)
        fi.addWidget(self.lbl_k_expected, 3, 0)
        fi.addWidget(self.lbl_expected_val, 3, 1, 1, 3)
        fi.addWidget(self.lbl_k_conf, 4, 0)
        fi.addWidget(self.lbl_conf_val, 4, 1)
        fi.addWidget(self.lbl_k_hit, 4, 2)
        fi.addWidget(self.lbl_hit_val, 4, 3)
        fi.addWidget(self.lbl_k_top3, 5, 0)
        fi.addWidget(self.lbl_top3_val, 5, 1, 1, 3)

        left_layout.addWidget(self.video_label, 3)
        left_layout.addWidget(frame_info, 2)

        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        params = QGroupBox("参数设置")
        p = QGridLayout(params)
        self.edit_yolo = QLineEdit("0.30")
        self.edit_lstm = QLineEdit("0.50")
        self.edit_windows = QLineEdit("48,72,96")
        self.edit_timeout = QLineEdit("10.0")

        rows = [
            ("YOLO阈值", self.edit_yolo),
            ("LSTM阈值", self.edit_lstm),
            ("多尺度窗口", self.edit_windows),
            ("超时阈值(秒)", self.edit_timeout),
        ]
        for r, (name, w) in enumerate(rows):
            p.addWidget(QLabel(name), r, 0)
            p.addWidget(w, r, 1)

        self.alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self.alpha_slider.setMinimum(0)
        self.alpha_slider.setMaximum(100)
        self.alpha_slider.setValue(self.panel_alpha)
        self.alpha_slider.valueChanged.connect(self.on_alpha_changed)
        self.lbl_alpha = QLabel(f"透明度: {self.panel_alpha}")
        p.addWidget(self.lbl_alpha, len(rows), 0)
        p.addWidget(self.alpha_slider, len(rows), 1)

        options = QGroupBox("显示选项")
        o = QVBoxLayout(options)
        self.chk_boxes = QCheckBox("显示检测框")
        self.chk_keypoints = QCheckBox("显示关键点")
        self.chk_snapshots = QCheckBox("保存截图")
        self.chk_log = QCheckBox("保存日志")
        for cb in [self.chk_boxes, self.chk_keypoints, self.chk_snapshots, self.chk_log]:
            cb.setChecked(True)
            o.addWidget(cb)

        controls = QGroupBox("操作控制")
        c = QVBoxLayout(controls)
        self.btn_import = QPushButton("导入视频")
        self.btn_start = QPushButton("开始分析")
        self.btn_pause = QPushButton("暂停/继续")
        self.btn_stop = QPushButton("停止")
        self.btn_export = QPushButton("导出结果")

        row1 = QHBoxLayout(); row1.addWidget(self.btn_import); row1.addWidget(self.btn_start)
        row2 = QHBoxLayout(); row2.addWidget(self.btn_pause); row2.addWidget(self.btn_stop)
        row3 = QHBoxLayout(); row3.addWidget(self.btn_export)
        c.addLayout(row1); c.addLayout(row2); c.addLayout(row3)

        right_layout.addWidget(params)
        right_layout.addWidget(options)
        right_layout.addWidget(controls)
        right_layout.addStretch(1)

        mid_split.addWidget(left_panel)
        mid_split.addWidget(right_panel)
        mid_split.setStretchFactor(0, 3)
        mid_split.setStretchFactor(1, 1)

        cards_container = QWidget()
        self.cards_layout = QGridLayout(cards_container)
        self.cards_layout.setSpacing(12)
        self.cards_layout.setContentsMargins(4, 4, 4, 4)

        for i in range(5):
            card = ActionCard(i, f"{i + 1:02d}. 动作")
            card.apply_style(self.panel_alpha)
            self.cards.append(card)
            self.cards_layout.addWidget(card, 0, i)

        cards_scroll = QScrollArea()
        cards_scroll.setWidgetResizable(True)
        cards_scroll.setWidget(cards_container)
        cards_scroll.setMinimumHeight(460)

        main_layout.addWidget(top_bar)
        main_layout.addWidget(mid_split, 3)
        main_layout.addWidget(cards_scroll, 3)

        self.btn_import.clicked.connect(self.on_import_video)
        self.btn_start.clicked.connect(self.on_start)
        self.btn_pause.clicked.connect(self.on_pause)
        self.btn_stop.clicked.connect(self.on_stop)
        self.btn_export.clicked.connect(self.on_export)

    def on_alpha_changed(self, v: int):
        self.panel_alpha = int(v)
        if hasattr(self, "lbl_alpha"):
            self.lbl_alpha.setText(f"透明度: {self.panel_alpha}")
        self._apply_theme()
        for c in self.cards:
            c.apply_style(self.panel_alpha)

    def on_import_video(self):
        f, _ = QFileDialog.getOpenFileName(self, "选择视频", str(DATA_VIDEO_DIR), "Video (*.mp4 *.avi *.mov *.mkv *.wmv)")
        if not f:
            return

        path = Path(f)
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            QMessageBox.warning(self, "导入失败", "该视频无法打开，请检查编码格式或路径。")
            return

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            QMessageBox.warning(self, "导入失败", "该视频无法读取帧，请更换视频。")
            return

        h, w = frame.shape[:2]
        cap.release()

        self.video_path = path
        self.lbl_video.setText(f"视频: {self.video_path.name} ({w}x{h})")

        pix = QPixmap.fromImage(bgr_to_qimage(frame))
        self._set_video_preview_pixmap(pix)

    def _reset_cards(self, names: List[str]):
        for i, card in enumerate(self.cards):
            if i < len(names):
                card.lbl_title.setText(names[i])
                card.set_status("未开始", "--")
                card.lbl_image.setPixmap(QPixmap())
                card.lbl_image.setText("截图")
            else:
                card.lbl_title.setText(f"{i + 1:02d}. -")
                card.set_status("-", "--")

    def _params(self) -> RuntimeParams:
        return RuntimeParams(
            yolo_conf=float(self.edit_yolo.text().strip()),
            lstm_conf=float(self.edit_lstm.text().strip()),
            confirm_frames=CONFIRM_FRAMES_FIXED,
            show_boxes=self.chk_boxes.isChecked(),
            show_keypoints=self.chk_keypoints.isChecked(),
            save_snapshots=self.chk_snapshots.isChecked(),
            save_log=self.chk_log.isChecked(),
        )

    def on_start(self):
        if self.worker and self.worker.isRunning():
            QMessageBox.information(self, "提示", "正在分析中")
            return
        if not self.video_path:
            QMessageBox.warning(self, "提示", "请先导入视频")
            return

        try:
            params = self._params()
        except Exception:
            QMessageBox.warning(self, "参数错误", "请检查阈值参数格式")
            return

        self.progress.setValue(0)
        self.lbl_step.setText("当前步骤: 00/05")
        self.worker = InferenceWorker(str(self.video_path), params)
        self.worker.sig_frame.connect(self.on_frame)
        self.worker.sig_status.connect(self.on_status)
        self.worker.sig_action.connect(self.on_action)
        self.worker.sig_finished.connect(self.on_finished)
        self.worker.sig_error.connect(self.on_error)
        self.worker.start()

    def on_pause(self):
        if self.worker and self.worker.isRunning():
            self.worker.toggle_pause()

    def on_stop(self):
        if self.worker and self.worker.isRunning():
            self.worker.stop()
            self.worker.wait(1500)

    def on_export(self):
        if not self.last_run_dir or not self.last_run_dir.exists():
            QMessageBox.information(self, "提示", "暂无可导出结果")
            return
        dst = QFileDialog.getExistingDirectory(self, "选择导出目录", str(BASE_DIR))
        if not dst:
            return
        out = Path(dst) / self.last_run_dir.name
        if out.exists():
            shutil.rmtree(out)
        shutil.copytree(self.last_run_dir, out)
        QMessageBox.information(self, "导出完成", f"已导出到: {out}")

    def _set_video_preview_pixmap(self, pix: QPixmap):
        if pix.isNull():
            return
        scaled = pix.scaled(self.video_label.size(), Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
        self.video_label.setPixmap(scaled)
        self.video_label.setText("")

    def resizeEvent(self, a0):
        super().resizeEvent(a0)
        pix = self.video_label.pixmap()
        if pix is not None and not pix.isNull():
            self._set_video_preview_pixmap(pix)

    def on_frame(self, qimg: QImage):
        pix = QPixmap.fromImage(qimg)
        self._set_video_preview_pixmap(pix)

    def on_status(self, st: dict):
        if "action_defs" in st:
            self._reset_cards(st["action_defs"])
            self.progress.setMaximum(st.get("total", 5))
            return

        self.lbl_frame_val.setText(str(st.get("frame_id", 0)))
        self.lbl_time_val.setText(f"{st.get('time_sec', 0.0):.2f}s")
        self.lbl_current_val.setText(st.get('current_pred', '-'))
        self.lbl_expected_val.setText(st.get("expected_show", "-"))
        self.lbl_conf_val.setText(f"{st.get('expected_conf', 0.0):.3f}")
        self.lbl_hit_val.setText(f"{st.get('hit', 0)}/{st.get('confirm_frames', 0)}")
        self.lbl_top3_val.setText(st.get('top3', '-'))

        p = st.get("progress", 0)
        total = st.get("total", 5)
        self.progress.setMaximum(total)
        self.progress.setValue(p)
        self.lbl_step.setText(f"当前步骤: {p:02d}/{total:02d}")

        if p < len(self.cards):
            self.cards[int(p)].set_status("进行中", "")

    def on_action(self, ev: dict):
        idx = int(ev.get("index", -1))
        if 0 <= idx < len(self.cards):
            self.cards[idx].set_status(ev.get("status", "完成"), ev.get("info", "--"))
            self.cards[idx].set_snapshot(ev.get("snapshot"))

    def on_finished(self, result: dict):
        run_dir = result.get("run_dir", "")
        self.last_run_dir = Path(run_dir) if run_dir else None
        QMessageBox.information(self, "完成", "视频分析完成")

    def on_error(self, msg: str):
        QMessageBox.critical(self, "错误", msg)


def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
