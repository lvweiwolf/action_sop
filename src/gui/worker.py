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
from PyQt5.QtGui import QImage
from ultralytics import YOLO

from src.common.features import (
    build_feature_row,
    create_hands_model,
    landmarks_to_list,
)
from src.common.paths import (
    LSTM_CONFIG_PATH,
    LSTM_MODEL_PATH,
    RUNS_GUI_DIR,
    TIMELINE_CSV,
    YOLO_MODEL_PATH,
)
from src.gui.draw import (
    ACTION_CN_MAP,
    HAND_CONNECTION_THICKNESS,
    HAND_LANDMARK_THICKNESS,
    HAND_CIRCLE_RADIUS,
    action_to_cn,
    bgr_to_qimage,
    draw_yolo_boxes_cn,
    to_beijing_time_str,
)
from src.lstm.config import SOURCE_WINDOWS, TARGET_FRAMES, step_id_to_fine_label
from src.lstm.dataset import resample_to_frames
from src.lstm.predict import load_model_from_config

try:
    from mediapipe.python.solutions import hands as mp_hands
    from mediapipe.python.solutions import drawing_utils as mp_draw
except Exception as e:
    raise ImportError("请先安装 mediapipe，例如: pip install mediapipe==0.10.14") from e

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


@dataclass
class RuntimeParams:
    yolo_conf: float
    lstm_conf: float
    confirm_frames: int
    show_boxes: bool
    show_keypoints: bool
    save_snapshots: bool
    save_log: bool


@dataclass
class ActionRuntime:
    index: int
    show: str
    fine_label: str
    done: bool = False
    hit_count: int = 0
    expected_conf: float = 0.0
    done_time_sec: Optional[float] = None
    snapshot_path: Optional[str] = None


class InferenceWorker(QThread):
    sig_frame = pyqtSignal(QImage)
    sig_status = pyqtSignal(dict)
    sig_action = pyqtSignal(dict)
    sig_finished = pyqtSignal(dict)
    sig_error = pyqtSignal(str)

    def __init__(self, video_path: str, params: RuntimeParams, parent=None):
        super().__init__(parent)
        self.video_path = Path(video_path)
        self.params = params
        self._stop = False
        self._pause = False

        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.id2label: Dict[int, str] = {}
        self.label2id: Dict[str, int] = {}

        self.lstm = None
        self.yolo = None
        self.hands = None

        self.actions: List[ActionRuntime] = []
        self.expected_idx = 0
        self.current_hit = 0
        self.expected_stage_start_sec = 0.0
        self.last_expected_idx = -1

        self.run_dir: Optional[Path] = None
        self.events: List[dict] = []

    def stop(self):
        self._stop = True

    def toggle_pause(self):
        self._pause = not self._pause

    def _load_models(self):
        self.lstm, config = load_model_from_config(LSTM_CONFIG_PATH, LSTM_MODEL_PATH, self.device)
        self.id2label = {int(x["id"]): x["label"] for x in config["label_map"]}
        self.label2id = {v: k for k, v in self.id2label.items()}

        self.yolo = YOLO(str(YOLO_MODEL_PATH))
        self.hands = create_hands_model()

    def _build_actions(self):
        self.actions = []

        if TIMELINE_CSV.exists():
            try:
                df = pd.read_csv(TIMELINE_CSV)
                video_name = self.video_path.name
                sdf = df.loc[df["video_name"] == video_name].copy().sort_values(["start_sec", "end_sec"])
                if not sdf.empty:
                    for i, r in sdf.reset_index(drop=True).iterrows():
                        fine = step_id_to_fine_label(r["step_id"])
                        show_cn = ACTION_CN_MAP.get(fine, fine)
                        show = f"第{hash(i) + 1}步：{show_cn}"

                        self.actions.append(
                            ActionRuntime(
                                index=hash(i),
                                show=show,
                                fine_label=fine,
                            )
                        )
            except Exception:
                self.actions = []

        if not self.actions:
            for i, (show, fine) in enumerate(DEFAULT_ACTION_DEFS):
                self.actions.append(ActionRuntime(index=i, show=show, fine_label=fine))

    def _init_run_dir(self):
        RUNS_GUI_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_dir = RUNS_GUI_DIR / f"{self.video_path.stem}_{stamp}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "snapshots").mkdir(exist_ok=True)

    def _save_snapshot(self, frame_bgr: np.ndarray, action: ActionRuntime, t_sec: float) -> str:
        assert self.run_dir is not None
        fname = f"{action.index + 1:02d}_{action.fine_label}_{t_sec:.2f}.jpg".replace("/", "_")
        out = self.run_dir / "snapshots" / fname
        cv2.imwrite(str(out), frame_bgr)
        return str(out)

    def _calc_expected_conf(self, probs: torch.Tensor, expected_label: str) -> float:
        idx = self.label2id.get(expected_label)
        if idx is None:
            return 0.0
        return float(probs[0, idx].item())

    def _calc_s1_sibling_conf(self, _probs: torch.Tensor, _expected_label: str) -> float:
        return 0.0

    def _apply_expected_rules(self, _expected_action: ActionRuntime, expected_conf: float, _sibling_conf: float, t_sec: float) -> float:
        stage_elapsed = t_sec - self.expected_stage_start_sec
        if stage_elapsed < STEP_MIN_STAGE_SEC:
            return 0.0
        return expected_conf

    def run(self):
        try:
            self._load_models()
            self._build_actions()
            self._init_run_dir()

            self.sig_status.emit({"action_defs": [a.show for a in self.actions], "total": len(self.actions)})

            cap = cv2.VideoCapture(str(self.video_path))
            if not cap.isOpened():
                raise RuntimeError(f"无法打开视频: {self.video_path}")

            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_id = 0
            feat_queue = deque(maxlen=max(SOURCE_WINDOWS))
            pred_history = deque(maxlen=5)

            current_pred = "background"

            while not self._stop:
                if self._pause:
                    self.msleep(30)
                    continue

                if not self.yolo or not self.lstm:
                    continue

                ok, frame = cap.read()
                if not ok:
                    break

                t_sec = frame_id / fps
                frame_h, frame_w = frame.shape[:2]

                res = self.yolo.predict(frame, verbose=False, conf=self.params.yolo_conf, device=self.device)[0]
                if self.params.show_boxes:
                    vis = draw_yolo_boxes_cn(frame, res.boxes, self.yolo.names)
                else:
                    vis = frame.copy()

                detections = []
                if res.boxes is not None:
                    for box in res.boxes:
                        cls_id = int(box.cls[0])
                        x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                        detections.append(
                            {
                                "cls_name": self.yolo.names.get(cls_id, str(cls_id)),
                                "conf": float(box.conf[0]),
                                "xyxy": [x1, y1, x2, y2],
                            }
                        )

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

                feat_queue.append(build_feature_row(detections, hands_out, frame_w, frame_h))

                expected_show = "DONE"
                expected_conf = 0.0
                top3_text = "-"

                if self.expected_idx < len(self.actions):
                    expected_action = self.actions[self.expected_idx]
                    expected_show = expected_action.show
                else:
                    expected_action = None

                if expected_action is not None and self.expected_idx != self.last_expected_idx:
                    self.expected_stage_start_sec = t_sec
                    self.last_expected_idx = self.expected_idx

                if len(feat_queue) >= min(SOURCE_WINDOWS):
                    feat_arr = np.stack(feat_queue, axis=0)
                    scale_preds = []
                    expected_confs = []
                    sibling_confs = []
                    top3_candidates = []

                    for src_len in SOURCE_WINDOWS:
                        if len(feat_arr) < src_len:
                            continue

                        seq = resample_to_frames(feat_arr[-src_len:], TARGET_FRAMES)

                        xb = torch.from_numpy(seq[None, ...]).float().to(self.device)
                        with torch.no_grad():
                            logits = self.lstm(xb)
                            probs = torch.softmax(logits, dim=1)

                        probs_np = probs[0].detach().cpu().numpy()
                        for i_cls, p_cls in enumerate(probs_np):
                            lb = self.id2label.get(i_cls, "")
                            if lb and lb != "background":
                                top3_candidates.append((lb, float(p_cls)))

                        pid = int(torch.argmax(probs, dim=1).item())
                        scale_preds.append(self.id2label.get(pid, "background"))

                        if expected_action is not None:
                            expected_confs.append(self._calc_expected_conf(probs, expected_action.fine_label))
                            sibling_confs.append(self._calc_s1_sibling_conf(probs, expected_action.fine_label))

                    if scale_preds:
                        if top3_candidates:
                            agg = {}
                            for lb, p in top3_candidates:
                                agg[lb] = max(agg.get(lb, 0.0), p)
                            top3_sorted = sorted(agg.items(), key=lambda x: x[1], reverse=True)[:3]
                            top3_text = " | ".join([f"{action_to_cn(lb)}:{p:.2f}" for lb, p in top3_sorted])

                        votes = {}
                        for p in scale_preds:
                            votes[p] = votes.get(p, 0) + 1
                        current_pred = max(votes, key=lambda x: votes[x])
                        pred_history.append(current_pred)
                        smooth_votes = {}
                        for p in pred_history:
                            smooth_votes[p] = smooth_votes.get(p, 0) + 1
                        current_pred = max(smooth_votes, key=lambda x: smooth_votes[x])

                        if expected_action is not None:
                            expected_conf = float(np.mean(expected_confs)) if expected_confs else 0.0
                            sibling_conf = float(np.mean(sibling_confs)) if sibling_confs else 0.0
                            expected_conf = self._apply_expected_rules(expected_action, expected_conf, sibling_conf, t_sec)

                            if expected_conf >= self.params.lstm_conf:
                                self.current_hit += 1
                            else:
                                self.current_hit = 0

                            expected_action.expected_conf = expected_conf
                            expected_action.hit_count = self.current_hit

                            if self.current_hit >= self.params.confirm_frames:
                                expected_action.done = True
                                expected_action.done_time_sec = t_sec

                                if self.params.save_snapshots:
                                    expected_action.snapshot_path = self._save_snapshot(vis, expected_action, t_sec)

                                done_time_beijing = to_beijing_time_str()
                                self.events.append(
                                    {
                                        "index": expected_action.index + 1,
                                        "action": expected_action.show,
                                        "fine_label": expected_action.fine_label,
                                        "done_time_sec": round(t_sec, 3),
                                        "done_time_beijing": done_time_beijing,
                                        "snapshot_path": expected_action.snapshot_path or "",
                                    }
                                )

                                self.sig_action.emit(
                                    {
                                        "index": expected_action.index,
                                        "status": "完成",
                                        "info": f"完成时间（北京时间）: {done_time_beijing}",
                                        "snapshot": expected_action.snapshot_path,
                                    }
                                )

                                self.expected_idx += 1
                                self.current_hit = 0

                status = {
                    "frame_id": frame_id,
                    "time_sec": t_sec,
                    "current_pred": action_to_cn(current_pred),
                    "expected_show": expected_show,
                    "expected_conf": expected_conf,
                    "lstm_conf": self.params.lstm_conf,
                    "hit": self.current_hit,
                    "confirm_frames": self.params.confirm_frames,
                    "top3": top3_text,
                    "progress": self.expected_idx,
                    "total": len(self.actions),
                }
                self.sig_status.emit(status)
                self.sig_frame.emit(bgr_to_qimage(vis))

                frame_id += 1

            cap.release()
            if self.hands is not None:
                self.hands.close()

            result = {"run_dir": str(self.run_dir) if self.run_dir else "", "events": self.events}
            if self.params.save_log and self.run_dir:
                self._save_logs()

            self.sig_finished.emit(result)

        except Exception as e:
            self.sig_error.emit(str(e))

    def _save_logs(self):
        assert self.run_dir is not None
        json_path = self.run_dir / "result.json"
        csv_path = self.run_dir / "events.csv"

        result_obj = {
            "video": self.video_path.name,
            "completed": sum(1 for a in self.actions if a.done),
            "total": len(self.actions),
            "actions": [
                {
                    "index": a.index + 1,
                    "show": a.show,
                    "fine_label": a.fine_label,
                    "done": a.done,
                    "done_time_sec": a.done_time_sec,
                    "done_time_beijing": None,
                    "snapshot_path": a.snapshot_path,
                }
                for a in self.actions
            ],
        }
        json_path.write_text(json.dumps(result_obj, ensure_ascii=False, indent=2), encoding="utf-8")

        with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=["index", "action", "fine_label", "done_time_sec", "done_time_beijing", "snapshot_path"],
            )
            writer.writeheader()
            for row in self.events:
                writer.writerow(row)
