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
