# AI-SOP 重构：只保留 v2、模块化拆分 设计文档

- 日期：2026-08-02
- 状态：已获用户认可（2026-08-02）
- 范围：代码布局重构 + v1 删除 + 单元测试补充。**不改变任何训练/推理行为与默认超参。**

## 1. 背景与目标

当前项目通过复制文件演化出 v1/v2 两代，且训练脚本与 GUI 各持一份相同代码：

- `build_feature_row` 4 份拷贝（v1/v2 × 训练/GUI）
- `ActionLSTM` 4 份拷贝
- 标签映射 2 种独立实现（`step_id_to_fine_label` vs `fine_label_from_row`）
- 路径/阈值常量散落 4 个文件
- v2 训练脚本单文件约 46KB，GUI 单文件约 44KB

**目标**：只保留 v2 版本；将 LSTM、YOLO 的训练与测试拆分为独立模块；提升模块化与可读性。**行为零变化**是硬约束。

## 2. 用户已确认的决策

1. 采用 `src/` 包结构（`common/`、`lstm/`、`yolo/`、`gui/`），根目录保留薄入口脚本。
2. GUI 也拆成多文件（app / worker / components / draw）。
3. 删除 v1 脚本（`ai_sop_gui.py`、`train_lstm_action.py`）与 v1 权重（旧 `lstm_runs_fine/`）；v1 运行输出 `runs_gui/` 保留不动。
4. 为拆出的核心模块补充单元测试。
5. 入口脚本与输出目录**全部去掉 v2 后缀**，现有权重与运行记录随之迁移。

## 3. 目标目录结构

```
E:/Git/action_sop/
├─ src/
│  ├─ __init__.py
│  ├─ common/
│  │  ├─ __init__.py
│  │  ├─ paths.py                # 集中路径常量（唯一出现 E:/Git/action_sop 绝对路径的文件）
│  │  ├─ pytorch_env.py          # sanitize_path_for_torch()（由根目录 _pytorch_env.py 迁入）
│  │  └─ features.py             # build_feature_row() —— 唯一一份 146-D 特征构建
│  ├─ lstm/
│  │  ├─ __init__.py
│  │  ├─ config.py               # Config 类 + 类别常量 + 标签映射 + config.json 读写
│  │  ├─ model.py                # ActionLSTM —— 唯一一份（含 _init_weights）
│  │  ├─ loss.py                 # FocalLoss
│  │  ├─ dataset.py              # ActionDataset、FeatureAugmentation、48 帧重采样
│  │  ├─ extract.py              # extract_features_from_video（训练期特征提取）
│  │  ├─ predict.py              # load_model_from_config、单窗口推理（GUI 复用）
│  │  └─ train.py                # 训练循环 + train_lstm() 主流程
│  ├─ yolo/
│  │  ├─ __init__.py
│  │  └─ train.py                # train_yolo()（由 train_yolo_mirror.py 迁入）
│  └─ gui/
│     ├─ __init__.py
│     ├─ draw.py                 # bgr_to_qimage、_load_font、draw_yolo_boxes_cn、action_to_cn、to_beijing_time_str
│     ├─ components.py           # ActionCard、AspectRatioLabel
│     ├─ worker.py               # RuntimeParams、ActionRuntime、InferenceWorker
│     └─ app.py                  # MainWindow + main()
├─ train_lstm.py                 # 薄入口
├─ train_yolo.py                 # 薄入口（由 train_yolo_mirror.py 更名）
├─ ai_sop_gui.py                 # 薄入口
├─ check_cudnn.py                # 保留（环境诊断）
├─ tests/
│  ├─ test_cudnn.py              # 保留
│  ├─ test_features.py           # 新增
│  ├─ test_model.py              # 新增
│  ├─ test_dataset.py            # 新增
│  └─ test_predict.py            # 新增
├─ lstm_runs_fine/               # v2 权重由 lstm_runs_fine_v2/ 迁入（git mv）
│  ├─ best_lstm_fine.pt          # 由 best_lstm_fine_v2.pt 改名
│  ├─ best_lstm_fine_acc.pt      # 由 best_lstm_fine_v2_acc.pt 改名
│  ├─ best_lstm_fine_loss.pt     # 由 best_lstm_fine_v2_loss.pt 改名
│  └─ config.json                # 内容不变
└─ runs_gui/                     # v2 输出由 runs_gui_v2/ 迁入（git mv）
```

### 关键拆分决策

| 关注点 | 决策 |
|---|---|
| `ActionLSTM` | 唯一一份在 `src/lstm/model.py`；训练侧 `_init_weights` 合并进类内（训练与推理行为一致） |
| `build_feature_row` | 唯一一份在 `src/common/features.py`；训练、GUI 均导入 |
| 标签映射 | 统一在 `src/lstm/config.py`：`step_id_to_fine_label`、`LABEL_MAP`、config.json 读写共用同一套函数 |
| 路径常量 | `src/common/paths.py` 集中管理；`E:/Git/action_sop` 绝对路径只出现在这一个文件 |
| 输出目录 | `lstm_runs_fine_v2/` → `lstm_runs_fine/`，`runs_gui_v2/` → `runs_gui/`。两个目录均被 `.gitignore` 忽略、未被 git 追踪，迁移为**文件系统移动**（`git mv` 不适用） |
| v1 删除 | `ai_sop_gui.py`、`train_lstm_action.py`、旧 `lstm_runs_fine/`（v1 权重）用 `git rm` 删除 |

## 4. 数据流（重构后不变）

```
训练: 视频 → extract.py(YOLO 20-D + MediaPipe 126-D → 146-D/帧)
      → dataset.py(视频级 train/val 划分, 多尺度窗口, 增强)
      → model.py ActionLSTM → loss.py FocalLoss
      → train.py 输出 best_lstm_fine.pt + config.json

推理: 帧 → YOLO + MediaPipe → common/features.build_feature_row → deque
      → 三尺度窗口重采样(48帧) → ActionLSTM(从 config.json 读结构)
      → 多尺度投票 + 5帧历史 → 顺序门控(阈值 + CONFIRM_FRAMES_FIXED=8 + STEP_MIN_STAGE_SEC=0.8)
      → 信号/截图/日志(runs_gui/)
```

## 5. 行为保持红线（逐项保留）

| 类别 | 保留项 |
|---|---|
| LSTM 超参 | `NUM_EPOCHS=500`、`PATIENCE`、`HIDDEN_SIZE=128`、`NUM_LAYERS=2`、`DROPOUT=0.3`、`BIDIRECTIONAL`、`USE_DELTA`、`USE_LAYER_NORM`、`USE_FOCAL_LOSS`、`FOCAL_GAMMA=2.0`、`USE_AMP`、`AUG_NOISE_STD`、`AUG_TIME_MASK_RATIO`、`AUG_FEAT_MASK_RATIO`、`AUG_PROB`、`VAL_VIDEO_RATIO`、`RANDOM_SEED`、`STRIDE=8`、`SOURCE_WINDOWS=[48,72,96]`、`TARGET_FRAMES=48`、`RAW_INPUT_SIZE=146` |
| GUI 行为 | `CONFIRM_FRAMES_FIXED=8`、`STEP_MIN_STAGE_SEC=0.8`、YOLO/LSTM 阈值默认值、`DEFAULT_ACTION_DEFS`、`ACTION_CN_MAP`、`YOLO_CN_MAP`、事件/截图/result.json 输出结构、MediaPipe 初始化参数（`static_image_mode=False, max_num_hands=2, model_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5`）、模型加载失败弹窗、timeline 缺失回退 `DEFAULT_ACTION_DEFS` |
| 权重文件 | 迁移后改名为 `best_lstm_fine.pt` / `best_lstm_fine_acc.pt` / `best_lstm_fine_loss.pt`，`config.json` 内容不变 |
| 环境约定 | `sanitize_path_for_torch()` 在 `import torch` 之前调用；MediaPipe 以 `mediapipe.python.solutions.hands` / `.drawing_utils` 导入；注释/UI 字符串中文、标识符英文 |

## 6. 测试与验证

新增 pytest 单测（均为纯逻辑，不依赖 GPU）：

| 文件 | 覆盖 |
|---|---|
| `tests/test_features.py` | `build_feature_row` 输出 146 维；空检测/无手部默认值；4 类检测填充 |
| `tests/test_model.py` | ActionLSTM 前向输出 shape（6 类）；bidirectional+delta+layernorm 组合 forward；config save/load 往返 |
| `tests/test_dataset.py` | 48 帧重采样插值（长度/边界）；`step_id_to_fine_label` 与 label_map 往返；FeatureAugmentation 保持 shape |
| `tests/test_predict.py` | `load_model_from_config` 从样例 config 恢复超参 |

保留 `tests/test_cudnn.py`。

验证命令：
- `uv run pytest`（全绿）
- 全模块导入检查（`python -c "import src.gui.app"` 等）

**不实际跑完整训练**（GPU/时长限制）。冒烟手段：`train_lstm.py` 新增可选 `--epochs` 参数（默认行为完全不变），用于极小规模验证。

## 7. 迁移步骤（实现顺序）

1. 建 `src/` 包骨架，迁入 `common/`（pytorch_env、paths、features）
2. 迁入 `lstm/`（config、model、loss、dataset、extract、predict、train）
3. 迁入 `yolo/train.py`
4. 拆分 `gui/`（draw、components、worker、app）
5. 生成薄入口 `train_lstm.py` / `train_yolo.py` / `ai_sop_gui.py`；`git rm` v1 脚本与根目录 `_pytorch_env.py`
6. 目录迁移：先删 v1 旧 `lstm_runs_fine/`，再移动 `lstm_runs_fine_v2/ → lstm_runs_fine/`、`runs_gui_v2/ → runs_gui/`（文件系统移动，目录未被 git 追踪）；权重文件去 v2 后缀改名
7. 新增 tests；更新 `AGENT.md`、`README.md`
8. 全量验证：pytest + 导入检查

## 8. 后续步骤

- 用户审阅本设计文档
- 调用 writing-plans 技能编写实现计划
- 按计划实施重构
