# v2 · 17 类矿物训练指南

目标：在 v1（10 类）基础上，把数据集里所有可用的**矿物**标签都纳入类别集，尽可能提高矿物覆盖度。

## 0. 类别与样本

| 类别 | 多边形 | 图数 |
|---|---|---|
| quartz 石英 | 1205 | 29 |
| calcite 方解石 | 603 | 19 |
| muscovite 白云母 | 325 | 10 |
| siderite 菱铁矿 | 200 | **2** |
| kaolinite 高岭石 | 180 | 5 |
| glauconite 海绿石（含 Glauconite Matrix） | 140 | 9 |
| plagioclase 斜长石 | 119 | 17 |
| andalusite 红柱石 | 84 | 6 |
| dolomite 白云石 | 78 | 10 |
| cordierite 堇青石 | 68 | 6 |
| olivine 橄榄石 | 61 | 7 |
| hornblende 普通角闪石 | 50 | **3** |
| pyroxene 辉石 | 31 | 4 |
| biotite 黑云母（含 Biotite Matrix） | 28 | 6 |
| microcline 微斜长石 | 16 | 9 |
| orthoclase 正长石 | 14 | 7 |
| anhydrite 硬石膏 | **5** | 5 |

- 共 17 类矿物 + background = **18 类**；有效图 76 张；
- 非矿物标签（Fecal pellet、Pore、Rock debris、Arenite、Argillaceous、Bauxite、Ooid、Fissure 等）统一归入背景；
- 菱铁矿只有 2 张图、角闪石 3 张、硬石膏 5 个多边形，指标大概率很差，但为了覆盖度保留并如实报告；
- 划分 seed 131：train 52 / val 12 / test 12，训练集覆盖全部 17 类；
- 5 折中 fold2 缺堇青石和菱铁矿，折集成补。

## 1. 训练包

`training_bundle_v2_17class.zip`（101.4MB，76 对数据），已包含：
`data/processed_v2/`（masks、manifest、split、kfold）、`models/v2/class_names.json`、更新后的训练代码。

## 2. Kaggle 准备

1. 上传为新的私有 Dataset（本项目用 `mineral-train3-v2`），Add Input；
2. 解压目录结构是 `data / models / training`，复制到 `/kaggle/temp/project`：

```python
!rm -rf /kaggle/temp/project
!mkdir -p /kaggle/temp/project
!cp -r /kaggle/input/datasets/<用户名>/mineral-train3-v2/* /kaggle/temp/project/
%cd /kaggle/temp/project
!ls data/processed_v2/kfold
```

3. 装依赖、确认 GPU：

```python
!pip install -q segmentation-models-pytorch albumentations onnx onnxruntime
import torch
print(torch.cuda.is_available(), torch.cuda.device_count())
```

## 3. 训练 5 折（18 类，约 2.5–4 小时）

```python
import subprocess, sys
PROJECT = "/kaggle/temp/project"
for i in range(5):
    subprocess.run([
        sys.executable, "-m", "training.train_seg",
        "--train-manifest", f"data/processed_v2/kfold/fold{i}_train.csv",
        "--val-manifest", f"data/processed_v2/kfold/fold{i}_val.csv",
        "--num-classes", "18",
        "--epochs", "80", "--batch-size", "8", "--size", "512", "--num-workers", "2",
        "--out", f"/kaggle/working/checkpoints_v2/fold{i}.pt",
    ], cwd=PROJECT, check=True)
```

长会话可加断点续跑：若 `logs_v2/fold{i}.log` 与对应 checkpoint 已存在且含 `best_val_mIoU=`，跳过该折。

## 4. 导出、校验、评测

```python
import os, subprocess, sys
os.makedirs("/kaggle/working/models/ensemble_v2", exist_ok=True)
for i in range(5):
    subprocess.run([
        sys.executable, "-m", "training.export_onnx",
        "--checkpoint", f"/kaggle/working/checkpoints_v2/fold{i}.pt",
        "--out", f"/kaggle/working/models/ensemble_v2/fold{i}.onnx",
        "--size", "512",
    ], cwd=PROJECT, check=True)

for i in range(5):
    subprocess.run([
        sys.executable, "-m", "training.check_onnx",
        "--checkpoint", f"/kaggle/working/checkpoints_v2/fold{i}.pt",
        "--onnx", f"/kaggle/working/models/ensemble_v2/fold{i}.onnx",
        "--size", "512", "--runs", "5",
        "--manifest", "data/processed_v2/test.csv",
    ], cwd=PROJECT, check=True)

subprocess.run([
    sys.executable, "-m", "training.evaluate_ensemble",
    "--checkpoints", *[f"/kaggle/working/checkpoints_v2/fold{i}.pt" for i in range(5)],
    "--manifest", "data/processed_v2/test.csv",
    "--class-names", "data/processed_v2/class_names.json",
    "--no-tta",
    "--out", "/kaggle/working/v2_ensemble_metrics.json",
], cwd=PROJECT, check=True)
```

校验口径：随机输入为 [0,1] 均匀噪声（与 `/255` 同值域），随机与真实图都要求 argmax 差异比例 < 1e-4；logits 误差要求相对 < 1e-3 且绝对 < 5e-3。

## 5. 下载与本地部署

```python
!cd /kaggle/working && zip -qr v2_bundle.zip models/ensemble_v2 checkpoints_v2 v2_ensemble_metrics.json logs_v2
```

本地：

1. 备份 v1：`models/class_names.json` → `models/class_names_v1.json`，`models/ensemble/` 的 10 类 ONNX 移到 `models/ensemble_v1/`；
2. 新的 `class_names.json` 换成 v2（18 类），5 个 fold ONNX 放进 `models/ensemble/`；
3. 重启后端，`/health` 应为 `model_loaded:true`。

## 6. 实测结果（2026-12-03）

- 5 折验证集：0.2083 / 0.2467 / 0.1295 / 0.2892 / 0.2046，均值 **0.2157 ± 0.0591**；
- 折集成测试集：mIoU **0.3224**（17 类矿物全计，测试集不存在的 8 类记 0）；
- 测试集实际出现的 9 类矿物：mIoU **0.5995**；含背景 10 类为 0.5481；
- 像素准确率 **0.7958**；
- 强类：quartz 0.894、glauconite 0.762、calcite 0.718、dolomite 0.716、microcline 0.631；
- 弱类：olivine 0.186（大量误判为 anhydrite）、pyroxene 0.435、plagioclase 0.467；
- 5 折 ONNX 一致性全部通过，最差 fold1 相对误差 4.29e-04。

**OOF 内部评估**（64 张非测试图，每张只用没见过它的折）：

```bash
.venv\Scripts\python.exe -m training.oof_evaluate ^
  --checkpoints models/v2_delivery/checkpoints_v2 ^
  --kfold-dir data/processed_v2/kfold ^
  --class-names data/processed_v2/class_names.json ^
  --out models/v2_oof_metrics.json
```

结果：mIoU 0.296、矿物类 0.274、像素准确率 0.682。强类 anhydrite 0.836、quartz 0.717；olivine 0.016，muscovite/cordierite/siderite/orthoclase 为 0。后续调参以 OOF 为准，test 只测一次。

## 6.1 原生分辨率裁剪训练（2026-12-03 起）

原图 2560×1920 压到 512 会丢细脉和小颗粒。裁剪训练分两轮：

**第一轮（已完成）**：`--crop-source` 默认等于 512，模型看原生 512 块。结果：test 原生滑窗 mIoU 0.324、OOF@1536 0.293；但服务端 1024 滑窗每块覆盖 1280 原生像素，只得到 test 0.192，存在 2.5 倍尺度错配。

**第二轮（尺度对齐）**：训练块改为 1280 原生像素再缩到 512，与 1024 滑窗严格一致：

```python
for i in range(5):
    subprocess.run([
        sys.executable, "-m", "training.train_seg",
        "--train-manifest", f"data/processed_v2/kfold/fold{i}_train.csv",
        "--val-manifest", f"data/processed_v2/kfold/fold{i}_val.csv",
        "--num-classes", "18",
        "--epochs", "50",
        "--batch-size", "8", "--size", "512",
        "--crops-per-image", "4", "--crop-source", "1280",
        "--foreground-prob", "0.5", "--val-crop",
        "--num-workers", "2",
        "--out", f"/kaggle/working/checkpoints_v2_crop1280/fold{i}.pt",
    ], cwd=PROJECT, check=True)
```

- 每张图每轮随机取 4 个 1280 原生裁剪，缩到 512；一半以矿物像素为中心；
- `--val-crop` 用中心 1280→512 裁剪评估，与训练同尺度；
- 50 轮约 3–4 小时（T4），导出、校验、评测命令不变，只把 checkpoint 目录换成 `checkpoints_v2_crop1280`；
- 服务端滑窗保持 `TILE_MAX_SIDE=1024`，部署时启用环境变量即可。

注意：旧包里的 `training/` 没有 `crop_dataset.py`，需要重新上传本次重建的 `training_bundle_v2_17class.zip`（同名新版本）。

## 7. 预期与纪律

- **不要直接拿 v2 的 mIoU 和 v1 的 0.405 比**：类别从 11 变 18，背景含义也变了，指标口径不同；
- 报告里同时给出「17 类分母」和「测试集实际出现类别」两种 mIoU，避免用分母选择美化结果；
- 重点看新增类别的逐类 IoU：海绿石、正长石、黑云母、角闪石、硬石膏大概率很弱甚至为 0；
- 测试集只在方案定稿后测一次；折间看验证集；
- 如果某个类始终为 0，说明数据量不足，不是调参能解决，报告中如实写。
