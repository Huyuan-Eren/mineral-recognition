# Colab 上传 · 训练 · 导出分步清单

适用：第一次用 Colab 跑本项目训练。目标是拿到 `models/model.onnx` 和 `models/class_names.json`，本地接上后端。

## 0. 前置

- Google 账号，能打开 [colab.research.google.com](https://colab.research.google.com)；
- 本地已完成数据转换与划分（`data/processed/train.csv`、`val.csv`、`test.csv` 存在）；
- 建议使用 **T4 GPU** 运行时（免费额度即可）。

## 1. 本地打包（约 1–2 分钟）

在项目根目录执行：

```bash
.venv\Scripts\python.exe scripts/make_colab_bundle.py
```

预期输出形如：

```
bundle: ...\colab_bundle.zip
files: ... | data pairs: 71 | size: 90-110 MB
```

包里只含训练必需内容：`training/` 代码、类别配置、`class_names.json`、三份划分 CSV、被引用的 71 张原图与 mask。**不含** JSON 原始标注、前端、后端、`.venv`。

可选：把 `colab_bundle.zip` 先上传到自己的 Google Drive，后面挂载 Drive 读取更稳。

## 2. Colab 建立运行时（约 2 分钟）

1. 新建 Notebook；
2. 菜单 **Runtime → Change runtime type → T4 GPU → Save**；
3. 验证 GPU：

```python
import torch
print(torch.__version__, torch.cuda.is_available())
```

预期：`True`。若是 `False`，回到第 2 步检查运行时类型。

## 3. 上传并解压（约 2–10 分钟，取决于上传带宽）

方式 A（直接上传）：左侧 Files 面板 → 上传 `colab_bundle.zip` → 在代码格执行：

```python
!unzip -q colab_bundle.zip -d /content/project
%cd /content/project
```

方式 B（从 Drive 读）：先挂载 Drive，再从 Drive 复制：

```python
from google.colab import drive
drive.mount('/content/drive')
!cp "/content/drive/MyDrive/colab_bundle.zip" /content/
!unzip -q /content/colab_bundle.zip -d /content/project
%cd /content/project
```

检查路径与数据：

```python
!ls data/processed
!head -2 data/processed/train.csv
```

预期：能看到 `train.csv / val.csv / test.csv / class_names.json`，且 CSV 里的路径是正斜杠。

## 4. 安装依赖（约 1–3 分钟）

```python
!pip install -q segmentation-models-pytorch albumentations onnx onnxruntime
```

Colab 自带 PyTorch，一般无需重装。若报版本冲突，再执行：

```python
!pip install -q --upgrade torch torchvision
```

## 5. 开始训练（T4 约 10–15 分钟）

**建议先把 checkpoint 输出到 Drive**，避免断线丢失：

```python
from google.colab import drive
drive.mount('/content/drive')
import os
os.makedirs('/content/drive/MyDrive/mineral_ckpt', exist_ok=True)
```

训练命令（在 `/content/project` 下）：

```python
!python -m training.train_seg \
  --train-manifest data/processed/train.csv \
  --val-manifest data/processed/val.csv \
  --num-classes 11 \
  --epochs 80 \
  --batch-size 8 \
  --size 512 \
  --num-workers 2 \
  --out /content/drive/MyDrive/mineral_ckpt/best.pt
```

预期日志：每个 epoch 一行

```
epoch=1 loss=... val_mIoU=...
saved best model
```

第一轮会下载 EfficientNet 预训练权重，慢 30–60 秒属正常；之后每轮约 10–20 秒。

> 默认启用训练增强（翻转/旋转/颜色抖动）与逆频率类别权重，学习率余弦退火。想复现旧基线可加 `--no-augment --class-weights none --epochs 40`。

> 47 张训练图很少，指标会波动。40 轮是起点，不要用单次结果下结论。

## 6. 导出 ONNX 并校验（约 2–3 分钟）

```python
!python -m training.export_onnx \
  --checkpoint /content/drive/MyDrive/mineral_ckpt/best.pt \
  --out /content/drive/MyDrive/mineral_ckpt/model.onnx \
  --size 512

!python -m training.check_onnx \
  --checkpoint /content/drive/MyDrive/mineral_ckpt/best.pt \
  --onnx /content/drive/MyDrive/mineral_ckpt/model.onnx \
  --size 512
```

预期：

```
exported ... with 11 classes
max_abs_diff=...
```

脚本会打印 `random` 与 `real` 两行：要求 **argmax 差异比例 < 1e-4** 且 `max_abs_diff < 1e-3`，任一不满足都会断言失败，**不要**把该 ONNX 拿走使用。

## 7. 拿回本地（约 1 分钟）

从 Google Drive 下载：

- `model.onnx`（约 20–25MB）
- `class_names.json`（若包里已有，可跳过）

放到本地项目的 `models/` 下，最终结构：

```
models/
  model.onnx
  class_names.json
```

## 8. 本地验证（约 2 分钟）

重启后端：

```bash
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

检查：

```bash
curl http://127.0.0.1:8000/health
```

预期：`{"status":"ok","model_loaded":true}`。

浏览器打开 `http://127.0.0.1:8000/`，上传一张薄片图；接口应返回分割结果。注意：当前 `class_names` 含 `background`，API 还未过滤背景段，这一步的展示会包含背景，属于已知待办。

## 9. 时间估算（第一次训练）

| 环节 | T4 GPU | 说明 |
|---|---|---|
| 本地打包 | 1–2 分钟 | 生成约 90–110MB zip（实测 94MB） |
| 上传到 Colab | 2–10 分钟 | 取决于上行带宽；走 Drive 更快 |
| 环境与依赖 | 2–4 分钟 | 首次安装依赖 |
| 训练 40 轮 | **10–15 分钟** | 47 张图、batch 8、512 输入 |
| 导出 + 校验 | 2–3 分钟 | 含 20 次一致性比对 |
| 下载模型 | < 1 分钟 | 约 25MB |
| **合计** | **约 15–30 分钟** | 不含排队等 GPU 的时间 |

对比参考：

- Colab **CPU 运行时**：40 轮约 60–120 分钟，不推荐；
- 本地笔记本 CPU（256 输入、10 轮）：约 10–20 分钟，只适合验证链路。

## 10. 常见问题

| 现象 | 处理 |
|---|---|
| `torch.cuda.is_available()` 为 False | 运行时类型没切到 T4，重新设置 |
| CUDA out of memory | 把 `--batch-size` 降到 4，或 `--size` 降到 384 |
| 找不到图片 / mask | 确认在 `/content/project` 下运行，CSV 路径为正斜杠 |
| `ModuleNotFoundError` | 重跑第 4 步安装命令 |
| 运行中断线 | checkpoint 已在 Drive；重新挂载后重跑训练（当前脚本不支持断点续训，会从头开始） |
| val_mIoU 一直是 0 | 检查 `--num-classes 11` 是否与 `class_names.json` 长度一致 |
| 想换类别集 | 用 `training/class_sets/v2.json` 重新转换，再按同样流程训练 |
