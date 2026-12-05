# Kaggle Notebook 上传 · 训练 · 导出分步清单

适用：已有 Kaggle 账号、但暂时无法使用 Colab 的情况。Kaggle 与 Colab 流程相似，区别在于：**GPU 和 Internet 必须先完成手机验证**，资源通过「私有 Dataset + Add Input」挂载。

> 平台规则会调整，以下配额与入口以你打开页面时显示为准。核对日期：2026-12-01。

## 0. 前置（必须完成）

1. 登录 Kaggle；
2. 右上头像 → **Settings** → **Phone Verification**，完成手机验证。
   - 未验证时 Accelerator 里不会有 GPU 选项，Internet 开关也会是灰的；
   - 验证入口与是否支持 +86 号码以页面提示为准。
3. 本地已完成数据转换与划分（`data/processed/train.csv`、`val.csv`、`test.csv` 存在）。

当前 Kaggle 免费资源概况（以页面为准）：

| 项 | 规则 |
|---|---|
| 加速器 | GPU T4 ×2（P100 已退役） |
| GPU 额度 | 约 30 小时/周，按实际使用时间扣 |
| 单次会话 | 最长 12 小时（TPU 9 小时） |
| 输出磁盘 | `/kaggle/working` 约 20GB |
| Internet | 默认关闭，需手动开启（需手机验证） |

## 1. 本地打包（约 1–2 分钟）

在项目根目录执行：

```bash
.venv\Scripts\python.exe scripts/make_colab_bundle.py --out training_bundle.zip
```

预期：

```
bundle: ...\training_bundle.zip
files: 162 | data pairs: 71 | size: 94.2 MB
```

包里只有训练必需内容（代码、类别配置、CSV、71 对图片与 mask），不含原始 JSON、前端、后端。

## 2. 上传为私有 Dataset（约 2–10 分钟）

1. Kaggle 首页 → 左侧 **Datasets** → **New Dataset**；
2. 上传 `training_bundle.zip`，标题可填 `mineral-train3`（以你实际的名字为准，后面用真实 slug）；
3. 可见性选 **Private** → **Create**；
4. 等待处理完成（约 1–3 分钟）。Kaggle 会自动解压 zip。

把这个数据集加到 Notebook：

1. 打开你的 Notebook；
2. 右侧 **Add Input** → **Your Datasets** → 找到你的数据集（例如 `mineral-train3`）→ **Add**；
3. 挂载路径形如：

```
/kaggle/input/datasets/<你的用户名>/mineral-train3/
```

里面直接是 `data / models / training` 三个目录，不是 zip。用 `!ls /kaggle/input/datasets/<你的用户名>` 确认实际名字。

## 3. 新建 Notebook 并配置（约 2 分钟）

1. 首页 **Create → New Notebook**；
2. 右侧 **Session options**：
   - **Accelerator**：`GPU T4 x2`（若只有 CPU，回到第 0 步检查手机验证）；
   - **Internet**：`On`（安装依赖、下载预训练权重都需要）；
   - 若有 **Persistence** 选项，建议选包含 Files 的模式，便于会话重启后保留 `/kaggle/working` 文件；
3. 验证 GPU：

```python
!nvidia-smi
import torch
print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count())
```

预期：能看到 T4 显卡；`True 2`。训练脚本默认只用第一张卡，第二张空闲是正常的。

## 4. 复制到 /kaggle/temp 并检查（约 1–2 分钟）

```python
!ls /kaggle/input/datasets/<你的用户名>
!ls /kaggle/input/datasets/<你的用户名>/mineral-train3
!mkdir -p /kaggle/temp/project
!cp -r /kaggle/input/datasets/<你的用户名>/mineral-train3/* /kaggle/temp/project/
%cd /kaggle/temp/project
!ls data/processed
!head -2 data/processed/train.csv
```

预期：能看到 `train.csv / val.csv / test.csv / class_names.json`，CSV 内路径为正斜杠。

> `/kaggle/input` 是只读的；训练数据放 `/kaggle/temp`（不参与持久化上传），产物写 `/kaggle/working`。

## 5. 安装依赖（约 1–3 分钟）

Kaggle 已预装 PyTorch，只需补项目依赖：

```python
!pip install -q segmentation-models-pytorch albumentations onnx onnxruntime
```

## 6. 开始训练（T4 约 10–15 分钟）

```python
!python -m training.train_seg \
  --train-manifest data/processed/train.csv \
  --val-manifest data/processed/val.csv \
  --num-classes 11 \
  --epochs 80 \
  --batch-size 8 \
  --size 512 \
  --num-workers 2 \
  --out /kaggle/working/checkpoints/best.pt
```

预期每轮一行：

```
epoch=1 loss=... val_mIoU=...
saved best model
```

说明：

- 第一轮会下载 EfficientNet 预训练权重，多等 30–60 秒；
- 默认启用训练增强与逆频率类别权重，学习率余弦退火；想复现旧基线加 `--no-augment --class-weights none --epochs 40`；
- 47 张训练图，指标波动大，80 轮是这一版的上限，先看曲线；
- 训练期间不要关闭浏览器后不管：交互会话长时间空闲会被回收，且 GPU 时间照常消耗。不用 GPU 时把 Accelerator 切回 None 或手动 **Stop Session**。

## 7. 导出 ONNX 并校验（约 2–3 分钟）

```python
!python -m training.export_onnx \
  --checkpoint /kaggle/working/checkpoints/best.pt \
  --out /kaggle/working/models/model.onnx \
  --size 512

!python -m training.check_onnx \
  --checkpoint /kaggle/working/checkpoints/best.pt \
  --onnx /kaggle/working/models/model.onnx \
  --size 512
```

预期：

```
exported ... with 11 classes
max_abs_diff=...
```

脚本会打印 `random` 与 `real` 两行：要求 **argmax 差异比例 < 1e-4**、**logits 相对误差 < 1e-3 且绝对误差 < 5e-3**，任一不满足都会断言失败，**不要**使用该 ONNX。随机输入取 [0,1] 均匀噪声（与 `/255` 同值域）；不要用正态随机数，否则极端抽样会把 logits 放大、绝对误差误报超标。绝对门槛按 logits 量级放宽到 5e-3，是否有导出错误主要看相对误差与 argmax 比例。

## 8. 立刻下载产物（约 1 分钟）

Kaggle 的会话输出不会自动永久保留。训练完成后**马上**从右侧 **Output** 面板下载：

- `checkpoints/best.pt`（约 25MB，可选备份）
- `models/model.onnx`（约 20–25MB，**必须**）
- `data/processed/class_names.json`（包里已有，可跳过）

如果你确实想保留 Notebook 输出：使用 **Save Version → Save & Run All (Commit)**。注意它会**从头重跑一遍**，会再消耗 GPU 额度；只想存代码用 **Quick Save**（不保留运行产物）。

## 9. 拿回本地并验证（约 2 分钟）

把 `model.onnx`、`class_names.json` 放进本地 `models/`：

```
models/
  model.onnx
  class_names.json
```

重启后端：

```bash
.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/health
```

预期：`{"status":"ok","model_loaded":true}`。

浏览器打开 `http://127.0.0.1:8000/`，上传薄片图应返回真实分割结果，页面来源标记变为「接口结果」。

## 10. 时间估算（第一次训练）

| 环节 | Kaggle T4 ×2 | 说明 |
|---|---|---|
| 本地打包 | 1–2 分钟 | 约 94MB |
| 上传 Dataset | 2–10 分钟 | 取决于上行带宽 |
| 挂载 + 解压 | 1–2 分钟 | `/kaggle/input` 只读 |
| 安装依赖 | 1–3 分钟 | PyTorch 已预装 |
| 训练 40 轮 | **10–15 分钟** | 47 张图、batch 8、512 输入 |
| 导出 + 校验 | 2–3 分钟 | 含 20 次一致性比对 |
| 下载模型 | < 1 分钟 | 约 25MB |
| **合计** | **约 15–30 分钟** | 不含 GPU 排队时间 |

## 11. Kaggle 与 Colab 的差异

| 项 | Kaggle | Colab |
|---|---|---|
| 账号 | 已有 Kaggle 即可 | 需要 Google 账号 |
| GPU/Internet | **必须先手机验证** | 一般不需要 |
| 加速器 | T4 ×2（P100 已退役） | 动态分配 |
| 数据挂载 | 私有 Dataset + Add Input | 直接上传或 Drive |
| 会话上限 | 12 小时 | 视可用性 |
| 额度 | 约 30 小时/周 | 不保证 |

## 12. 常见问题

| 现象 | 处理 |
|---|---|
| Accelerator 没有 GPU 选项 | 完成手机验证；仍无则换浏览器/稍后再试 |
| Internet 开关是灰的 | 同上，手机验证未完成 |
| GPU 排队 / unavailable | 高峰期正常，稍后重试；先切回 None 省额度 |
| 找不到数据目录 | `!ls /kaggle/input/datasets/<你的用户名>` 确认真实目录名 |
| CUDA out of memory | `--batch-size 4` 或 `--size 384` |
| 会话断开 | `/kaggle/working` 有 Persistence 时可保留；否则重跑并尽快下载 |
| 训练完文件丢了 | 没下载也没 Commit；下次训练后立即下载 `model.onnx` |
| `ModuleNotFoundError` | 重跑第 5 步安装命令 |
| val_mIoU 一直是 0 | `--num-classes 11` 与 `class_names.json` 长度是否一致 |
| 想扩展类别 | 新建 `training/class_sets/v2.json`，重新转换后按本流程训练 |

## 参考

- Kaggle Notebooks 文档：<https://www.kaggle.com/docs/notebooks>
- Kaggle Datasets 文档：<https://www.kaggle.com/docs/datasets>
- 配额与会话限制以 Notebook 右侧 Session options 显示为准。
