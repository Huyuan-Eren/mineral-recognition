# 5 折按薄片交叉验证：训练 · 导出 · 集成

固定测试集 `test.csv`（7 片薄片）不动；把 `train.csv + val.csv` 的 36 片薄片做 5 折，用于更可信的均值±方差和折集成。

## 0. 折的构成（seed 42）

| 折 | 训练图 | 验证图 | 训练/验证薄片 | 训练类别 |
|---|---|---|---|---|
| fold0 | 49 | 10 | 28 / 8 | 10 |
| fold1 | 48 | 11 | 29 / 7 | 10 |
| fold2 | 47 | 12 | 29 / 7 | 10 |
| fold3 | 46 | 13 | 29 / 7 | 10 |
| fold4 | 46 | 13 | 29 / 7 | 9（缺堇青石） |

fold4 缺堇青石是样本太少导致的正常现象，折集成会由其他折补上；报告里要写明。

## 1. 本地生成折（可重复执行）

```bash
.venv\Scripts\python.exe -m training.kfold
```

输出在 `data/processed/kfold/`：`fold0_train.csv` … `fold4_val.csv`。

## 2. 本地打包（包含折 CSV）

```bash
.venv\Scripts\python.exe scripts/make_colab_bundle.py --out training_bundle_kfold.zip
```

预期输出 `data pairs: 71`，包体仍在 95MB 左右（只多 10 个小 CSV）。

## 3. Kaggle 准备

1. 新建 Notebook，Accelerator **GPU T4×2**、Internet **On**；
2. 把 `training_bundle_kfold.zip` 上传为新 Dataset 版本，Add Input；
3. 复制到 `/kaggle/temp/project`（沿用之前的方式）：

```python
!rm -rf /kaggle/temp/project
!mkdir -p /kaggle/temp/project
!cp -r /kaggle/input/datasets/<你的用户名>/<数据集名>/* /kaggle/temp/project/
%cd /kaggle/temp/project
!ls data/processed/kfold
```

4. 安装依赖：

```python
!pip install -q segmentation-models-pytorch albumentations onnx onnxruntime
```

## 4. 训练 5 折（约 2–3.5 小时）

用一个 Python 单元格循环，避免手动点 5 次：

```python
import subprocess

for i in range(5):
    subprocess.run([
        "python", "-m", "training.train_seg",
        "--train-manifest", f"data/processed/kfold/fold{i}_train.csv",
        "--val-manifest", f"data/processed/kfold/fold{i}_val.csv",
        "--num-classes", "11",
        "--epochs", "80",
        "--batch-size", "8",
        "--size", "512",
        "--num-workers", "2",
        "--out", f"/kaggle/working/checkpoints/fold{i}.pt",
    ], check=True)
```

每折开头应打印 `class_weights=...`，结束打印 `best_val_mIoU=...`。
**记录 5 个 best_val_mIoU，算均值和标准差**——这是比单次测试更可信的指标。

时间：每折 25–40 分钟。中断后已完成的折不会重跑（`check=True` 会停在失败处，修好后可从该折继续）。

## 5. 导出 5 个 ONNX

```python
import os
import subprocess

os.makedirs("/kaggle/working/models/ensemble", exist_ok=True)
for i in range(5):
    subprocess.run([
        "python", "-m", "training.export_onnx",
        "--checkpoint", f"/kaggle/working/checkpoints/fold{i}.pt",
        "--out", f"/kaggle/working/models/ensemble/fold{i}.onnx",
        "--size", "512",
    ], check=True)
```

导出会自动做 BN 融合。可对任意一折做一致性校验：

```python
!python -m training.check_onnx --checkpoint /kaggle/working/checkpoints/fold0.pt --onnx /kaggle/working/models/ensemble/fold0.onnx --size 512 --manifest data/processed/test.csv
```

## 6. 在固定测试集上评测折集成

```python
!python -m training.evaluate_ensemble \
  --checkpoints /kaggle/working/checkpoints/fold0.pt /kaggle/working/checkpoints/fold1.pt /kaggle/working/checkpoints/fold2.pt /kaggle/working/checkpoints/fold3.pt /kaggle/working/checkpoints/fold4.pt \
  --manifest data/processed/test.csv \
  --out /kaggle/working/fold_ensemble_metrics.json
```

对比基线：v1 0.303、v2 0.338、v1+v2 集成 0.393。
测试集只在每个方案定稿后测一次，不要反复调。

## 7. 下载并部署

从 Output 下载 5 个 `fold*.onnx`（约 115MB），放到本地：

```
models/ensemble/fold0.onnx
...
models/ensemble/fold4.onnx
```

部署前把现在的 `01_v1.onnx`、`02_v2.onnx` 移出 `models/ensemble/`（例如移到 `models/archive/`）。
后端会自动加载该目录下所有 ONNX 并平均概率。5 个模型 CPU 单张约 1.6 秒；如果嫌慢，只保留表现最好的 3 折。

## 8. 注意事项

- 配额：5 折约 2–3.5 小时 GPU，30 小时/周足够；建议用 **Save Version → Save & Run All** 无人值守；
- 5 个 ONNX 共约 115MB，会被 gitignore，换机器需重新下载；
- fold4 训练集缺堇青石，单折报告要注明，集成结果不受单折缺失影响；
- 只有 36 片开发集，折间方差可能不小，这正是要用均值±标准差的原因，不要只挑最好的一折。
