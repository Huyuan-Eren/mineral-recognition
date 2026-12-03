# 智能矿物识别 · 岩石薄片分割与岩石定名

面向地质专业学生与教师的岩石薄片智能分析系统：上传或拍摄偏光显微镜下的薄片图像，自动完成**矿物像素级分割 → 矿物含量统计 → 岩石定名推测 → 矿物知识卡片展示**。

> 当前状态：**设计阶段**。设计文档见 [`docs/superpowers/specs/2026-12-01-mineral-thin-section-design.md`](docs/superpowers/specs/2026-12-01-mineral-thin-section-design.md)，代码开发中。

## 功能规划

- 薄片图像语义分割（矿物类别像素级识别）
- 按像素占比统计各类矿物含量
- 基于含量的岩石定名（规则引擎，条件不足时降级为只报含量）
- 矿物知识卡片（化学式、硬度、解理、光泽等）
- Web 上传页 + 手机对显微镜目镜拍摄入口（PWA）
- 双偏振（PPL / XPL）小样本对比实验（离线实验，非线上功能）

## 技术路线

- **主线**：U-Net + EfficientNet-B0 端到端语义分割，ONNX 导出，笔记本 CPU 可推理
- **亮点实验**：单偏光（PPL）vs 正交偏光（XPL）双流融合对比
- **后端**：FastAPI + ONNX Runtime
- **前端**：原生 HTML/CSS/JS + ECharts，PWA

## 数据与许可

本仓库**不包含**原始数据集，仅提供来源与许可说明。

| 数据 | 用途 | 许可 | 说明 |
|---|---|---|---|
| [Rock slice dataset and labels](https://www.kaggle.com/datasets/xuerenjianhua/rock-slice-dataset-and-labels) | 分割训练主数据 | CC BY-NC-SA 4.0 | 源自南京大学开源薄片数据；**仅非商用**，需署名，派生数据同许可 |
| [Zenodo 10.5281/zenodo.20698563](https://doi.org/10.5281/zenodo.20698563) | 补充/替代分割数据 | CC BY 4.0 | SEM 图像 + 标注 + 代码 |
| [Minerals Identification Dataset](https://www.kaggle.com/datasets/asiedubrempong/minerals-identification-dataset) | 手标本素材（可选） | CC0 | 7 类手标本照片 |

使用本项目代码与数据时，请遵守上述各自许可；数据许可**不随代码的 MIT 许可转移**。

## 开源借鉴与合规

本项目优先使用宽松许可的开源库（`segmentation_models_pytorch`、`torchvision`、`albumentations`、`onnxruntime`、`FastAPI`）。对参考过的项目遵循：

- MIT 许可代码：可复制修改，保留原版权声明；
- 无 LICENSE 仓库：只学习方法与思路，自行重写；
- CC BY-NC-ND：仅阅读，不复制、不演绎；
- GPL 代码：仅作外部工具运行，不并入本项目。

详细的借鉴清单、引用格式与合规检查表见设计文档第 9 节。

## 里程碑

| 周 | 内容 |
|---|---|
| W1–W2 | 数据核查与划分、U-Net baseline |
| W3–W4 | 模型调优与消融实验 |
| W5–W6 | 自采 PPL/XPL 配对数据、双偏振对比实验 |
| W7–W8 | 含量统计、FastAPI 接口、前端结果页与知识库 |
| W9–W10 | PWA 拍照入口、演示脚本、报告与答辩准备 |

## 目录结构（规划）

```
backend/     FastAPI 服务与推理
frontend/    Web / PWA 页面
training/    数据准备、训练、评测、导出、双偏振实验
models/      ONNX 模型与类别表
docs/        设计文档与采集 SOP
```

## 本地运行

需要 Python 3.11–3.13（3.14 暂无 pydantic-core 预编译轮子）。

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r backend/requirements.txt
uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

打开 `http://127.0.0.1:8000/`；Windows 也可双击 `demo.cmd`。

开发分支使用 `dev.cmd` 启动：后端带 `--reload`，修改 `backend/` 代码会自动重启；前端是静态文件，保存后刷新页面即可。`main` 分支保持初审演示版冻结。

```bash
dev.cmd
```

当前可用接口：

- `GET /health`
- `GET /api/minerals`、`GET /api/minerals/{key}`
- `POST /api/classify-rock`，请求体 `{"ratios": {"quartz": 0.42, "feldspar": 0.31}}`

模型文件：`models/model.onnx` + `class_names.json`；缺失时服务可启动，但预测接口返回 503，前端自动回落演示数据。

集成模式：把多个 ONNX 放入 `models/ensemble/*.onnx`，后端自动平均概率；删除该目录即回退单模型。当前部署 5 折集成，CPU 单张约 2.1 秒；旧的 v1/v2 备份在 `models/ensemble_v1v2/`，需要时可移回。

训练与模型导出步骤见 [docs/colab-training-guide.md](docs/colab-training-guide.md)；没有 Google 账号时可走 [docs/kaggle-training-guide.md](docs/kaggle-training-guide.md)；5 折按薄片交叉验证见 [docs/kfold-training-guide.md](docs/kfold-training-guide.md)；17 类矿物 v2 训练包见 [docs/v2-17class-guide.md](docs/v2-17class-guide.md)。

前端联调（无需真实模型）可用假分割器启动 8001：

```bash
.venv\Scripts\python.exe scripts/serve_mock.py
```

页面内置两张域内示例薄片（石英、碳酸盐），点击即走真实推理；示例图来自训练数据集，CC BY-NC-SA 仅教学使用。

## 声明

本项目输出仅供教学与科研辅助，**不替代专业岩矿鉴定**，不用于矿产勘探或工程决策。

## 许可

代码采用 [MIT](LICENSE) 许可；文档采用 CC BY 4.0。数据集遵循其各自许可。
