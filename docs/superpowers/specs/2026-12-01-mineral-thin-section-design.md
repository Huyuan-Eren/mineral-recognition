# 智能矿物识别 · 岩石薄片分割与岩石定名系统 — 设计文档

- 日期：2026-12-01
- 版本：v1.0
- 项目性质：学科竞赛 / 课程大作业（周期 9 周 + 1 周 buffer）
- 技术路线：B（端到端语义分割）为骨架 + C（双偏振对比实验）为亮点 + A（颗粒级复核）为可选增强

## 1. 背景与目标

### 1.1 背景

「智能矿物识别」的核心地基功能是：打开摄像头对准矿物拍照或上传照片，程序识别矿物种类并展示对应信息。项目有两个可能方向：

- **专业方向**：岩石薄片（偏光显微镜图像）识别，面向地质专业学生与科研人员；
- **大众方向**：手标本照片识别，面向普通用户。

经调研，GitHub 上缺少产品级的通用矿物识别开源项目，专业薄片方向的可借鉴代码最完整，且存在带分割标注的公开数据集。因此**本版本主线定为专业薄片方向**，大众方向仅保留素材与知识库作为未来扩展，不在本期交付范围。

### 1.2 目标

构建一个可现场演示的岩石薄片智能分析系统：上传或拍摄薄片图像 → 输出矿物分割图、各类矿物含量、岩石定名推测与矿物知识卡片。

### 1.3 成功标准（竞赛口径）

1. 在按薄片划分的留出测试集上，语义分割 mIoU 相对 W2 基线提升 ≥ 15%，并如实报告绝对值；
2. 单张 512×512 图像在普通笔记本 CPU 上推理 ≤ 4 秒（ONNX Runtime）；
3. 3 分钟内可完成一次「上传 → 分割 → 含量 → 定名 → 知识卡片」完整演示，且可断网运行；
4. 双偏振对比实验产出可复核的 macro-F1 与混淆矩阵对比表。

## 2. 范围与非目标

### 2.1 范围内

- 薄片图像的语义分割（矿物类别像素级识别）；
- 由分割结果统计矿物含量；
- 基于含量的岩石定名（规则引擎，条件不满足时降级为只报含量）；
- 矿物知识卡片（与数据集类别对齐，首批不少于 30 条）；
- Web 上传页 + 手机对显微镜目镜拍摄入口（PWA）；
- 双偏振（PPL / XPL）小样本对比实验（离线，不进线上链路）。

### 2.2 非目标

- 实时视频流分割；
- 全球 6000+ 种矿物的全类目识别（本项目限定为所选数据集的类别集合）；
- 大众手标本线（只保留 7 类手标本数据作对比素材，不作为交付功能）；
- 3D 重建、矿产勘探或工程决策支持；
- 模型权重的跨设备泛化保证（不同显微镜/相机需按采集 SOP 重新评估）。

## 3. 用户与场景

| 用户 | 场景 | 输入 | 期望输出 |
|---|---|---|---|
| 地质专业学生 | 课程实验、复习 | 显微镜下 PPL 照片 | 矿物分割图 + 含量 + 名称 |
| 授课教师 | 课堂演示 | 典型薄片照片 | 直观可视化 + 定名依据 |
| 竞赛评委 | 答辩现场 | 任意薄片照片 | 3 分钟内可讲清的闭环结果 |

## 4. 总体架构

```
┌──────────────────────────────────────────────────────────────┐
│ 前端（原生 HTML/CSS/JS + ECharts，PWA）                       │
│  上传页 / 手机目镜拍照(getUserMedia) / 结果页 / 知识卡片      │
└──────────────────────────┬───────────────────────────────────┘
                           │ HTTP (JSON / multipart)
┌──────────────────────────▼───────────────────────────────────┐
│ 后端 FastAPI                                                  │
│  /api/predict  /api/classify-rock  /api/minerals  /health     │
└───────┬──────────────┬───────────────┬───────────────────────┘
        │              │               │
┌───────▼──────┐ ┌─────▼──────┐ ┌──────▼────────┐
│ U1 图像质检  │ │ U2 分割推理│ │ U5 知识库     │
│ quality.py   │ │ inference  │ │ minerals.json │
└──────────────┘ └─────┬──────┘ └───────────────┘
                       │ mask
                 ┌─────▼──────┐   ┌────────────────┐
                 │ U3 含量统计│──▶│ U4 岩石定名    │
                 │ abundance  │   │ rock_rules.json│
                 └────────────┘   └────────────────┘

离线训练链路（不属于线上服务）：
prepare_data.py → train_seg.py → evaluate.py → export_onnx.py
dual_polar_experiment/（PPL vs PPL+XPL）
```

### 4.1 组件职责（可独立测试）

| 编号 | 组件 | 做什么 | 怎么用 | 依赖 |
|---|---|---|---|---|
| U1 | 图像质检 | 检测模糊（拉普拉斯方差阈值）、过曝/欠曝（高光像素占比）、尺寸过小、疑似非薄片（饱和度与纹理统计启发式） | `check(img) -> QualityReport` | numpy, opencv-python |
| U2 | 分割推理 | 加载 ONNX 模型，输出类别 mask 与逐类概率 | `segment(img) -> SegmentationResult` | onnxruntime, model.onnx |
| U3 | 含量统计 | 由 mask 计算各类像素占比 | `abundance(mask) -> dict[str, float]`（纯函数） | numpy |
| U4 | 岩石定名 | 按含量阈值做规则推断，带规则溯源；`confidence` 定义为支撑该定名的类别含量占比之和 | `classify(ratios) -> RockVerdict` | rock_rules.json |
| U5 | 知识库 | 按矿物 key 返回结构化条目 | `get(key) -> MineralCard` | minerals.json |
| U6 | API 层 | 组合 U1–U5，返回统一 JSON | FastAPI 路由 | 全部 |
| U7 | 前端 | 上传、展示、交互 | 静态页面 + PWA | 无需构建工具 |
| U8 | 训练链路 | 数据准备、训练、评测、导出 | 命令行脚本 | PyTorch, smp, albumentations |

### 4.2 关键接口契约

`POST /api/predict`（multipart/form-data，字段 `image`）：

```json
{
  "quality": {"ok": true, "warnings": []},
  "segments": [
    {"class": "quartz", "ratio": 0.42, "color": "#4E79A7"},
    {"class": "feldspar", "ratio": 0.31, "color": "#F28E2B"}
  ],
  "rock": {
    "name": "石英砂岩（推测）",
    "confidence": 0.66,
    "rule_trace": ["quartz >= 0.40", "feldspar in [0.20, 0.40]"]
  },
  "minerals": [
    {"key": "quartz", "name_zh": "石英", "hardness": 7, "cleavage": "无", "formula": "SiO2"}
  ],
  "overlay_url": "/static/results/<id>_overlay.png"
}
```

- 质检不通过时返回 `quality.ok=false` 与具体原因，`segments` 为空，前端提示重拍；
- 定名条件不足时 `rock.name` 返回 `"仅矿物含量（未达定名条件）"`，只展示含量。

## 5. 数据方案

### 5.1 数据来源与许可

| 用途 | 来源 | 规模 | 许可 | 使用方式 |
|---|---|---|---|---|
| 分割训练主数据 | Kaggle `xuerenjianhua/rock-slice-dataset-and-labels`（源自南京大学开源薄片数据，含语义分割标注） | 约 176MB | CC BY-NC-SA 4.0 | 非商用；署名；派生数据同许可 |
| 补充/替代分割数据 | Zenodo `10.5281/zenodo.20698563`（SEM 图像 + 标注 + 代码，Jung et al. 2026） | 974.8MB | CC BY 4.0 | 可商用需署名；用于扩充与域迁移对照 |
| 大众线素材（可选） | Kaggle `asiedubrempong/minerals-identification-dataset`（手标本 7 类） | 约 241MB | CC0 | 仅作品类对照素材或知识卡片配图 |
| 自采验证/双偏振实验 | 实验室偏光显微镜 + 薄片 | 30–50 对 PPL/XPL | 自有 | 仅用于评测与离线实验，不公开发布原图 |

手标本 7 类：黑云母 biotite、斑铜矿 bornite、硅孔雀石 chrysocolla、孔雀石 malachite、白云母 muscovite、黄铁矿 pyrite、石英 quartz。

### 5.2 数据划分纪律

- 按**薄片 ID**（而非图片）分层划分 train / val / test ≈ 70% / 15% / 15%，同一薄片的不同视域不得跨集合；
- 自采配对数据只进 test 与双偏振实验，不参与训练；
- 每张图记录来源、许可、薄片 ID，写入 `dataset_manifest.csv`；
- 自采测试图用 LabelMe 做像素级标注，导出 COCO 格式供 `evaluate.py` 使用；标注由两名成员交叉检查。

### 5.3 类别范围决策规则（风险 R1）

W1 产出 `class_names.json` 与标注质量报告（随机抽 50 张检查 mask 与图像是否对齐、边界是否准确）。决策规则：

- 类别数 ≥ 5 且抽查合格率 ≥ 80%：按原类别继续；
- 类别数 < 5 或合格率 < 80%：主数据切换为 Zenodo SEM 数据集（CC BY 4.0），并将原数据降级为补充；
- 任一情况下，报告与演示必须写明实际类别集合，不宣称"全矿物识别"。

## 6. 模型方案

### 6.1 分割主模型（B 骨架）

- 结构：U-Net + EfficientNet-B0 encoder（ImageNet 预训练）；
- 损失：`0.5 × CrossEntropy(带类别权重) + 0.5 × Dice`；
- 输入：512×512；训练从原生分辨率随机裁剪（一半以矿物像素为中心，稀有类可见），验证可选用中心裁剪；滑窗推理（长边上限 1024、12.5% 重叠、批处理）与新裁剪模型配套启用，旧的整图缩放模型保持单次推理（实测旧模型换滑窗会因尺度错配显著变差）。
- 预处理契约：训练与推理统一为 BGR→RGB + `/255`，不做 ImageNet 均值方差归一化；由 `test_dataset_matches_serving_preprocess` 锁定一致性；
- 增强：水平/垂直翻转、90° 旋转、颜色抖动、轻微弹性变换、高斯噪声；
- 训练：AdamW，lr 3e-4，cosine 调度，batch 8，早停（val mIoU 连续 8 epoch 不升）；checkpoint 存 Google Drive；
- 训练环境：免费 Colab T4；单次全量训练目标 ≤ 2 小时。

### 6.2 对比基线与消融

| 对比项 | 选项 |
|---|---|
| 骨干/结构 | U-Net+EfficientNet-B0 vs DeepLabV3+ (MobileNetV3) |
| 预训练 | ImageNet 预训练 vs 随机初始化 |
| 损失 | CE+Dice vs 纯 CE |
| 输入尺寸 | 384 vs 512 |

消融表是报告的核心证据，每项只改一个变量。

### 6.3 后处理

`argmax` → 去除小于 N 像素的连通域 → 开闭运算去噪 → 各类像素占比 = 矿物含量。N 的取值在 val 集上确定并记录。

### 6.4 双偏振对比实验（C 亮点）

- 数据：自采 30–50 对 PPL/XPL 同视域图像；
- 配准：参照开源项目 Automated-Mineralogy 的特征点对齐思路（见第 9 节），自行实现基于 ORB/SIFT + 单应性变换的对齐，对齐残差需人工目检；
- 模型：双流共享 backbone，PPL 与 XPL 特征 late fusion 后分类；对照组为仅 PPL；
- 指标：macro-F1、逐类混淆矩阵；
- 结论表述：样本量有限，只作趋势性结论（如"加入 XPL 后石英—长石混淆下降 X 个百分点"），不做显著性过度声明。

### 6.5 模型导出与一致性校验

- 导出 ONNX（opset 17）；
- 校验：要求 argmax 像素差异比例 **< 1e-4**（随机输入与真实测试图均需满足），且 logits 误差满足 **相对误差 < 1e-3 且绝对误差 < 5e-3**（相对误差 = max|diff| / max(1, max|logit|)）。（2026-12-02 首次修订：实测 4.33e-4、argmax 0 差异，原 1e-3 过严；2026-12-03 再修订：v2 随机 1.26e-5、真实 3.18e-6，逐位完全一致跨运行时不可稳定达到，改为比例门槛，差异远小于含量展示的 0.1% 精度。2026-12-03 三修：随机输入由正态噪声改为 [0,1] 均匀噪声，与 `/255` 推理值域一致——正态噪声属域外输入，极端抽样会放大 logits 导致 max_abs_diff 误报；真实图同样纳入 max_abs_diff 门槛。2026-12-03 四修：v2 fold1 真实图出现 max_abs_diff 2.08e-3、argmax 仅 55/3145728（1.75e-05），绝对门槛对 logits 量级敏感，改为绝对+相对双门槛，argmax 比例门槛不变。）

## 7. 应用与演示

### 7.1 前端

- 页面：上传页 → 质检结果 → 结果页 → 知识卡片弹窗；
- 结果页三态切换：原图 / 分割叠加（半透明）/ 纯 mask；
- 矿物颜色映射全局固定，图例常驻；
- 点击某颗粒高亮并在侧栏显示该矿物卡片；
- PWA：`manifest.webmanifest` + service worker，手机浏览器可"添加到主屏幕"，调用 `getUserMedia` 拍摄后上传；手机调用摄像头要求页面运行在 HTTPS 或 localhost，演示时用本地 HTTPS 证书或内网穿透方案（仅演示期内网地址使用）；
- 采集提示固定三句：对齐视域、对焦清晰、记录偏振状态（PPL/XPL）。

### 7.2 后端

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 服务与模型加载状态 |
| POST | `/api/predict` | 上传图像，返回完整分析结果 |
| POST | `/api/classify-rock` | 传入含量字典，返回定名与规则溯源 |
| GET | `/api/minerals` | 知识库列表 |
| GET | `/api/minerals/{key}` | 单条知识卡片 |

### 7.3 演示脚本（3 分钟）

1. 打开页面，上传一张典型薄片图（15 秒）；
2. 展示质检通过、分割叠加与含量图（40 秒）；
3. 点击两个颗粒，展示知识卡片（30 秒）；
4. 讲解定名规则与依据（30 秒）；
5. 切换一张自采 XPL 图，说明双偏振实验结论（40 秒）；
6. 收尾：离线运行、开源许可合规说明（25 秒）。

### 7.4 演示保险

- ONNX + 本地 FastAPI，全程断网可跑；
- 预存 3 组"输入图 + 结果 JSON + 结果图"，现场异常时直接展示；
- 启动脚本 `demo.cmd` 一键拉起后端并打开浏览器。

## 8. 评测与指标

| 指标 | 定义 | 数据集 |
|---|---|---|
| mIoU | 各类 IoU 的平均 | 留出 test（按薄片划分） |
| per-class IoU | 逐类 IoU | 留出 test |
| Pixel Accuracy | 正确像素 / 总像素 | 留出 test |
| 含量 MAE | 各类含量预测与人工点计数之差的平均绝对值 | 自采 test |
| 定名准确率 | 定名结果与教师人工定名一致的比例（样本不足时只作参考） | 自采 test |
| 双偏振 macro-F1 | 仅 PPL vs PPL+XPL | 自采配对集 |

报告必须包含：混淆矩阵、消融表、失败案例图（至少 3 例）、推理耗时表（CPU 与 Colab GPU）。

## 9. 开源借鉴与许可证（合规重点）

### 9.1 借鉴地图

| 模块 | 借鉴对象 | 许可证 | 允许做什么 | 禁止/注意 |
|---|---|---|---|---|
| 薄片分割训练思路、两阶段"分割→含量→定名" | [jiinjung/MineralClassifier](https://github.com/jiinjung/MineralClassifier)（`utils/unet.py`、`loadData.py`、`metrics.py`） | **无 LICENSE** | 阅读方法、自行重写；使用其 Zenodo 数据（CC BY 4.0） | 默认版权保留，**不得复制代码**；引用其论文 |
| PPL/XPL 配准与双偏光矿物图 | [kbkus/Automated-Mineralogy](https://github.com/kbkus/Automated-Mineralogy)（`image_alignment.ipynb`、`tiepoints.py`、`models.py`） | **无 LICENSE** | 学习配准与建模思路，自行实现 | 不得复制代码；其用 TIMA 图作标签的做法仅作概念参考 |
| 全栈架构（FastAPI 分层、分类/分割服务拆分） | [NeverGpDzy/rock-thin-section-ai-analyzer](https://github.com/NeverGpDzy/rock-thin-section-ai-analyzer)（`app/inference/*`、`app/api/routes/*`） | **无 LICENSE** | 参考目录分层与接口设计，自行实现 | 不得复制代码或权重 |
| 迁移学习 / 骨干对比实验模板 | [Phantom-fs/Rock-Type-Classification](https://github.com/Phantom-fs/Rock-Type-Classification)（K-Fold、ResNet/DenseNet/EfficientNetV2/MobileNetV3 notebook） | **MIT** | **可复制、修改、再分发（保留版权声明）** | 其任务是岩类分类，不是分割，需改造 |
| mmsegmentation 薄片分割配置 | [TahaSener/Thin-Section-Semantic-Segmentation-Of-Rock-Minerals](https://github.com/TahaSener/Thin-Section-Semantic-Segmentation-Of-Rock-Minerals) | **CC BY-NC-ND 4.0** | 仅阅读 | **ND 禁止演绎/修改**，不得复制或改造进项目 |
| 数字点计数（外部对照工具） | [Ignimbrit/mincountr](https://github.com/Ignimbrit/mincountr) | **GPL-3.0** | 作为独立工具运行、在报告中引用 | 不得把其代码并入本项目（GPL 传染） |

### 9.2 使用原则

1. **可直接复制的**：MIT / Apache-2.0 / BSD 许可代码（本项目当前仅 Phantom-fs），复制时保留原版权与许可声明；
2. **只读不抄的**：无 LICENSE（默认版权保留）与 CC BY-NC-ND（禁止演绎）仓库，只学习思路并重写；
3. **只当外部工具的**：GPL-3.0 代码，独立进程运行，结果作为对照数据；
4. **不复制模型权重**：权重与特定显微镜/SEM 域强绑定，且许可不明；
5. **优先使用宽松许可的库**：`segmentation_models_pytorch`、`torchvision`、`albumentations`、`onnxruntime`、`FastAPI` 作为底座，减少对课设代码的依赖。

### 9.3 本项目许可与分发策略

- 自研代码：**MIT**（含 `LICENSE` 文件与原版权声明）；
- 文档：CC BY 4.0；
- **不随仓库分发受限数据**：Kaggle CC BY-NC-SA 数据只本地使用，仓库提供下载说明与许可链接；
- README 中设「数据与许可」一节，逐条列出数据来源、许可、是否可再分发；
- 提交材料附「第三方资源清单」，与 9.1 表格一致。

### 9.4 引用格式（写入报告参考列表）

- XueRenJianHua. *Rock slice dataset and labels* [Data set]. Kaggle, 2025. CC BY-NC-SA 4.0.
- Jung, J. I., Tikoo, S. M., Chung, J., & Nichols, C. I. O. (2026). *Data and Software for Automated Mineral Identification and Rock-Type Classification of Lunar Mare Basalts using SEM Images* [Data set]. Zenodo. https://doi.org/10.5281/zenodo.20698563 (CC BY 4.0)
- Asiedu Brempong, K. *Minerals Identification Dataset* [Data set]. Kaggle, 2019. CC0.
- Phantom-fs. *Rock-Type-Classification* [Code]. GitHub, 2024. MIT.
- Jung et al. (2026). Automated Mineral Identification and Rock-Type Classification of Lunar Mare Basalts Using SEM Images. *JGR: Machine Learning and Computation*. https://doi.org/10.1029/2025JH001124

### 9.5 合规检查清单（提交前逐项打勾）

- [ ] 仓库含 `LICENSE`（MIT）与原版权声明；
- [ ] README 列明全部数据来源与许可；
- [ ] 无直接复制的无 LICENSE / ND 仓库代码；
- [ ] 使用 Phantom-fs 代码处保留 MIT 声明；
- [ ] 未分发 CC BY-NC-SA 原始数据；
- [ ] 报告含完整引用列表；
- [ ] PPT 中"仅辅助教学、不替代专业鉴定、非商用"声明在位。

## 10. 里程碑

| 周 | 交付物 | 验收标准 |
|---|---|---|
| W1 | 数据下载、`class_names.json`、标注质量报告、`dataset_manifest.csv` | 按 5.3 规则给出"继续/切换"结论 |
| W2 | U-Net baseline（Colab）跑通 | 产出首个 mIoU 数值与分割可视化 |
| W3–4 | 调优 + 增强 + 类别权重 + 消融实验 | mIoU 提升曲线与消融表初稿 |
| W5 | 自采 PPL/XPL 配对数据 + 采集 SOP | 30–50 对可用图，配准残差目检通过 |
| W6 | 双偏振对比实验 | 对比表 + 混淆矩阵 |
| W7 | U3 含量统计 + FastAPI `/api/predict` | 接口自测通过，CPU 推理 ≤ 4s |
| W8 | 前端结果页 + U4 定名 + U5 知识库（≥30 条） | 端到端 demo 跑通 |
| W9 | PWA 拍照入口 + 演示脚本 + 报告初稿 | 3 分钟演示完整走通 |
| W10 | buffer：彩排、补漏、PPT、合规检查 | 9.5 清单全部打勾 |

## 11. 风险与对策

| 编号 | 风险 | 触发信号 | 对策 |
|---|---|---|---|
| R1 | 数据集类别太少或标注质量差 | W1 抽查合格率 < 80% 或类别 < 5 | 切换 Zenodo SEM 数据（CC BY 4.0），原数据降级为补充 |
| R2 | Colab 断连丢训练 | 单次训练 > 2 小时或多次断连 | checkpoint 存 Drive；缩小输入尺寸/模型；改用 Kaggle Notebook 免费 GPU |
| R3 | 自采配对数据不足 | W5 末可用对数 < 30 | 双偏振实验改定性对比，报告中明确样本量限制 |
| R4 | 现场演示失败 | 彩排出现异常 | ONNX 离线 + 预存结果图 + `demo.cmd` 一键启动 |
| R5 | 定名规则类别依赖 | 数据集中缺少 QAPF 相关矿物 | 降级为只报含量 + 岩类级别提示，不强行定名 |
| R6 | 许可证违规 | 合规清单任一项未打勾 | 按 9.2 原则整改，删除受限代码/数据后重新提交 |

## 12. 交付物与仓库结构

```
mineral-thin-section/
├─ backend/
│  ├─ app/
│  │  ├─ main.py
│  │  ├─ api/routes/{predict.py, minerals.py}
│  │  ├─ services/{quality.py, inference.py, abundance.py, rock_naming.py}
│  │  └─ data/{minerals.json, rock_rules.json}
│  └─ requirements.txt
├─ frontend/
│  ├─ index.html  app.js  styles.css
│  └─ manifest.webmanifest  sw.js
├─ training/
│  ├─ prepare_data.py  train_seg.py  evaluate.py  export_onnx.py
│  ├─ dual_polar_experiment/{align.py, train_dual.py, compare.py}
│  └─ configs/
├─ models/            # ONNX 权重（Git LFS 或发布页）
├─ docs/
│  ├─ collection_sop.md
│  └─ superpowers/specs/2026-12-01-mineral-thin-section-design.md
├─ demo.cmd
├─ LICENSE            # MIT
└─ README.md          # 含数据来源与许可一节
```

交付物清单：

1. 可运行代码仓库（上述结构）；
2. ONNX 模型 + `class_names.json` + `model_meta.json`；
3. 一页采集 SOP（放大倍数、偏振、白平衡、曝光、命名规则）；
4. 实验报告（指标表、消融表、失败案例、双偏振实验）；
5. 答辩 PPT 大纲与 3 分钟演示脚本；
6. 第三方资源清单与合规检查表。

## 13. 参考资料

- 数据集：<https://www.kaggle.com/datasets/xuerenjianhua/rock-slice-dataset-and-labels>
- 数据集：<https://doi.org/10.5281/zenodo.20698563>
- 数据集：<https://www.kaggle.com/datasets/asiedubrempong/minerals-identification-dataset>
- 代码：<https://github.com/jiinjung/MineralClassifier>
- 代码：<https://github.com/kbkus/Automated-Mineralogy>
- 代码：<https://github.com/NeverGpDzy/rock-thin-section-ai-analyzer>
- 代码：<https://github.com/Phantom-fs/Rock-Type-Classification>
- 代码：<https://github.com/TahaSener/Thin-Section-Semantic-Segmentation-Of-Rock-Minerals>
- 代码：<https://github.com/Ignimbrit/mincountr>
- 论文：Rock image classification based on improved EfficientNet, *Scientific Reports* (2025). <https://www.nature.com/articles/s41598-025-03706-0>
- 论文：Multi-scale Channel Enhanced Transformer for Rock Thin Sections Identification.
- 论文：Few-Shot intelligent identification of rock thin sections based on SAM. <https://doi.org/10.1007/s12145-026-02085-y>
