# Kaggle 薄片数据集下载与核对清单

目标数据集：[Rock slice dataset and labels](https://www.kaggle.com/datasets/xuerenjianhua/rock-slice-dataset-and-labels)

- 大小约 176MB，含岩石薄片图像与**语义分割标注**；
- 许可证 **CC BY-NC-SA 4.0**：仅非商用，需署名，派生数据同许可；
- 本仓库的 `.gitignore` 已忽略 `data/` 与 `*.zip`，**原始数据不要提交到 GitHub**。

选一种下载方式即可：方式 A 适合第一次用 Kaggle，方式 B 适合后续重复下载。

---

## 方式 A：网页下载（推荐首次使用）

1. 浏览器打开上面的数据集页面，登录 Kaggle 账号（没有就注册）。
2. 点页面右上角 **Download** 按钮，得到 `archive.zip`（约 176MB）。
   - 下载中断就先重试；不要从第三方镜像下载，避免文件被替换或许可不清。
3. 在项目根目录创建数据目录：`data\raw\`。
4. 把 zip 解压到 `data\raw\`。
   - **注意嵌套目录**：Windows 解压常出现 `data\raw\rock-slice-dataset-and-labels\...` 这种多一层的情况，先看清实际层级，不要急着改名。
5. 执行下面的「下载后核对」。

## 方式 B：Kaggle CLI

1. 在项目 venv 里安装 CLI：

   ```bash
   .venv\Scripts\python.exe -m pip install kaggle
   ```

2. 生成 API Token：Kaggle 网页 → 右上头像 → **Settings** → **API** → **Create New Token**，会下载 `kaggle.json`。
3. 把 `kaggle.json` 放到 `C:\Users\32256\.kaggle\kaggle.json`。
   - **不要把 `kaggle.json` 复制进项目目录，也不要截图发人**，里面有账号密钥。
4. 下载并自动解压：

   ```bash
   .venv\Scripts\python.exe -m kaggle datasets download -d xuerenjianhua/rock-slice-dataset-and-labels -p data\raw --unzip
   ```

5. 如果提示代理或超时，先确认浏览器能正常打开 Kaggle；仍失败就改用方式 A。

---

## 下载后核对（编号执行）

1. 查看顶层结构：

   ```bash
   ls data/raw
   ```

   记录实际出现的文件夹名（例如 `images/`、`masks/`、`train/`、`labels/` 等）。

2. 统计文件数量：

   ```bash
   find data/raw -type f | wc -l
   ```

   PowerShell 等价命令：

   ```powershell
   (Get-ChildItem data\raw -Recurse -File).Count
   ```

3. 看 2 个样本文件名（图片与对应标注各一个），确认命名是否成对：

   ```bash
   find data/raw -type f | head -5
   ```

4. 检查图像与标注是否**同名配对**（例如 `xxx.png` 与 `xxx_mask.png`），并记录配对规则。

5. 随机抽 2–3 对，在图片查看器里确认：
   - 尺寸一致；
   - 标注与图像内容对得上（颗粒边界大体吻合）；
   - 标注是单通道索引图（不是彩色预览图）。

6. 记录标注里的**标签取值**（例如 0/1/2/3），并确认是否有单独的类别名文件（`class_names.json`、`classes.txt`、README 等）。

7. 记录下载信息，写入 `data/raw/README-dataset.md`（该文件也不入库）：

   ```text
   数据集：Rock slice dataset and labels
   来源：https://www.kaggle.com/datasets/xuerenjianhua/rock-slice-dataset-and-labels
   下载日期：YYYY-MM-DD
   许可证：CC BY-NC-SA 4.0（仅非商用，需署名）
   文件数量：
   目录结构：
   配对规则：
   标签取值：
   ```

8. 可选：记录 zip 校验值，便于之后确认文件完整：

   ```powershell
   certutil -hashfile data\raw\archive.zip SHA256
   ```

## 核对完成后请回传这些信息

发给我以下五项（**不需要发数据本身**）：

1. `data/raw` 下的完整目录树（两层即可）；
2. 图片总数、标注总数；
3. 任意 2 组「图片 + 标注」文件名；
4. 标注中的标签取值（以及类别名文件的位置）；
5. 下载是否顺利、有没有嵌套目录。

我会据此适配 `training/prepare_data.py` 的扫描与 `slide_id` 提取逻辑，然后产出 `models/class_names.json`。

## 常见问题

| 现象 | 处理 |
|---|---|
| 下载速度极慢或中断 | 先确认浏览器能访问 Kaggle；用网页下载支持断点续传，CLI 可重试 |
| 解压后多一层目录 | 记录真实层级，不要盲目改目录；回传给我适配 |
| 没有 `masks/` 目录，标注在别处 | 正常，说明标注组织方式不同；记录位置即可 |
| 标注是彩色图而不是索引图 | 需要转换，先回传一张样图信息，我提供转换脚本 |
| 找不到类别名 | 用标注取值数量推断类别数，W1 再人工核对语义 |

## 备选数据（仅当 Kaggle 不可用时）

[Zenodo 10.5281/zenodo.20698563](https://doi.org/10.5281/zenodo.20698563)：SEM 图像 + 标注 + 代码，约 975MB，**CC BY 4.0 可商用需署名**。注意它是 SEM 月海玄武岩数据，不是偏光薄片；按设计文档的决策规则，仅在主数据不可用时作为替代，并在报告中说明差异。
