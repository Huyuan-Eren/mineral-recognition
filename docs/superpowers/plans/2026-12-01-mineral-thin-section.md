# 岩石薄片分割与岩石定名系统 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 交付一个可现场演示的岩石薄片分析系统：上传薄片图 → 矿物语义分割 → 含量统计 → 岩石定名 → 知识卡片，并附双偏振对比实验。

**Architecture:** 后端 FastAPI 组合若干纯函数组件（质检、分割推理、含量统计、定名规则、知识库），前端为无构建依赖的原生 HTML/JS/PWA；训练与双偏振实验是独立的离线脚本，模型导出为 ONNX 供 CPU 推理。

**Tech Stack:** Python 3.10+、FastAPI、ONNX Runtime、OpenCV、NumPy、PyTorch、segmentation-models-pytorch、Albumentations、pytest。

**Spec:** `docs/superpowers/specs/2026-12-01-mineral-thin-section-design.md`

## Global Constraints

- Python 版本 3.10 及以上；后端依赖写入 `backend/requirements.txt`，训练依赖写入 `training/requirements.txt`。
- 分割模型固定 512×512 输入；ONNX opset 17；输入张量名 `input`，输出名 `logits`。
- 单张 512×512 图像 CPU 推理 ≤ 4 秒。
- 数据集类别唯一真源为 `models/class_names.json`（W1 产出），代码不得硬编码类别列表。
- 不提交原始数据与模型权重（`.gitignore` 已覆盖 `data/`、`*.pt`、`*.pth`、`runtime/`）。
- `demo.cmd` 必须为纯 ASCII，禁止中文。
- 数据许可：薄片数据 CC BY-NC-SA 4.0（非商用、署名），Zenodo 数据 CC BY 4.0，手标本数据 CC0；不随仓库分发受限数据。
- 输出仅供教学辅助，不替代专业岩矿鉴定。

---

## File Structure

```
backend/
  __init__.py
  requirements.txt
  app/
    __init__.py
    main.py                 # FastAPI 应用、静态挂载、启动加载
    config.py               # 路径与目录常量
    domain.py               # 数据类：QualityReport/SegmentationResult/RockVerdict/MineralCard
    schemas.py              # API 请求模型
    api/
      __init__.py
      routes.py             # /api/* 路由
    services/
      __init__.py
      abundance.py          # 含量统计（纯函数）
      quality.py            # 图像质检（纯函数）
      inference.py          # 预处理/后处理 + Segmenter
      rock_naming.py        # 定名规则
      minerals.py           # 知识库加载
      overlay.py            # 分割叠加图渲染
    data/
      minerals.json         # 知识库
      rock_rules.json       # 定名规则
frontend/
  index.html
  app.js
  styles.css
  manifest.webmanifest
  sw.js
training/
  __init__.py
  prepare_data.py           # 按薄片划分 + manifest
  dataset.py                # PyTorch Dataset
  evaluate.py               # 混淆矩阵与 mIoU
  train_seg.py              # 训练入口（Colab 手动运行）
  export_onnx.py            # 导出 ONNX
  check_onnx.py             # ONNX 与 PyTorch 一致性校验
  dual_polar_experiment/
    __init__.py
    align.py                # PPL/XPL 配准
    compare.py              # macro-F1 与混淆矩阵对比
tests/
  test_health.py
  test_abundance.py
  test_minerals.py
  test_rock_naming.py
  test_quality.py
  test_inference.py
  test_overlay.py
  test_api.py
  test_prepare_data.py
  test_dataset.py
  test_metrics.py
  test_align.py
  test_compare.py
  test_knowledge_base.py
demo.cmd
```

---

### Task 1: 项目骨架与健康检查

**Files:**
- Create: `backend/__init__.py`（空文件）
- Create: `backend/app/__init__.py`（空文件）
- Create: `backend/requirements.txt`
- Create: `backend/app/main.py`
- Create: `pytest.ini`
- Test: `tests/test_health.py`

**Interfaces:**
- Consumes: 无
- Produces: `backend.app.main.app`（FastAPI 实例）；`GET /health` 返回 `{"status": "ok", "model_loaded": bool}`

- [ ] **Step 1: 写依赖与测试配置**

`backend/requirements.txt`:

```text
fastapi>=0.110
uvicorn[standard]>=0.29
pydantic>=2.6
numpy>=1.26
opencv-python-headless>=4.9
Pillow>=10.2
onnxruntime>=1.17
python-multipart>=0.0.9
httpx>=0.27
pytest>=8.0
```

`pytest.ini`:

```ini
[pytest]
pythonpath = .
testpaths = tests
```

- [ ] **Step 2: 写失败的测试**

`tests/test_health.py`:

```python
from fastapi.testclient import TestClient

from backend.app.main import app


def test_health_returns_ok():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert isinstance(payload["model_loaded"], bool)
```

- [ ] **Step 3: 运行测试确认失败**

Run: `pip install -r backend/requirements.txt && pytest tests/test_health.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'backend.app.main'`

- [ ] **Step 4: 最小实现**

`backend/app/main.py`:

```python
from fastapi import FastAPI

app = FastAPI(title="Mineral Thin Section API")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": getattr(app.state, "segmenter", None) is not None,
    }
```

创建空文件 `backend/__init__.py` 与 `backend/app/__init__.py`。

- [ ] **Step 5: 运行测试确认通过**

Run: `pytest tests/test_health.py -v`
Expected: PASS（1 passed）

- [ ] **Step 6: 提交**

```bash
git add backend/__init__.py backend/app/__init__.py backend/app/main.py backend/requirements.txt pytest.ini tests/test_health.py
git commit -m "feat(backend): 项目骨架与健康检查接口"
```

---

### Task 2: 含量统计（纯函数）

**Files:**
- Create: `backend/app/domain.py`
- Create: `backend/app/services/__init__.py`（空文件）
- Create: `backend/app/services/abundance.py`
- Test: `tests/test_abundance.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `backend.app.domain.QualityReport(ok: bool, warnings: list[str])`
  - `backend.app.domain.SegmentationResult(mask: np.ndarray, class_names: list[str])`
  - `backend.app.domain.RockVerdict(name: str, confidence: float, rule_trace: list[str])`
  - `backend.app.domain.MineralCard(key, name_zh, name_en, formula, hardness, cleavage, luster, optical, occurrence)`（字段均为 `str`）
  - `compute_abundance(mask: np.ndarray, class_names: list[str]) -> dict[str, float]`，各类占比之和为 1（全背景时为 0），标签越界抛 `ValueError`

- [ ] **Step 1: 写失败的测试**

`tests/test_abundance.py`:

```python
import numpy as np
import pytest

from backend.app.services.abundance import compute_abundance


def test_abundance_ratios_sum_to_one():
    mask = np.array([[0, 1], [1, 1]], dtype=np.int32)
    result = compute_abundance(mask, ["quartz", "feldspar"])
    assert result["quartz"] == pytest.approx(0.25)
    assert result["feldspar"] == pytest.approx(0.75)


def test_empty_mask_returns_zero_ratios():
    result = compute_abundance(np.zeros((0, 0), dtype=np.int32), ["a", "b"])
    assert result == {"a": 0.0, "b": 0.0}


def test_label_out_of_range_raises():
    with pytest.raises(ValueError):
        compute_abundance(np.array([[2]], dtype=np.int32), ["a", "b"])
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_abundance.py -v`
Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现**

`backend/app/domain.py`:

```python
from dataclasses import dataclass, field

import numpy as np


@dataclass
class QualityReport:
    ok: bool
    warnings: list[str] = field(default_factory=list)


@dataclass
class SegmentationResult:
    mask: np.ndarray
    class_names: list[str]


@dataclass
class RockVerdict:
    name: str
    confidence: float
    rule_trace: list[str]


@dataclass
class MineralCard:
    key: str
    name_zh: str
    name_en: str
    formula: str
    hardness: str
    cleavage: str
    luster: str
    optical: str
    occurrence: str
```

`backend/app/services/abundance.py`:

```python
import numpy as np


def compute_abundance(mask: np.ndarray, class_names: list[str]) -> dict[str, float]:
    if mask.size == 0:
        return {name: 0.0 for name in class_names}
    if mask.max() >= len(class_names) or mask.min() < 0:
        raise ValueError("mask 中的类别标签超出 class_names 范围")
    counts = np.bincount(mask.reshape(-1), minlength=len(class_names))
    total = int(counts.sum())
    return {
        name: float(counts[index]) / total for index, name in enumerate(class_names)
    }
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_abundance.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add backend/app/domain.py backend/app/services/__init__.py backend/app/services/abundance.py tests/test_abundance.py
git commit -m "feat(backend): 矿物含量统计纯函数"
```

---

### Task 3: 知识库与岩石定名规则

**Files:**
- Create: `backend/app/data/minerals.json`
- Create: `backend/app/data/rock_rules.json`
- Create: `backend/app/services/minerals.py`
- Create: `backend/app/services/rock_naming.py`
- Test: `tests/test_minerals.py`
- Test: `tests/test_rock_naming.py`

**Interfaces:**
- Consumes: `backend.app.domain.MineralCard`、`RockVerdict`
- Produces:
  - `MineralBook(path)`；`book.get(key) -> MineralCard`（缺失抛 `KeyError`）；`book.maybe_get(key) -> MineralCard | None`；`book.all() -> list[MineralCard]`
  - `load_rules(path) -> dict`
  - `classify_rock(ratios: dict[str, float], rules: dict) -> RockVerdict`
  - 数据文件默认路径常量：`DEFAULT_MINERALS_PATH`、`DEFAULT_RULES_PATH`（位于 `backend/app/data/`）

- [ ] **Step 1: 写失败的测试**

`tests/test_minerals.py`:

```python
import json

import pytest

from backend.app.services.minerals import DEFAULT_MINERALS_PATH, MineralBook


def test_get_known_mineral():
    book = MineralBook(DEFAULT_MINERALS_PATH)
    card = book.get("quartz")
    assert card.name_zh == "石英"
    assert book.maybe_get("not_exist") is None


def test_book_entries_have_all_fields():
    book = MineralBook(DEFAULT_MINERALS_PATH)
    assert len(book.all()) >= 10
    for card in book.all():
        assert card.formula
        assert card.hardness


def test_invalid_entry_raises(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps([{"key": "x"}]), encoding="utf-8")
    with pytest.raises(ValueError):
        MineralBook(path)
```

`tests/test_rock_naming.py`:

```python
from backend.app.services.rock_naming import classify_rock

RULES = {
    "fallback_name": "仅矿物含量（未达定名条件）",
    "rules": [
        {"name": "石英岩（推测）", "conditions": [{"mineral": "quartz", "min": 0.5}]},
        {
            "name": "长石石英砂岩（推测）",
            "conditions": [
                {"mineral": "quartz", "min": 0.4},
                {"mineral": "feldspar", "min": 0.1, "max": 0.5},
            ],
        },
    ],
}


def test_first_matching_rule_wins():
    verdict = classify_rock({"quartz": 0.8, "feldspar": 0.2}, RULES)
    assert verdict.name == "石英岩（推测）"
    assert verdict.confidence == 0.8
    assert verdict.rule_trace == ["quartz=0.80 >= 0.50"]


def test_second_rule_when_first_fails():
    verdict = classify_rock({"quartz": 0.45, "feldspar": 0.3}, RULES)
    assert verdict.name == "长石石英砂岩（推测）"
    assert verdict.confidence == 0.75


def test_fallback_when_nothing_matches():
    verdict = classify_rock({"calcite": 0.9}, RULES)
    assert verdict.name == "仅矿物含量（未达定名条件）"
    assert verdict.confidence == 0.0
    assert verdict.rule_trace == []
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_minerals.py tests/test_rock_naming.py -v`
Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现**

`backend/app/services/minerals.py`:

```python
import json
from pathlib import Path

from backend.app.domain import MineralCard

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DEFAULT_MINERALS_PATH = DATA_DIR / "minerals.json"

REQUIRED_FIELDS = [
    "key",
    "name_zh",
    "name_en",
    "formula",
    "hardness",
    "cleavage",
    "luster",
    "optical",
    "occurrence",
]


class MineralBook:
    def __init__(self, path: Path | str):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        for item in raw:
            missing = [name for name in REQUIRED_FIELDS if not item.get(name)]
            if missing:
                raise ValueError(f"矿物条目 {item.get('key', '?')} 缺少字段: {missing}")
        self._items = {item["key"]: MineralCard(**item) for item in raw}

    def get(self, key: str) -> MineralCard:
        return self._items[key]

    def maybe_get(self, key: str) -> MineralCard | None:
        return self._items.get(key)

    def all(self) -> list[MineralCard]:
        return list(self._items.values())
```

`backend/app/services/rock_naming.py`:

```python
import json
from pathlib import Path

from backend.app.domain import RockVerdict

DEFAULT_RULES_PATH = Path(__file__).resolve().parents[1] / "data" / "rock_rules.json"


def load_rules(path: Path | str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _check_condition(mineral: str, value: float, condition: dict) -> str | None:
    if "min" in condition and value < condition["min"]:
        return None
    if "max" in condition and value > condition["max"]:
        return None
    parts = [f"{mineral}={value:.2f}"]
    if "min" in condition:
        parts.append(f">= {condition['min']:.2f}")
    if "max" in condition:
        parts.append(f"<= {condition['max']:.2f}")
    return " ".join(parts)


def classify_rock(ratios: dict[str, float], rules: dict) -> RockVerdict:
    for rule in rules["rules"]:
        trace: list[str] = []
        for condition in rule["conditions"]:
            value = float(ratios.get(condition["mineral"], 0.0))
            text = _check_condition(condition["mineral"], value, condition)
            if text is None:
                trace = []
                break
            trace.append(text)
        if trace:
            support = min(
                1.0,
                sum(float(ratios.get(c["mineral"], 0.0)) for c in rule["conditions"]),
            )
            return RockVerdict(rule["name"], round(support, 4), trace)
    return RockVerdict(rules["fallback_name"], 0.0, [])
```

`backend/app/data/rock_rules.json`:

```json
{
  "fallback_name": "仅矿物含量（未达定名条件）",
  "rules": [
    {"name": "石灰岩（推测）", "conditions": [{"mineral": "calcite", "min": 0.5}]},
    {"name": "白云岩（推测）", "conditions": [{"mineral": "dolomite", "min": 0.5}]},
    {"name": "石英岩（推测）", "conditions": [{"mineral": "quartz", "min": 0.6}]},
    {
      "name": "长石石英砂岩（推测）",
      "conditions": [
        {"mineral": "quartz", "min": 0.4},
        {"mineral": "feldspar", "min": 0.1, "max": 0.5}
      ]
    }
  ]
}
```

`backend/app/data/minerals.json`（10 条种子条目；W1 拿到 `class_names.json` 后由 Task 13 补到 30 条）：

```json
[
  {"key": "quartz", "name_zh": "石英", "name_en": "Quartz", "formula": "SiO2", "hardness": "7", "cleavage": "无解理，贝壳状断口", "luster": "玻璃光泽", "optical": "单偏光无色，正低突起，一级灰白干涉色", "occurrence": "酸性岩浆岩、砂岩、石英岩"},
  {"key": "feldspar", "name_zh": "长石", "name_en": "Feldspar", "formula": "(K,Na,Ca)AlSi3O8", "hardness": "6-6.5", "cleavage": "两组完全解理", "luster": "玻璃光泽", "optical": "单偏光无色，负低突起，聚片双晶常见", "occurrence": "岩浆岩、长石砂岩"},
  {"key": "plagioclase", "name_zh": "斜长石", "name_en": "Plagioclase", "formula": "(Na,Ca)AlSi3O8", "hardness": "6-6.5", "cleavage": "两组完全解理", "luster": "玻璃光泽", "optical": "聚片双晶，斜消光", "occurrence": "基性岩浆岩、变质岩"},
  {"key": "muscovite", "name_zh": "白云母", "name_en": "Muscovite", "formula": "KAl2(AlSi3O10)(OH)2", "hardness": "2.5-3", "cleavage": "一组极完全解理", "luster": "珍珠光泽或丝绢光泽", "optical": "单偏光无色，正中突起，平行消光", "occurrence": "花岗岩、片岩、千枚岩"},
  {"key": "biotite", "name_zh": "黑云母", "name_en": "Biotite", "formula": "K(Mg,Fe)3AlSi3O10(OH)2", "hardness": "2.5-3", "cleavage": "一组极完全解理", "luster": "玻璃光泽至珍珠光泽", "optical": "单偏光深褐色多色性显著，平行消光", "occurrence": "花岗岩、片岩、片麻岩"},
  {"key": "calcite", "name_zh": "方解石", "name_en": "Calcite", "formula": "CaCO3", "hardness": "3", "cleavage": "三组完全解理", "luster": "玻璃光泽", "optical": "高级白干涉色，闪突起明显，聚片双晶", "occurrence": "石灰岩、大理岩、方解石脉"},
  {"key": "dolomite", "name_zh": "白云石", "name_en": "Dolomite", "formula": "CaMg(CO3)2", "hardness": "3.5-4", "cleavage": "三组完全解理", "luster": "玻璃光泽", "optical": "高级白干涉色，双晶常见，菱形解理", "occurrence": "白云岩、白云质灰岩"},
  {"key": "pyroxene", "name_zh": "辉石", "name_en": "Pyroxene", "formula": "(Ca,Mg,Fe)2Si2O6", "hardness": "5-6", "cleavage": "两组近正交解理", "luster": "玻璃光泽", "optical": "单偏光淡绿色，正高突起，斜消光", "occurrence": "基性岩浆岩、变质岩"},
  {"key": "amphibole", "name_zh": "角闪石", "name_en": "Amphibole", "formula": "Ca2(Mg,Fe)5Si8O22(OH)2", "hardness": "5-6", "cleavage": "两组约 124° 解理", "luster": "玻璃光泽", "optical": "绿色多色性，正高突起，斜消光", "occurrence": "闪长岩、角闪岩、片麻岩"},
  {"key": "olivine", "name_zh": "橄榄石", "name_en": "Olivine", "formula": "(Mg,Fe)2SiO4", "hardness": "6.5-7", "cleavage": "解理差，贝壳状断口", "luster": "玻璃光泽", "optical": "单偏光黄绿色，正高突起，糙面显著", "occurrence": "橄榄岩、玄武岩"}
]
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_minerals.py tests/test_rock_naming.py -v`
Expected: PASS（6 passed）

- [ ] **Step 5: 提交**

```bash
git add backend/app/services/minerals.py backend/app/services/rock_naming.py backend/app/data/minerals.json backend/app/data/rock_rules.json tests/test_minerals.py tests/test_rock_naming.py
git commit -m "feat(backend): 矿物知识库与岩石定名规则引擎"
```

---

### Task 4: 图像质检

**Files:**
- Create: `backend/app/services/quality.py`
- Test: `tests/test_quality.py`

**Interfaces:**
- Consumes: `backend.app.domain.QualityReport`
- Produces: `check_quality(image_bgr: np.ndarray, min_side=256, blur_threshold=60.0) -> QualityReport`；无警告时 `ok=True`

- [ ] **Step 1: 写失败的测试**

`tests/test_quality.py`:

```python
import cv2
import numpy as np

from backend.app.services.quality import check_quality


def test_sharp_image_passes():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)
    report = check_quality(image)
    assert report.ok is True
    assert report.warnings == []


def test_uniform_image_reports_blur():
    image = np.full((300, 300, 3), 128, dtype=np.uint8)
    report = check_quality(image)
    assert report.ok is False
    assert any("模糊" in warning for warning in report.warnings)


def test_small_image_reports_size():
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    report = check_quality(image)
    assert any("过小" in warning for warning in report.warnings)


def test_overexposed_image_reports_brightness():
    image = np.full((300, 300, 3), 255, dtype=np.uint8)
    report = check_quality(image)
    assert any("过曝" in warning for warning in report.warnings)
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_quality.py -v`
Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现**

`backend/app/services/quality.py`:

```python
import cv2
import numpy as np

from backend.app.domain import QualityReport


def check_quality(
    image_bgr: np.ndarray,
    min_side: int = 256,
    blur_threshold: float = 60.0,
    dark_level: int = 5,
    bright_level: int = 250,
    extreme_ratio: float = 0.9,
) -> QualityReport:
    warnings: list[str] = []
    height, width = image_bgr.shape[:2]
    if min(height, width) < min_side:
        warnings.append(f"图像过小：{width}x{height}，建议至少 {min_side}px")

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if cv2.Laplacian(gray, cv2.CV_64F).var() < blur_threshold:
        warnings.append("图像模糊：请重新对焦")

    if float((gray <= dark_level).mean()) > extreme_ratio:
        warnings.append("大面积欠曝：请调整照明")
    if float((gray >= bright_level).mean()) > extreme_ratio:
        warnings.append("大面积过曝：请降低照明")
    return QualityReport(ok=not warnings, warnings=warnings)
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_quality.py -v`
Expected: PASS（4 passed）

- [ ] **Step 5: 提交**

```bash
git add backend/app/services/quality.py tests/test_quality.py
git commit -m "feat(backend): 图像质检启发式检查"
```

---

### Task 5: 分割推理封装与前后处理

**Files:**
- Create: `backend/app/services/inference.py`
- Test: `tests/test_inference.py`

**Interfaces:**
- Consumes: `backend.app.domain.SegmentationResult`
- Produces:
  - `preprocess(image_bgr, size=512) -> np.ndarray`，形状 `(1,3,size,size)`，float32，RGB + ImageNet 归一化
  - `postprocess(logits: np.ndarray, class_names: list[str]) -> np.ndarray`，logits `(1,C,H,W)` → mask `(H,W)` int32
  - `Segmenter(session, class_names, size=512)`；`Segmenter.from_path(model_path, class_names_path, size=512)`；`segment(image_bgr) -> SegmentationResult`

- [ ] **Step 1: 写失败的测试**

`tests/test_inference.py`:

```python
import numpy as np
import pytest

from backend.app.services.inference import Segmenter, postprocess, preprocess


def test_preprocess_shape_and_normalization():
    image = np.zeros((50, 40, 3), dtype=np.uint8)
    image[:, :, 2] = 255  # BGR 纯红
    tensor = preprocess(image, size=64)
    assert tensor.shape == (1, 3, 64, 64)
    assert tensor.dtype == np.float32
    assert tensor[0, 0].mean() == pytest.approx((1 - 0.485) / 0.229, abs=1e-4)


def test_postprocess_takes_argmax():
    logits = np.zeros((1, 2, 2, 2), dtype=np.float32)
    logits[0, 1, :, :] = 1.0
    mask = postprocess(logits, ["a", "b"])
    assert mask.dtype == np.int32
    assert mask.tolist() == [[1, 1], [1, 1]]


class StubSession:
    def run(self, _outputs, feeds):
        batch = feeds["input"]
        classes = 2
        return [np.zeros((1, classes, batch.shape[2], batch.shape[3]), dtype=np.float32)]


def test_segmenter_returns_mask_with_shape():
    segmenter = Segmenter(StubSession(), ["quartz", "feldspar"], size=128)
    result = segmenter.segment(np.zeros((100, 80, 3), dtype=np.uint8))
    assert result.mask.shape == (128, 128)
    assert result.class_names == ["quartz", "feldspar"]
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_inference.py -v`
Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现**

`backend/app/services/inference.py`:

```python
import json
from pathlib import Path

import cv2
import numpy as np

from backend.app.domain import SegmentationResult

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(image_bgr: np.ndarray, size: int = 512) -> np.ndarray:
    resized = cv2.resize(image_bgr, (size, size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    normalized = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(normalized, (2, 0, 1))[None].astype(np.float32)


def postprocess(logits: np.ndarray, class_names: list[str]) -> np.ndarray:
    if logits.ndim != 4 or logits.shape[1] != len(class_names):
        raise ValueError("logits 形状与 class_names 不一致")
    return np.argmax(logits, axis=1)[0].astype(np.int32)


class Segmenter:
    def __init__(self, session, class_names: list[str], size: int = 512):
        self.session = session
        self.class_names = list(class_names)
        self.size = size

    @classmethod
    def from_path(cls, model_path, class_names_path, size: int = 512) -> "Segmenter":
        import onnxruntime as ort

        session = ort.InferenceSession(
            str(model_path), providers=["CPUExecutionProvider"]
        )
        class_names = json.loads(Path(class_names_path).read_text(encoding="utf-8"))
        return cls(session, class_names, size)

    def segment(self, image_bgr: np.ndarray) -> SegmentationResult:
        tensor = preprocess(image_bgr, self.size)
        logits = self.session.run(None, {"input": tensor})[0]
        mask = postprocess(logits, self.class_names)
        return SegmentationResult(mask=mask, class_names=self.class_names)
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_inference.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add backend/app/services/inference.py tests/test_inference.py
git commit -m "feat(backend): 分割推理封装与前后处理"
```

---

### Task 6: 叠加图渲染与 API 路由

**Files:**
- Create: `backend/app/config.py`
- Create: `backend/app/services/overlay.py`
- Create: `backend/app/schemas.py`
- Create: `backend/app/api/__init__.py`（空文件）
- Create: `backend/app/api/routes.py`
- Modify: `backend/app/main.py`
- Modify: `.gitignore`（追加 `runtime/`）
- Test: `tests/test_overlay.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: Task 2–5 的全部组件
- Produces:
  - `render_overlay(image_bgr, mask, colors) -> np.ndarray`
  - `GET /api/minerals`、`GET /api/minerals/{key}`、`POST /api/classify-rock`、`POST /api/predict`
  - 应用状态：`app.state.segmenter`、`app.state.book`、`app.state.rules`
  - `/static/results/<id>_overlay.png` 静态访问

- [ ] **Step 1: 写失败的测试**

`tests/test_overlay.py`:

```python
import numpy as np

from backend.app.services.overlay import render_overlay


def test_overlay_blends_selected_color():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    mask = np.ones((10, 10), dtype=np.int32)
    colors = [(0, 0, 0), (255, 0, 0)]
    overlay = render_overlay(image, mask, colors)
    assert overlay.shape == image.shape
    assert overlay.dtype == np.uint8
    assert int(overlay[0, 0, 0]) in (127, 128)  # 蓝色通道混合 50%
```

`tests/test_api.py`:

```python
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.domain import SegmentationResult
from backend.app.main import app
from backend.app.services.minerals import DEFAULT_MINERALS_PATH, MineralBook

RULES = {
    "fallback_name": "仅矿物含量（未达定名条件）",
    "rules": [{"name": "石英岩（推测）", "conditions": [{"mineral": "quartz", "min": 0.5}]}],
}


class StubSegmenter:
    def __init__(self, class_names):
        self.class_names = class_names

    def segment(self, image_bgr):
        mask = np.zeros(image_bgr.shape[:2], dtype=np.int32)
        return SegmentationResult(mask=mask, class_names=self.class_names)


def make_png(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", image)
    assert ok
    return buffer.tobytes()


@pytest.fixture
def client():
    app.state.segmenter = StubSegmenter(["quartz", "feldspar"])
    app.state.book = MineralBook(DEFAULT_MINERALS_PATH)
    app.state.rules = RULES
    return TestClient(app)


def test_predict_success(client):
    rng = np.random.default_rng(1)
    image = rng.integers(0, 256, (300, 300, 3), dtype=np.uint8)
    response = client.post(
        "/api/predict", files={"image": ("a.png", make_png(image), "image/png")}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["quality"]["ok"] is True
    assert data["segments"][0]["class"] == "quartz"
    assert data["segments"][0]["ratio"] == pytest.approx(1.0)
    assert data["rock"]["name"] == "石英岩（推测）"
    assert data["overlay_url"].startswith("/static/results/")


def test_predict_rejects_blurred_image(client):
    image = np.full((300, 300, 3), 128, dtype=np.uint8)
    response = client.post(
        "/api/predict", files={"image": ("a.png", make_png(image), "image/png")}
    )
    data = response.json()
    assert data["quality"]["ok"] is False
    assert data["segments"] == []


def test_minerals_endpoints(client):
    assert client.get("/api/minerals").status_code == 200
    assert client.get("/api/minerals/quartz").json()["name_zh"] == "石英"
    assert client.get("/api/minerals/unknown").status_code == 404


def test_classify_rock_endpoint(client):
    response = client.post("/api/classify-rock", json={"ratios": {"quartz": 0.8}})
    assert response.status_code == 200
    assert response.json()["name"] == "石英岩（推测）"
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_overlay.py tests/test_api.py -v`
Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现**

`.gitignore` 追加一行：

```text
runtime/
```

`backend/app/config.py`:

```python
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNTIME_DIR = PROJECT_ROOT / "runtime"
RESULTS_DIR = Path(os.environ.get("RESULTS_DIR", RUNTIME_DIR / "results"))
MODELS_DIR = Path(os.environ.get("MODELS_DIR", PROJECT_ROOT / "models"))
DATA_DIR = Path(os.environ.get("DATA_DIR", PROJECT_ROOT / "data"))
FRONTEND_DIR = PROJECT_ROOT / "frontend"
```

`backend/app/services/overlay.py`:

```python
import cv2
import numpy as np

PALETTE_BGR = [
    (158, 121, 78),
    (43, 142, 242),
    (232, 79, 78),
    (112, 88, 89),
    (87, 166, 151),
    (84, 174, 234),
    (155, 144, 68),
    (84, 53, 253),
    (60, 157, 252),
    (238, 124, 88),
    (0, 0, 0),
]


def render_overlay(
    image_bgr: np.ndarray, mask: np.ndarray, colors: list[tuple[int, int, int]]
) -> np.ndarray:
    if mask.shape[:2] != image_bgr.shape[:2]:
        raise ValueError("mask 与图像尺寸不一致")
    canvas = image_bgr.copy()
    for index, color in enumerate(colors):
        canvas[mask == index] = color
    return cv2.addWeighted(image_bgr, 0.5, canvas, 0.5, 0)
```

`backend/app/schemas.py`:

```python
from pydantic import BaseModel


class RatiosRequest(BaseModel):
    ratios: dict[str, float]
```

`backend/app/api/routes.py`:

```python
import uuid
from dataclasses import asdict

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request, UploadFile

from backend.app.config import RESULTS_DIR
from backend.app.schemas import RatiosRequest
from backend.app.services.abundance import compute_abundance
from backend.app.services.overlay import PALETTE_BGR, render_overlay
from backend.app.services.quality import check_quality
from backend.app.services.rock_naming import classify_rock

router = APIRouter()


def _bgr_to_hex(color: tuple[int, int, int]) -> str:
    return "#%02X%02X%02X" % (color[2], color[1], color[0])


@router.post("/api/predict")
async def predict(request: Request, image: UploadFile) -> dict:
    raw = await image.read()
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="无法解码图像")

    report = check_quality(img)
    if not report.ok:
        return {
            "quality": {"ok": False, "warnings": report.warnings},
            "segments": [],
            "rock": None,
            "minerals": [],
            "overlay_url": None,
        }

    result = request.app.state.segmenter.segment(img)
    mask = cv2.resize(
        result.mask,
        (img.shape[1], img.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    ratios = compute_abundance(mask, result.class_names)
    verdict = classify_rock(ratios, request.app.state.rules)

    segments = []
    minerals = []
    for index, name in enumerate(result.class_names):
        color = PALETTE_BGR[index % len(PALETTE_BGR)]
        segments.append(
            {
                "class": name,
                "ratio": round(float(ratios.get(name, 0.0)), 4),
                "color": _bgr_to_hex(color),
            }
        )
        card = request.app.state.book.maybe_get(name)
        if card is not None and ratios.get(name, 0.0) > 0:
            minerals.append(asdict(card))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    file_id = uuid.uuid4().hex
    filename = f"{file_id}_overlay.png"
    cv2.imwrite(
        str(RESULTS_DIR / filename),
        render_overlay(img, mask, PALETTE_BGR),
    )

    return {
        "quality": {"ok": True, "warnings": []},
        "segments": segments,
        "rock": {
            "name": verdict.name,
            "confidence": verdict.confidence,
            "rule_trace": verdict.rule_trace,
        },
        "minerals": minerals,
        "overlay_url": f"/static/results/{filename}",
    }


@router.post("/api/classify-rock")
def classify_rock_endpoint(request: Request, payload: RatiosRequest) -> dict:
    verdict = classify_rock(payload.ratios, request.app.state.rules)
    return {
        "name": verdict.name,
        "confidence": verdict.confidence,
        "rule_trace": verdict.rule_trace,
    }


@router.get("/api/minerals")
def list_minerals(request: Request) -> list[dict]:
    return [asdict(card) for card in request.app.state.book.all()]


@router.get("/api/minerals/{key}")
def get_mineral(request: Request, key: str) -> dict:
    card = request.app.state.book.maybe_get(key)
    if card is None:
        raise HTTPException(status_code=404, detail="未找到该矿物")
    return asdict(card)
```

`backend/app/main.py` 改为：

```python
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from backend.app.api.routes import router
from backend.app.config import FRONTEND_DIR, MODELS_DIR, RUNTIME_DIR
from backend.app.services.inference import Segmenter
from backend.app.services.minerals import DEFAULT_MINERALS_PATH, MineralBook
from backend.app.services.rock_naming import DEFAULT_RULES_PATH, load_rules

app = FastAPI(title="Mineral Thin Section API")
app.include_router(router)
app.state.book = MineralBook(DEFAULT_MINERALS_PATH)
app.state.rules = load_rules(DEFAULT_RULES_PATH)

MODEL_PATH = MODELS_DIR / "model.onnx"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"
if MODEL_PATH.exists() and CLASS_NAMES_PATH.exists():
    app.state.segmenter = Segmenter.from_path(MODEL_PATH, CLASS_NAMES_PATH)

RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(RUNTIME_DIR)), name="static")


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "model_loaded": getattr(app.state, "segmenter", None) is not None,
    }
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_overlay.py tests/test_api.py -v`
Expected: PASS（6 passed）

- [ ] **Step 5: 提交**

```bash
git add backend/app/config.py backend/app/services/overlay.py backend/app/schemas.py backend/app/api backend/app/main.py .gitignore tests/test_overlay.py tests/test_api.py
git commit -m "feat(backend): 叠加图渲染与预测/知识库/定名 API"
```

---

### Task 7: 前端页面与 PWA

**Files:**
- Create: `frontend/index.html`
- Create: `frontend/app.js`
- Create: `frontend/styles.css`
- Create: `frontend/manifest.webmanifest`
- Create: `frontend/sw.js`
- Modify: `backend/app/main.py`（末尾挂载前端静态目录）

**Interfaces:**
- Consumes: Task 6 的 `/api/predict`、`/api/minerals/{key}`
- Produces: 可浏览的结果页与可添加到主屏幕的 PWA

- [ ] **Step 1: 写页面**

`frontend/index.html`:

```html
<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>岩石薄片智能分析</title>
  <link rel="manifest" href="/manifest.webmanifest" />
  <link rel="stylesheet" href="/styles.css" />
</head>
<body>
  <header>
    <h1>岩石薄片智能分析</h1>
    <p class="hint">上传薄片照片，或点击「拍照」调用摄像头。仅用于教学辅助。</p>
  </header>
  <main>
    <section class="controls">
      <input id="file" type="file" accept="image/*" />
      <button id="camera">拍照</button>
      <video id="video" hidden playsinline></video>
      <button id="capture" hidden>拍摄</button>
    </section>
    <section id="quality"></section>
    <section class="result" hidden id="result">
      <div class="images">
        <figure><img id="original" alt="原图" /><figcaption>原图</figcaption></figure>
        <figure><img id="overlay" alt="分割叠加" /><figcaption>分割叠加</figcaption></figure>
      </div>
      <div class="side">
        <h2>矿物含量</h2>
        <div id="bars"></div>
        <h2>岩石定名</h2>
        <p id="rock"></p>
        <ul id="trace"></ul>
        <h2>矿物知识卡片</h2>
        <div id="cards"></div>
      </div>
    </section>
  </main>
  <script src="/app.js"></script>
</body>
</html>
```

`frontend/styles.css`:

```css
* { box-sizing: border-box; }
body { margin: 0; font-family: system-ui, sans-serif; color: #222; background: #f6f5f2; }
header { padding: 16px 24px; background: #2f4858; color: #fff; }
header h1 { margin: 0 0 4px; font-size: 20px; }
.hint { margin: 0; font-size: 13px; opacity: 0.85; }
main { padding: 16px 24px; }
.controls { display: flex; gap: 12px; align-items: center; margin-bottom: 12px; }
button { padding: 8px 14px; border: 0; border-radius: 6px; background: #33658a; color: #fff; cursor: pointer; }
button[hidden] { display: none; }
.result { display: grid; grid-template-columns: minmax(0, 3fr) minmax(0, 2fr); gap: 20px; }
.images { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
figure { margin: 0; }
img { width: 100%; border-radius: 6px; background: #ddd; }
figcaption { font-size: 12px; text-align: center; color: #666; margin-top: 4px; }
.bar-row { margin-bottom: 8px; }
.bar-label { display: flex; justify-content: space-between; font-size: 13px; }
.bar-track { height: 10px; background: #e2e0da; border-radius: 5px; overflow: hidden; }
.bar-fill { height: 100%; }
.card { padding: 10px 12px; background: #fff; border-radius: 6px; margin-bottom: 8px; font-size: 13px; }
.card strong { font-size: 14px; }
#quality.warn { color: #a33; }
```

`frontend/app.js`:

```javascript
const fileInput = document.getElementById("file");
const cameraButton = document.getElementById("camera");
const video = document.getElementById("video");
const captureButton = document.getElementById("capture");

async function analyze(blob) {
  const form = new FormData();
  form.append("image", blob, "upload.png");
  const response = await fetch("/api/predict", { method: "POST", body: form });
  const data = await response.json();
  render(data, blob);
}

function render(data, blob) {
  const quality = document.getElementById("quality");
  if (!data.quality.ok) {
    quality.className = "warn";
    quality.textContent = data.quality.warnings.join("；");
    document.getElementById("result").hidden = true;
    return;
  }
  quality.className = "";
  quality.textContent = "";
  document.getElementById("result").hidden = false;
  document.getElementById("original").src = URL.createObjectURL(blob);
  document.getElementById("overlay").src = data.overlay_url;

  const bars = document.getElementById("bars");
  bars.innerHTML = "";
  for (const segment of data.segments) {
    if (segment.ratio <= 0) continue;
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <div class="bar-label"><span>${segment.class}</span><span>${(segment.ratio * 100).toFixed(1)}%</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${segment.ratio * 100}%;background:${segment.color}"></div></div>`;
    bars.appendChild(row);
  }

  document.getElementById("rock").textContent =
    data.rock ? `${data.rock.name}（置信度 ${data.rock.confidence.toFixed(2)}）` : "无定名结果";
  const trace = document.getElementById("trace");
  trace.innerHTML = "";
  for (const line of data.rock ? data.rock.rule_trace : []) {
    const item = document.createElement("li");
    item.textContent = line;
    trace.appendChild(item);
  }

  const cards = document.getElementById("cards");
  cards.innerHTML = "";
  for (const mineral of data.minerals) {
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `<strong>${mineral.name_zh}</strong>（${mineral.name_en}）<br>
      化学式：${mineral.formula}<br>硬度：${mineral.hardness}<br>
      解理：${mineral.cleavage}<br>光泽：${mineral.luster}<br>
      偏光特征：${mineral.optical}<br>常见产出：${mineral.occurrence}`;
    cards.appendChild(card);
  }
}

fileInput.addEventListener("change", () => {
  if (fileInput.files[0]) analyze(fileInput.files[0]);
});

cameraButton.addEventListener("click", async () => {
  const stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
  video.srcObject = stream;
  video.hidden = false;
  captureButton.hidden = false;
  await video.play();
});

captureButton.addEventListener("click", () => {
  const canvas = document.createElement("canvas");
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext("2d").drawImage(video, 0, 0);
  canvas.toBlob((blob) => {
    if (blob) analyze(blob);
    video.srcObject.getTracks().forEach((track) => track.stop());
    video.hidden = true;
    captureButton.hidden = true;
  }, "image/png");
});
```

`frontend/manifest.webmanifest`:

```json
{
  "name": "岩石薄片智能分析",
  "short_name": "薄片分析",
  "start_url": "/",
  "display": "standalone",
  "background_color": "#f6f5f2",
  "theme_color": "#2f4858",
  "icons": []
}
```

`frontend/sw.js`:

```javascript
const CACHE = "thin-section-v1";
const ASSETS = ["/", "/app.js", "/styles.css", "/manifest.webmanifest"];

self.addEventListener("install", (event) => {
  event.waitUntil(caches.open(CACHE).then((cache) => cache.addAll(ASSETS)));
});

self.addEventListener("fetch", (event) => {
  event.respondWith(
    caches.match(event.request).then((cached) => cached || fetch(event.request))
  );
});
```

`backend/app/main.py` 末尾追加：

```python
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
```

`frontend/app.js` 末尾追加注册 service worker：

```javascript
if ("serviceWorker" in navigator) {
  navigator.serviceWorker.register("/sw.js").catch(() => {});
}
```

- [ ] **Step 2: 手动验证（无自动化测试）**

1. 运行 `python -m uvicorn backend.app.main:app --port 8000`；
2. 浏览器打开 `http://127.0.0.1:8000/`；
3. 上传一张 300×300 以上的清晰薄片图；
4. 期望：出现"原图 / 分割叠加"两张图、含量条、定名文字、知识卡片；模糊图则显示黄色警告且不显示结果区；
5. 打开浏览器开发者工具 → Application → Manifest，确认无报错。

- [ ] **Step 3: 提交**

```bash
git add frontend backend/app/main.py
git commit -m "feat(frontend): 上传/拍照结果页与 PWA 骨架"
```

---

### Task 8: 按薄片划分数据

**Files:**
- Create: `training/__init__.py`（空文件）
- Create: `training/prepare_data.py`
- Test: `tests/test_prepare_data.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `split_by_slide(records, ratios=(0.7, 0.15, 0.15), seed=42) -> dict[str, list[dict]]`，键为 `train/val/test`
  - `write_manifest(records, path) -> None`（CSV，UTF-8）

- [ ] **Step 1: 写失败的测试**

`tests/test_prepare_data.py`:

```python
import csv

from training.prepare_data import split_by_slide, write_manifest


def make_records(slide_count=10, per_slide=3):
    records = []
    for slide in range(slide_count):
        for index in range(per_slide):
            records.append(
                {"slide_id": f"s{slide}", "image": f"s{slide}_{index}.png", "mask": f"s{slide}_{index}_m.png"}
            )
    return records


def test_no_slide_appears_in_two_splits():
    splits = split_by_slide(make_records())
    seen = {}
    for split, records in splits.items():
        for record in records:
            assert record["slide_id"] not in seen or seen[record["slide_id"]] == split
            seen[record["slide_id"]] = split
    assert len(seen) == 10


def test_all_records_assigned_and_deterministic():
    records = make_records()
    first = split_by_slide(records)
    second = split_by_slide(records)
    total = sum(len(part) for part in first.values())
    assert total == len(records)
    assert [r["image"] for r in first["train"]] == [r["image"] for r in second["train"]]


def test_manifest_csv(tmp_path):
    path = tmp_path / "manifest.csv"
    write_manifest([{"image": "a.png", "mask": "a_m.png", "slide_id": "s0"}], path)
    with path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["slide_id"] == "s0"
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_prepare_data.py -v`
Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现**

`training/prepare_data.py`:

```python
import argparse
import csv
import random
from pathlib import Path


def split_by_slide(
    records: list[dict],
    ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[dict]]:
    slides = sorted({record["slide_id"] for record in records})
    rng = random.Random(seed)
    rng.shuffle(slides)
    total = len(slides)
    if total >= 3:
        n_train = max(1, int(total * ratios[0]))
        n_val = max(1, int(total * ratios[1]))
        if n_train + n_val >= total:
            n_val = max(1, total - n_train - 1)
    else:
        n_train, n_val = total, 0
    train_slides = set(slides[:n_train])
    val_slides = set(slides[n_train : n_train + n_val])
    splits = {"train": [], "val": [], "test": []}
    for record in records:
        if record["slide_id"] in train_slides:
            splits["train"].append(record)
        elif record["slide_id"] in val_slides:
            splits["val"].append(record)
        else:
            splits["test"].append(record)
    return splits


def write_manifest(records: list[dict], path: Path | str) -> None:
    if not records:
        raise ValueError("records 为空")
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--out-dir", default=Path("data/processed"), type=Path)
    parser.add_argument("--seed", default=42, type=int)
    args = parser.parse_args()

    records = []
    for image_path in sorted((args.data_dir / "images").glob("*.png")):
        mask_path = args.data_dir / "masks" / image_path.name
        if mask_path.exists():
            records.append(
                {"slide_id": image_path.stem.split("_")[0], "image": str(image_path), "mask": str(mask_path)}
            )
    splits = split_by_slide(records, seed=args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for split, part in splits.items():
        write_manifest(part, args.out_dir / f"{split}.csv")
        print(f"{split}: {len(part)} 张")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_prepare_data.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 提交**

```bash
git add training/__init__.py training/prepare_data.py tests/test_prepare_data.py
git commit -m "feat(training): 按薄片划分数据与 manifest"
```

---

### Task 9: 训练数据集、评价指标与训练脚本

**Files:**
- Create: `training/dataset.py`
- Create: `training/evaluate.py`
- Create: `training/train_seg.py`
- Create: `training/requirements.txt`
- Test: `tests/test_dataset.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: 无
- Produces:
  - `ThinSectionDataset(image_paths, mask_paths, size=512)`，`__getitem__` 返回 `(image_tensor (3,size,size) float32, mask_tensor (size,size) int64)`
  - `confusion_matrix(pred, target, num_classes) -> np.ndarray (C,C)`
  - `iou_per_class(cm) -> np.ndarray`、`mean_iou(cm) -> float`、`pixel_accuracy(cm) -> float`
  - `train_seg.py` 命令行入口

- [ ] **Step 1: 写失败的测试**

`tests/test_dataset.py`:

```python
import cv2
import numpy as np
import torch

from training.dataset import ThinSectionDataset


def test_dataset_returns_normalized_tensors(tmp_path):
    image_path = tmp_path / "a.png"
    mask_path = tmp_path / "a_m.png"
    cv2.imwrite(str(image_path), np.full((64, 64, 3), 200, dtype=np.uint8))
    cv2.imwrite(str(mask_path), np.ones((64, 64), dtype=np.uint8))
    dataset = ThinSectionDataset([image_path], [mask_path], size=32)
    image, mask = dataset[0]
    assert tuple(image.shape) == (3, 32, 32)
    assert image.dtype.is_floating_point
    assert tuple(mask.shape) == (32, 32)
    assert mask.dtype == torch.int64
```

`tests/test_metrics.py`:

```python
import numpy as np
import pytest

from training.evaluate import confusion_matrix, mean_iou, pixel_accuracy


def test_confusion_matrix_counts():
    pred = np.array([[0, 1], [1, 1]])
    target = np.array([[0, 0], [1, 1]])
    cm = confusion_matrix(pred, target, 2)
    assert cm.tolist() == [[1, 1], [0, 2]]


def test_mean_iou_and_accuracy():
    cm = np.array([[1, 1], [0, 2]])
    assert mean_iou(cm) == pytest.approx(0.75)
    assert pixel_accuracy(cm) == pytest.approx(0.75)
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_dataset.py tests/test_metrics.py -v`
Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现**

`training/requirements.txt`:

```text
torch>=2.2
torchvision>=0.17
segmentation-models-pytorch>=0.3.4
albumentations>=1.4
onnx>=1.15
onnxruntime>=1.17
opencv-python-headless>=4.9
numpy>=1.26
pandas>=2.1
scikit-learn>=1.4
tqdm>=4.66
```

`training/dataset.py`:

```python
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class ThinSectionDataset(Dataset):
    def __init__(self, image_paths, mask_paths, size: int = 512):
        if len(image_paths) != len(mask_paths):
            raise ValueError("image_paths 与 mask_paths 数量不一致")
        self.image_paths = list(image_paths)
        self.mask_paths = list(mask_paths)
        self.size = size

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        image = cv2.imread(str(self.image_paths[index]))
        mask = cv2.imread(str(self.mask_paths[index]), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            raise FileNotFoundError(f"无法读取 {self.image_paths[index]}")
        image = cv2.resize(image, (self.size, self.size), interpolation=cv2.INTER_LINEAR)
        mask = cv2.resize(mask, (self.size, self.size), interpolation=cv2.INTER_NEAREST)
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(np.transpose(rgb, (2, 0, 1))).float()
        mask_tensor = torch.from_numpy(mask.astype(np.int64))
        return image_tensor, mask_tensor
```

`training/evaluate.py`:

```python
import numpy as np


def confusion_matrix(pred: np.ndarray, target: np.ndarray, num_classes: int) -> np.ndarray:
    pred = pred.reshape(-1).astype(np.int64)
    target = target.reshape(-1).astype(np.int64)
    indices = target * num_classes + pred
    return np.bincount(indices, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )


def iou_per_class(cm: np.ndarray) -> np.ndarray:
    intersection = np.diag(cm).astype(np.float64)
    union = cm.sum(axis=1) + cm.sum(axis=0) - intersection
    return np.where(union > 0, intersection / np.maximum(union, 1), np.nan)


def mean_iou(cm: np.ndarray) -> float:
    values = iou_per_class(cm)
    if not np.any(~np.isnan(values)):
        return 0.0
    return float(np.nanmean(values))


def pixel_accuracy(cm: np.ndarray) -> float:
    total = cm.sum()
    return float(np.diag(cm).sum() / total) if total else 0.0
```

`training/train_seg.py`:

```python
import argparse
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

import segmentation_models_pytorch as smp

from training.dataset import ThinSectionDataset
from training.evaluate import confusion_matrix, mean_iou


def load_split(manifest_path: Path):
    import csv

    with manifest_path.open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return [row["image"] for row in rows], [row["mask"] for row in rows]


def evaluate(model, loader, num_classes, device):
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for images, masks in loader:
            logits = model(images.to(device))
            pred = logits.argmax(dim=1).cpu().numpy()
            cm += confusion_matrix(pred, masks.numpy(), num_classes)
    return mean_iou(cm)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--val-manifest", required=True, type=Path)
    parser.add_argument("--num-classes", required=True, type=int)
    parser.add_argument("--arch", choices=["unet", "deeplabv3plus"], default="unet")
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--loss", choices=["ce_dice", "ce"], default="ce_dice")
    parser.add_argument("--epochs", default=30, type=int)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--size", default=512, type=int)
    parser.add_argument("--out", default=Path("checkpoints/best.pt"), type=Path)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_images, train_masks = load_split(args.train_manifest)
    val_images, val_masks = load_split(args.val_manifest)
    train_loader = DataLoader(
        ThinSectionDataset(train_images, train_masks, args.size),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=2,
    )
    val_loader = DataLoader(
        ThinSectionDataset(val_images, val_masks, args.size),
        batch_size=args.batch_size,
        num_workers=2,
    )

    weights = None if args.no_pretrained else "imagenet"
    model_class = smp.Unet if args.arch == "unet" else smp.DeepLabV3Plus
    model = model_class(
        encoder_name="efficientnet-b0",
        encoder_weights=weights,
        in_channels=3,
        classes=args.num_classes,
    ).to(device)
    ce = torch.nn.CrossEntropyLoss()
    dice = smp.losses.DiceLoss(mode="multiclass")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)

    best = -1.0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            if args.loss == "ce_dice":
                loss = 0.5 * ce(logits, masks) + 0.5 * dice(logits, masks)
            else:
                loss = ce(logits, masks)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item()
        score = evaluate(model, val_loader, args.num_classes, device)
        print(f"epoch={epoch} loss={running / len(train_loader):.4f} val_mIoU={score:.4f}")
        if score > best:
            best = score
            torch.save(
                {"model": model.state_dict(), "num_classes": args.num_classes},
                args.out,
            )
            print("saved best model")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 运行单元测试**

Run: `pip install -r training/requirements.txt && pytest tests/test_dataset.py tests/test_metrics.py -v`
Expected: PASS（3 passed）

- [ ] **Step 5: 手动训练（Colab）验收**

把 `data/processed/train.csv`、`val.csv` 与数据上传到 Colab 后运行：

```bash
python -m training.train_seg --train-manifest data/processed/train.csv --val-manifest data/processed/val.csv --num-classes <W1 得到的类别数>
```

Expected: 每个 epoch 打印 `loss` 与 `val_mIoU`，且 `checkpoints/best.pt` 在 val_mIoU 提升时被覆盖；单轮训练时间在 T4 上 < 5 分钟（512 输入、batch 8）。

消融实验（每项只改一个变量，把三次的 best val_mIoU 记入报告消融表）：

```bash
python -m training.train_seg --train-manifest data/processed/train.csv --val-manifest data/processed/val.csv --num-classes <N> --arch deeplabv3plus
python -m training.train_seg --train-manifest data/processed/train.csv --val-manifest data/processed/val.csv --num-classes <N> --no-pretrained
python -m training.train_seg --train-manifest data/processed/train.csv --val-manifest data/processed/val.csv --num-classes <N> --loss ce
```

- [ ] **Step 6: 提交**

```bash
git add training/dataset.py training/evaluate.py training/train_seg.py training/requirements.txt tests/test_dataset.py tests/test_metrics.py
git commit -m "feat(training): 数据集、mIoU 指标与分割训练脚本"
```

---

### Task 10: ONNX 导出与一致性校验

**Files:**
- Create: `training/export_onnx.py`
- Create: `training/check_onnx.py`

**Interfaces:**
- Consumes: `checkpoints/best.pt`
- Produces: `models/model.onnx`（输入 `input`，输出 `logits`，opset 17）与 `models/class_names.json`

- [ ] **Step 1: 实现导出脚本**

`training/export_onnx.py`:

```python
import argparse
from pathlib import Path

import torch

import segmentation_models_pytorch as smp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", default=Path("models/model.onnx"), type=Path)
    parser.add_argument("--size", default=512, type=int)
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu")
    num_classes = int(state["num_classes"])
    model = smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=num_classes,
    )
    model.load_state_dict(state["model"])
    model.eval()

    dummy = torch.randn(1, 3, args.size, args.size)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(args.out),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    print(f"exported {args.out} with {num_classes} classes")


if __name__ == "__main__":
    main()
```

`training/check_onnx.py`:

```python
import argparse
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

import segmentation_models_pytorch as smp


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--onnx", default=Path("models/model.onnx"), type=Path)
    parser.add_argument("--size", default=512, type=int)
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu")
    num_classes = int(state["num_classes"])
    model = smp.Unet(
        encoder_name="efficientnet-b0",
        encoder_weights=None,
        in_channels=3,
        classes=num_classes,
    )
    model.load_state_dict(state["model"])
    model.eval()

    session = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    for _ in range(20):
        tensor = torch.randn(1, 3, args.size, args.size)
        with torch.no_grad():
            expected = model(tensor).numpy()
        actual = session.run(None, {"input": tensor.numpy()})[0]
        max_diff = max(max_diff, float(np.abs(expected - actual).max()))
    print(f"max_abs_diff={max_diff:.2e}")
    assert max_diff < 1e-4, "ONNX 与 PyTorch 输出不一致，禁止发布"


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 手动验收（Colab 或本地 CPU）**

```bash
python -m training.export_onnx --checkpoint checkpoints/best.pt
python -m training.check_onnx --checkpoint checkpoints/best.pt
```

Expected: 导出成功；`max_abs_diff` 小于 `1e-4`（常见量级 `1e-05`）。若断言失败，停止后续任务并排查导出配置。

- [ ] **Step 3: 提交**

```bash
git add training/export_onnx.py training/check_onnx.py
git commit -m "feat(training): ONNX 导出与一致性校验"
```

---

### Task 11: PPL/XPL 配准

**Files:**
- Create: `training/dual_polar_experiment/__init__.py`（空文件）
- Create: `training/dual_polar_experiment/align.py`
- Test: `tests/test_align.py`

**Interfaces:**
- Consumes: 无
- Produces: `align_images(ppl_bgr, xpl_bgr, max_features=5000) -> tuple[np.ndarray, np.ndarray] | None`，返回 `(aligned_xpl, homography)`；特征不足返回 `None`

- [ ] **Step 1: 写失败的测试**

`tests/test_align.py`:

```python
import cv2
import numpy as np

from training.dual_polar_experiment.align import align_images


def make_texture(seed=0, size=400):
    rng = np.random.default_rng(seed)
    image = np.full((size, size, 3), 220, dtype=np.uint8)
    for _ in range(120):
        center = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        radius = int(rng.integers(4, 16))
        color = tuple(int(v) for v in rng.integers(0, 220, 3))
        cv2.circle(image, center, radius, color, -1)
    for _ in range(30):
        start = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        end = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        color = tuple(int(v) for v in rng.integers(0, 220, 3))
        cv2.line(image, start, end, color, 2)
    return image


def test_align_recovers_translation():
    ppl = make_texture()
    shift = np.float32([[1, 0, 6], [0, 1, 4]])
    xpl = cv2.warpAffine(ppl, shift, (ppl.shape[1], ppl.shape[0]))
    result = align_images(ppl, xpl)
    assert result is not None
    aligned, homography = result
    assert homography.shape == (3, 3)
    diff_aligned = np.abs(aligned.astype(np.float32) - ppl.astype(np.float32)).mean()
    diff_raw = np.abs(xpl.astype(np.float32) - ppl.astype(np.float32)).mean()
    assert diff_aligned < diff_raw


def test_blank_images_return_none():
    blank = np.zeros((200, 200, 3), dtype=np.uint8)
    assert align_images(blank, blank) is None
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_align.py -v`
Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现**

`training/dual_polar_experiment/align.py`:

```python
import cv2
import numpy as np


def align_images(
    ppl_bgr: np.ndarray, xpl_bgr: np.ndarray, max_features: int = 5000
) -> tuple[np.ndarray, np.ndarray] | None:
    orb = cv2.ORB_create(max_features)
    gray_ppl = cv2.cvtColor(ppl_bgr, cv2.COLOR_BGR2GRAY)
    gray_xpl = cv2.cvtColor(xpl_bgr, cv2.COLOR_BGR2GRAY)
    keypoints_ppl, descriptors_ppl = orb.detectAndCompute(gray_ppl, None)
    keypoints_xpl, descriptors_xpl = orb.detectAndCompute(gray_xpl, None)
    if descriptors_ppl is None or descriptors_xpl is None:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(descriptors_ppl, descriptors_xpl)
    if len(matches) < 10:
        return None
    matches = sorted(matches, key=lambda item: item.distance)[:200]

    points_ppl = np.float32([keypoints_ppl[m.queryIdx].pt for m in matches])
    points_xpl = np.float32([keypoints_xpl[m.trainIdx].pt for m in matches])
    homography, _ = cv2.findHomography(points_ppl, points_xpl, cv2.RANSAC, 5.0)
    if homography is None:
        return None

    aligned = cv2.warpPerspective(
        xpl_bgr,
        homography,
        (ppl_bgr.shape[1], ppl_bgr.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return aligned, homography
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_align.py -v`
Expected: PASS（2 passed）

- [ ] **Step 5: 提交**

```bash
git add training/dual_polar_experiment/__init__.py training/dual_polar_experiment/align.py tests/test_align.py
git commit -m "feat(training): PPL/XPL 特征点配准"
```

---

### Task 12: 双偏振对比指标与训练脚本

**Files:**
- Create: `training/dual_polar_experiment/compare.py`
- Create: `training/dual_polar_experiment/train_dual.py`
- Test: `tests/test_compare.py`

**Interfaces:**
- Consumes: 无
- Produces: `macro_f1(y_true, y_pred, labels) -> float`；`confusion(y_true, y_pred, labels) -> np.ndarray`；`train_dual.py` 命令行入口

- [ ] **Step 1: 写失败的测试**

`tests/test_compare.py`:

```python
import numpy as np
import pytest

from training.dual_polar_experiment.compare import confusion, macro_f1


def test_perfect_predictions():
    truth = np.array([0, 1, 1, 0])
    assert macro_f1(truth, truth, labels=[0, 1]) == pytest.approx(1.0)


def test_confusion_shape_and_values():
    truth = np.array([0, 0, 1, 1])
    pred = np.array([0, 1, 1, 1])
    cm = confusion(truth, pred, labels=[0, 1])
    assert cm.shape == (2, 2)
    assert cm.tolist() == [[1, 1], [0, 2]]
    assert macro_f1(truth, pred, labels=[0, 1]) == pytest.approx(0.7333333, abs=1e-4)
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_compare.py -v`
Expected: FAIL，`ModuleNotFoundError`

- [ ] **Step 3: 实现**

`training/dual_polar_experiment/compare.py`:

```python
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> float:
    return float(
        f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    )


def confusion(y_true: np.ndarray, y_pred: np.ndarray, labels: list[int]) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=labels)
```

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_compare.py -v`
Expected: PASS（2 passed）

- [ ] **Step 5: 实现双偏振训练脚本**

`training/dual_polar_experiment/train_dual.py`:

```python
import argparse
import csv
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


class PairDataset(Dataset):
    def __init__(self, rows: list[dict], size: int = 224):
        self.rows = rows
        self.transform = transforms.Compose(
            [
                transforms.Resize((size, size)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        ppl = self.transform(Image.open(row["ppl"]).convert("RGB"))
        xpl = self.transform(Image.open(row["xpl"]).convert("RGB"))
        return ppl, xpl, int(row["label"])


class DualNet(nn.Module):
    def __init__(self, num_classes: int, use_xpl: bool = True):
        super().__init__()
        self.use_xpl = use_xpl
        self.backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        features = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.head = nn.Linear(features * (2 if use_xpl else 1), num_classes)

    def forward(self, ppl, xpl):
        feats = [self.backbone(ppl)]
        if self.use_xpl:
            feats.append(self.backbone(xpl))
        return self.head(torch.cat(feats, dim=1))


def load_rows(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def evaluate(model, loader, device) -> float:
    truth: list[int] = []
    pred: list[int] = []
    model.eval()
    with torch.no_grad():
        for ppl, xpl, labels in loader:
            logits = model(ppl.to(device), xpl.to(device))
            pred.extend(logits.argmax(dim=1).cpu().tolist())
            truth.extend(labels.tolist())
    return float(f1_score(truth, pred, average="macro", zero_division=0))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--num-classes", required=True, type=int)
    parser.add_argument("--epochs", default=15, type=int)
    parser.add_argument("--batch-size", default=16, type=int)
    parser.add_argument("--no-xpl", action="store_true")
    parser.add_argument("--out", default=Path("checkpoints/dual.pt"), type=Path)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader = DataLoader(
        PairDataset(load_rows(args.train)), batch_size=args.batch_size, shuffle=True
    )
    val_loader = DataLoader(
        PairDataset(load_rows(args.val)), batch_size=args.batch_size
    )
    model = DualNet(args.num_classes, use_xpl=not args.no_xpl).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    criterion = nn.CrossEntropyLoss()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for ppl, xpl, labels in train_loader:
            logits = model(ppl.to(device), xpl.to(device))
            loss = criterion(logits, labels.to(device))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        score = evaluate(model, val_loader, device)
        print(f"epoch={epoch} val_macro_f1={score:.4f}")
        if score > best:
            best = score
            torch.save({"model": model.state_dict(), "use_xpl": not args.no_xpl}, args.out)
    print(f"best_val_macro_f1={best:.4f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: 手动验收双偏振对比**

把自采配对数据整理为 CSV（列：`ppl,xpl,label`，label 为整数类别），分别运行：

```bash
python -m training.dual_polar_experiment.train_dual --train pairs_train.csv --val pairs_val.csv --num-classes <N>
python -m training.dual_polar_experiment.train_dual --train pairs_train.csv --val pairs_val.csv --num-classes <N> --no-xpl
```

Expected: 两次都打印 `best_val_macro_f1`；把两行结果与 Task 12 Step 4 的混淆矩阵一起记入报告对比表。样本量 < 30 对时只写趋势结论。

- [ ] **Step 7: 提交**

```bash
git add training/dual_polar_experiment/compare.py training/dual_polar_experiment/train_dual.py tests/test_compare.py
git commit -m "feat(training): 双偏振对比评估指标与训练脚本"
```

---

### Task 13: 知识库补齐至 30 条并对齐类别

**Files:**
- Modify: `backend/app/data/minerals.json`
- Test: `tests/test_knowledge_base.py`

**Interfaces:**
- Consumes: `MineralBook`、`models/class_names.json`（可选）
- Produces: 不少于 30 条知识库条目，且覆盖数据集的全部类别

- [ ] **Step 1: 写失败的测试**

`tests/test_knowledge_base.py`:

```python
import json
from pathlib import Path

import pytest

from backend.app.services.minerals import DEFAULT_MINERALS_PATH, MineralBook


def test_at_least_30_entries():
    book = MineralBook(DEFAULT_MINERALS_PATH)
    assert len(book.all()) >= 30


def test_covers_dataset_classes_when_available():
    names_path = Path("models/class_names.json")
    if not names_path.exists():
        pytest.skip("class_names.json 尚未生成")
    class_names = json.loads(names_path.read_text(encoding="utf-8"))
    book = MineralBook(DEFAULT_MINERALS_PATH)
    missing = [name for name in class_names if book.maybe_get(name) is None]
    assert missing == [], f"知识库缺少类别: {missing}"
```

- [ ] **Step 2: 运行确认失败**

Run: `pytest tests/test_knowledge_base.py -v`
Expected: FAIL，`len(book.all()) >= 30` 不满足（当前 10 条）

- [ ] **Step 3: 扩充数据（每条字段必须完整）**

在 `backend/app/data/minerals.json` 中追加以下 20 个 `key`。每个条目需包含全部 9 个字段（key/name_zh/name_en/formula/hardness/cleavage/luster/optical/occurrence）；其中 hardness、cleavage、luster、optical、occurrence 的数值与描述必须逐项对照《矿物学》教材或 [mindat.org](https://www.mindat.org/) 的对应矿物页面录入，并由同组地质专业同学复核：

```text
orthoclase（正长石）
hornblende（普通角闪石）
augite（普通辉石）
garnet（石榴子石）
chlorite（绿泥石）
serpentine（蛇纹石）
talc（滑石）
gypsum（石膏）
halite（石盐）
kaolinite（高岭石）
hematite（赤铁矿）
magnetite（磁铁矿）
pyrite（黄铁矿）
chalcopyrite（黄铜矿）
galena（方铅矿）
sphalerite（闪锌矿）
fluorite（萤石）
barite（重晶石）
zircon（锆石）
corundum（刚玉）
```

注意：W1 的 `class_names.json` 可能与上述 key 命名不同。以 `class_names.json` 为准，必要时重命名 key 并同步修改 `rock_rules.json` 中的 `mineral` 字段。

- [ ] **Step 4: 运行确认通过**

Run: `pytest tests/test_knowledge_base.py -v`
Expected: PASS（条目 ≥ 30；若 `models/class_names.json` 存在，覆盖检查通过）

- [ ] **Step 5: 提交**

```bash
git add backend/app/data/minerals.json backend/app/data/rock_rules.json tests/test_knowledge_base.py
git commit -m "feat(backend): 知识库扩充至 30 条并对齐数据集类别"
```

---

### Task 14: 演示脚本与 README 快速开始

**Files:**
- Create: `demo.cmd`（纯 ASCII）
- Modify: `README.md`（追加快速开始）

**Interfaces:**
- Consumes: Task 6–7 的服务与前端
- Produces: 一键演示入口

- [ ] **Step 1: 写 demo.cmd（纯 ASCII）**

`demo.cmd`:

```bat
@echo off
cd /d %~dp0
if not exist runtime mkdir runtime
start "" http://127.0.0.1:8000
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

- [ ] **Step 2: 更新 README**

在 `README.md` 的"声明"一节之前插入：

````markdown
## 快速开始

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r backend/requirements.txt
python -m uvicorn backend.app.main:app --port 8000
```

打开 `http://127.0.0.1:8000/`；Windows 可双击 `demo.cmd`。
模型文件放在 `models/`：`model.onnx` 与 `class_names.json`；未放置时服务可启动但预测接口不可用。
````

- [ ] **Step 3: 手动验收**

1. 双击 `demo.cmd`（或执行上面的 uvicorn 命令）；
2. 浏览器自动打开 `http://127.0.0.1:8000/`；
3. 上传清晰薄片图，确认结果页正常；上传模糊图，确认出现警告；
4. 关闭终端后服务停止。

- [ ] **Step 4: 提交**

```bash
git add demo.cmd README.md
git commit -m "chore: 添加一键演示脚本与快速开始文档"
```

---

## 执行顺序与依赖

- Task 1 → Task 2 → Task 3 → Task 4 → Task 5 → Task 6 → Task 7 为在线服务链路，必须按序。
- Task 8 → Task 9 → Task 10 为训练链路，可与 Task 2–7 并行；Task 10 依赖 W1 数据与一次完整训练。
- Task 11 → Task 12 为双偏振实验，依赖 Task 8 的划分工具（可独立运行）。
- Task 13 依赖 W1 的 `class_names.json`，建议在 W8 完成。
- Task 14 依赖 Task 6、7 完成。
- W1 数据核查结果（类别集合与类别数）是全项目的前置输入，未确定前不得开始 Task 9 的实际训练。
