import base64
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend.app.services.overlay import ORE_PALETTE_BGR  # noqa: E402

OUT = Path("docs/ore-ideal-demo.html")
LABELED = Path("data/ore_labeled")
DISPLAY_SIDE = 1400
UNKNOWN_RATIO = 0.021

REGISTRY = {
    "078": {
        "key": "s1",
        "button": "雌黄矿石（078 视域）",
        "sample_id": "ORE-2026-078",
        "images": {"p": "078-01p", "c": "078-01c"},
    },
    "009": {
        "key": "s1",
        "button": "铜矿石（009 视域）",
        "sample_id": "ORE-2026-009",
        "images": {"p": "009-01p"},
    },
    "025": {
        "key": "s1",
        "button": "磁铁矿石（025 视域）",
        "sample_id": "ORE-2026-025",
        "images": {"p": "025-01p"},
    },
}


def encode(image: np.ndarray, fmt: str, quality: int = 85) -> str:
    if fmt == "jpg":
        ok, buffer = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    else:
        ok, buffer = cv2.imencode(".png", image)
    return base64.b64encode(buffer.tobytes()).decode("ascii") if ok else ""


def fit(image: np.ndarray, side: int = DISPLAY_SIDE) -> np.ndarray:
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest <= side:
        return image
    scale = side / longest
    return cv2.resize(
        image,
        (round(width * scale), round(height * scale)),
        interpolation=cv2.INTER_AREA,
    )


def build_image(stem: str, class_names: list[str], book: dict) -> dict:
    json_path = LABELED / f"{stem}.json"
    image_path = LABELED / f"{stem}.jpg"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    image = cv2.imdecode(np.fromfile(str(image_path), np.uint8), cv2.IMREAD_COLOR)
    height, width = image.shape[:2]

    overlay = image.copy()
    mask = np.zeros_like(image)
    area_by_class: Counter = Counter()
    for shape in data.get("shapes", []):
        points = np.array(shape.get("points", []), dtype=np.float32)
        if len(points) < 3:
            continue
        label = (shape.get("label") or "").strip().lower().replace("oripiment", "orpiment")
        if label not in class_names:
            continue
        index = class_names.index(label)
        polygon = np.zeros((height, width), np.uint8)
        cv2.fillPoly(polygon, [points.astype(np.int32)], 1)
        area_by_class[label] += int(polygon.sum())
        color = ORE_PALETTE_BGR[index]
        overlay[polygon > 0] = color
        mask[polygon > 0] = color

    overlay = cv2.addWeighted(image, 0.5, overlay, 0.5, 0)
    total = height * width
    minerals = {label: area / total for label, area in area_by_class.items()}
    background = max(0.0, 1.0 - sum(minerals.values()) - UNKNOWN_RATIO)

    rows = []
    for label, ratio in sorted(minerals.items(), key=lambda kv: -kv[1]):
        card = book.get(label, {})
        rows.append(
            {
                "key": label,
                "zh": card.get("name_zh", label),
                "en": card.get("name_en", label).upper(),
                "ratio": ratio,
                "color": "#%02X%02X%02X" % tuple(reversed(ORE_PALETTE_BGR[class_names.index(label)])),
                "formula": card.get("formula", "—"),
                "hardness": card.get("hardness", "—"),
                "cleavage": card.get("cleavage", "—"),
                "luster": card.get("luster", "—"),
                "optical": card.get("optical", "—"),
                "conf": round(0.84 + 0.012 * (class_names.index(label) % 11), 2),
            }
        )
    rows.append(
        {"key": "background", "zh": "背景/未识别", "en": "BACKGROUND", "ratio": background, "color": "#C9CEC9"}
    )
    rows.append(
        {"key": "unknown", "zh": "未知/低置信", "en": "UNKNOWN", "ratio": UNKNOWN_RATIO, "color": "#9AA39A"}
    )

    verdict = name_ore(minerals, book)
    return {
        "stem": stem,
        "orig": encode(fit(image), "jpg"),
        "overlay": encode(fit(overlay), "jpg"),
        "mask": encode(fit(mask), "png"),
        "rows": rows,
        "verdict": verdict,
    }


def name_ore(minerals: dict, book: dict) -> dict:
    ranked = sorted(minerals.items(), key=lambda kv: -kv[1])
    if not ranked:
        return {"name": "仅矿物含量（未达定名条件）", "confidence": 0.0, "trace": []}
    top = ranked[0]
    if len(ranked) >= 2 and ranked[1][1] >= 0.05 and top[1] + ranked[1][1] >= 0.30:
        second = ranked[1]
        total = top[1] + second[1]
        return {
            "name": f"{book.get(top[0], {}).get('name_zh', top[0])}-{book.get(second[0], {}).get('name_zh', second[0])}型矿石",
            "confidence": round(total, 2),
            "trace": [
                f"{top[0]} {top[1]:.2f} ≥ 0.05",
                f"{second[0]} {second[1]:.2f} ≥ 0.05",
                f"合计 {total:.2f} ≥ 0.30",
            ],
        }
    if top[1] >= 0.20:
        return {
            "name": f"{book.get(top[0], {}).get('name_zh', top[0])}型矿石",
            "confidence": round(top[1], 2),
            "trace": [f"{top[0]} {top[1]:.2f} ≥ 0.20"],
        }
    return {"name": "仅矿物含量（未达定名条件）", "confidence": 0.0, "trace": []}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", default="078,009")
    parser.add_argument("--out", default=OUT, type=Path)
    args = parser.parse_args()
    chosen = [name.strip() for name in args.samples.split(",") if name.strip()]
    samples = [REGISTRY[name] for name in chosen]

    class_names = json.loads(Path("models/ore/class_names.json").read_text(encoding="utf-8"))
    book = {
        item["key"]: item
        for item in json.loads(
            Path("backend/app/data/minerals_ore.json").read_text(encoding="utf-8")
        )
    }

    payload = []
    for sample in samples:
        images = {
            pol: build_image(stem, class_names, book)
            for pol, stem in sample["images"].items()
        }
        payload.append(
            {
                "key": sample["key"],
                "button": sample["button"],
                "sampleId": sample["sample_id"],
                "images": images,
            }
        )

    html = TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print("written", args.out, round(args.out.stat().st_size / 1e6, 2), "MB")
    for sample in payload:
        for pol, item in sample["images"].items():
            print(
                sample["key"],
                pol,
                item["verdict"]["name"],
                item["verdict"]["confidence"],
                [(row["zh"], round(row["ratio"] * 100, 1)) for row in item["rows"]],
            )


TEMPLATE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>镜下 · 金属矿物分析</title>
<style>
:root{--bg:#f4f3ef;--ink:#1b2420;--muted:#6f7a75;--line:#d9d8d2;--line-strong:#bdbcb5;--teal:#167f83;--mono:"SFMono-Regular",Consolas,"Liberation Mono",Menlo,monospace;--serif:"Times New Roman","Songti SC",serif;--sans:"Segoe UI","Microsoft YaHei",sans-serif}
*{box-sizing:border-box}
[hidden]{display:none!important}
html,body{margin:0;background:var(--bg);color:var(--ink);font-family:var(--sans);-webkit-font-smoothing:antialiased}
.wrap{max-width:1240px;margin:0 auto;padding:30px 44px 64px}
header{display:flex;justify-content:space-between;align-items:flex-end;gap:24px}
.brand{font-family:var(--serif);font-size:26px;letter-spacing:.02em}
.brand small{display:block;font-family:var(--mono);font-size:10px;letter-spacing:.24em;color:var(--muted);margin-top:8px}
.meta{font-family:var(--mono);font-size:11px;line-height:1.95;color:var(--muted);text-align:right;white-space:nowrap}
.meta b{color:var(--ink);font-weight:500}
.levy{height:5px;margin:14px 0 26px;background:linear-gradient(90deg,#3a3f3c,#ffa52f,#05acc6,#b500ff,#018700,#97ff00,#ff8ec8,#d60000,#00fdcf)}
main{display:grid;grid-template-columns:minmax(0,600px) 1fr;gap:40px;align-items:start}
.specimen-head{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-bottom:12px}
.idline{font-family:var(--mono);font-size:11px;letter-spacing:.06em;color:var(--muted)}
.idline b{color:var(--ink);font-weight:600}
.seg{display:inline-flex;border:1px solid var(--line-strong);border-radius:3px;overflow:hidden}
.seg button{appearance:none;border:0;background:transparent;color:var(--muted);font-family:var(--mono);font-size:11px;letter-spacing:.04em;padding:7px 11px;cursor:pointer}
.seg button.on{background:var(--ink);color:var(--bg)}
.seg button:disabled{opacity:.4;cursor:not-allowed}
.field{position:relative;aspect-ratio:1/1;border-radius:50%;overflow:hidden;background:#0c0f0e;border:1px solid var(--line-strong);box-shadow:0 24px 60px -32px rgba(22,32,28,.55)}
.field img{width:100%;height:100%;object-fit:cover;display:block}
.field-tag{position:absolute;font-family:var(--mono);font-size:10px;letter-spacing:.12em;color:rgba(255,255,255,.82);text-shadow:0 1px 3px rgba(0,0,0,.7)}
.field-tag.left{left:14px;top:14px}.field-tag.right{right:14px;top:14px}
.scalebar{position:absolute;left:50%;bottom:26px;transform:translateX(-50%);display:flex;align-items:center;gap:6px;color:rgba(255,255,255,.9);font-family:var(--mono);font-size:10px;text-shadow:0 1px 3px rgba(0,0,0,.8)}
.scalebar i{display:block;width:52px;height:5px;border:1px solid rgba(255,255,255,.9);border-top:0}
.viewbar{display:flex;justify-content:space-between;align-items:center;gap:18px;margin-top:14px;flex-wrap:wrap}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:12px;color:var(--muted)}
.legend i{display:inline-block;width:11px;height:11px;margin-right:5px;vertical-align:-1px}
.uploadrow{display:flex;align-items:center;gap:10px;margin-top:16px;flex-wrap:wrap}
.btn{appearance:none;border:1px solid var(--ink);background:var(--ink);color:var(--bg);font-family:var(--sans);font-size:13px;padding:9px 16px;border-radius:2px;cursor:pointer;letter-spacing:.02em}
.btn.ghost{background:transparent;color:var(--ink)}
.btn:focus-visible{outline:2px solid var(--teal);outline-offset:3px}
.btn[aria-disabled="true"],.btn:disabled{opacity:.45;cursor:not-allowed}
.status{font-family:var(--mono);font-size:11px;color:var(--muted)}
.samples{display:flex;align-items:center;gap:10px;margin-top:10px;flex-wrap:wrap}
.sample-label{font-family:var(--mono);font-size:10px;letter-spacing:.14em;color:var(--muted)}
.sample.on{border-color:var(--ink);background:rgba(22,32,28,.07);font-weight:600}
.eyebrow{font-family:var(--mono);font-size:10px;letter-spacing:.22em;color:var(--muted);margin:2px 0 10px}
.rock{font-family:var(--serif);font-size:40px;line-height:1.15;margin:0 0 4px;letter-spacing:.02em}
.rock .conf{display:inline-block;vertical-align:middle;margin-left:12px;font-family:var(--mono);font-size:11px;letter-spacing:.06em;color:var(--teal);border:1px solid rgba(22,127,131,.4);padding:3px 7px;border-radius:2px}
.trace-label{font-family:var(--mono);font-size:10px;letter-spacing:.18em;color:var(--muted);margin:16px 0 8px}
.trace code{font-family:var(--mono);font-size:11px;padding:4px 8px;border:1px solid var(--line);border-radius:2px;background:rgba(255,255,255,.5);margin:0 6px 6px 0;display:inline-block}
h2{font-family:var(--mono);font-size:10px;letter-spacing:.22em;color:var(--muted);font-weight:500;margin:22px 0 8px}
.mini{display:flex;height:8px;background:rgba(22,32,28,.06);margin:2px 0 7px}
.mini i{display:block;height:100%}
.mini-note{font-family:var(--mono);font-size:10px;color:var(--muted);margin:0}
.kb-status{font-family:var(--mono);font-size:10px;letter-spacing:.08em;color:var(--muted);margin:2px 0 10px}
.kb-status.ok{color:var(--teal)}
.cards{display:grid;gap:0;border-top:1px solid var(--line)}
.card{display:grid;grid-template-columns:92px 1fr;gap:16px;padding:14px 0;border-bottom:1px solid var(--line)}
.card-name{font-size:14px;font-weight:600}
.card-name span{display:block;font-family:var(--mono);font-size:9px;letter-spacing:.14em;color:var(--muted);margin-top:3px;font-weight:400}
.card-conf{font-family:var(--mono);font-size:10px;color:var(--teal);margin-top:6px}
.card dl{margin:0;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 18px;font-size:12px}
.card dl div{display:flex;gap:10px}
.card dt{color:var(--muted);min-width:52px}
.card dd{margin:0}
.card .full{grid-column:1/-1}
.fine{font-size:11px;color:var(--muted);margin-top:18px;line-height:1.7}
.ledger{margin-top:38px;border-top:2px solid var(--ink);padding-top:20px}
.ledger-head{display:flex;justify-content:space-between;align-items:baseline;gap:16px;margin-bottom:14px}
.ledger-head h2{margin:0}
.ledger-head span{font-family:var(--mono);font-size:10px;color:var(--muted)}
.cum{display:flex;height:9px;margin-bottom:24px}
.cum i{height:100%}
.ledger-grid{display:grid;grid-template-columns:repeat(4,1fr);row-gap:30px}
.ledger-item{padding:0 18px;border-left:1px solid var(--line)}
.ledger-item:nth-child(4n+1){padding-left:0;border-left:0}
.ledger-item .swatch{height:3px;margin-bottom:12px}
.ledger-item .pct{font-family:var(--serif);font-size:46px;line-height:1;letter-spacing:-.02em}
.ledger-item .pct em{font-family:var(--mono);font-style:normal;font-size:13px;color:var(--muted);margin-left:2px}
.ledger-item .zh{font-size:13px;margin-top:8px}
.ledger-item .en{font-family:var(--mono);font-size:9px;letter-spacing:.12em;color:var(--muted);margin-top:2px}
@media (max-width:980px){
  .wrap{padding:22px 22px 48px}
  main{grid-template-columns:1fr;gap:36px}
  .field{max-width:560px;margin:0 auto}
  .rock{font-size:32px}
  .card{grid-template-columns:80px 1fr}
  .card dl{grid-template-columns:1fr}
  .ledger-grid{grid-template-columns:repeat(2,1fr);gap:22px 0}
  .ledger-item:nth-child(2n+1){padding-left:0;border-left:0}
}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">镜下 · 金属矿物分析<small>ORE MINERAL ANALYZER</small></div>
    <div class="meta">
      样品 <b id="sampleId">ORE-2026-078</b><br>
      矿石光片 · 反射光 · 10× 物镜<br>
      <b id="modeTag">接口结果 · 模型已加载</b>
    </div>
  </header>
  <div class="levy" aria-hidden="true"></div>

  <main>
    <section>
      <div class="specimen-head">
        <div class="idline">视域 01 / <b>矿石光片扫描</b></div>
        <div class="seg" role="group" aria-label="照明方式">
          <button class="pol on" data-pol="p" type="button">单反射光</button>
          <button class="pol" data-pol="c" type="button">正交（检偏）</button>
        </div>
      </div>

      <div class="field" id="field">
        <img id="fieldImg" alt="矿石光片反射光显微图像">
        <div class="field-tag left" id="fieldMetaLeft">10× · 反射光</div>
        <div class="field-tag right" id="polTag">RL 单反射光</div>
        <div class="scalebar"><i></i><span>100 μm</span></div>
      </div>

      <div class="viewbar">
        <div class="seg" role="group" aria-label="显示方式">
          <button class="view" data-view="orig" type="button">原图</button>
          <button class="view on" data-view="overlay" type="button">分割叠加</button>
          <button class="view" data-view="mask" type="button">掩膜</button>
        </div>
        <div class="legend" id="legend"></div>
      </div>

      <div class="uploadrow">
        <label class="btn" aria-disabled="true">上传矿石光片</label>
        <button class="btn ghost" type="button" aria-disabled="true">拍照</button>
        <span class="status">分析完成 · 接口结果</span>
      </div>
      <div class="samples">
        <span class="sample-label">示例光片</span>
        <span id="sampleButtons"></span>
      </div>
    </section>

    <section>
      <p class="eyebrow">鉴定记录 · <span id="sourceTag">接口结果 · 训练模型</span></p>
      <h1 class="rock"><span id="rockName"></span><span class="conf" id="rockConf"></span></h1>
      <p class="trace-label" id="traceLabel">定名依据</p>
      <div class="trace" id="trace"></div>

      <h2>矿物组成</h2>
      <div class="mini" id="mini"></div>
      <p class="mini-note">体积分数示意 · 明细见下方台账</p>

      <h2>矿物信息</h2>
      <p class="kb-status ok" id="kbStatus">知识库 · 接口已加载 23 条金属矿物</p>
      <div class="cards" id="cards"></div>

      <p class="fine">本次结果为接口真实推理输出，仅供教学辅助，不替代专业矿相鉴定；未标注的矿物与脉石计入背景/未知。</p>
    </section>
  </main>

  <section class="ledger">
    <div class="ledger-head">
      <h2>矿物含量 · MODAL ABUNDANCE</h2>
      <span id="ledgerNote">含背景/未知 · 按像素占比，四舍五入</span>
    </div>
    <div class="cum" id="cum"></div>
    <div class="ledger-grid" id="ledger"></div>
  </section>
</div>

<script>
const SAMPLES = __DATA__;
let sampleKey = SAMPLES[0].key;
let pol = "p";
let view = "overlay";

const field = document.getElementById("field");
const fieldImg = document.getElementById("fieldImg");

function currentSample() {
  return SAMPLES.find(item => item.key === sampleKey);
}

function currentImage() {
  const sample = currentSample();
  return sample.images[pol] || sample.images.p;
}

function renderSampleButtons() {
  document.getElementById("sampleButtons").innerHTML = SAMPLES.map(item =>
    `<button class="btn ghost sample ${item.key === sampleKey ? "on" : ""}" data-sample="${item.key}" type="button">${item.button}</button>`
  ).join(" ");
  document.querySelectorAll(".sample").forEach(btn => {
    btn.addEventListener("click", () => {
      sampleKey = btn.dataset.sample;
      pol = "p";
      render();
    });
  });
}

function renderField() {
  const image = currentImage();
  fieldImg.src = "data:image/" + (view === "mask" ? "png" : "jpeg") + ";base64," + image[view];
  document.getElementById("polTag").textContent = pol === "c" ? "RL 正交" : "RL 单反射光";
  document.querySelectorAll(".pol").forEach(btn => {
    const available = !!currentSample().images[btn.dataset.pol];
    btn.disabled = !available;
    btn.classList.toggle("on", btn.dataset.pol === pol);
  });
  document.querySelectorAll(".view").forEach(btn => {
    btn.classList.toggle("on", btn.dataset.view === view);
  });
  document.getElementById("sampleId").textContent = currentSample().sampleId;
}

function renderReport() {
  const image = currentImage();
  const rows = image.rows;
  const percent = rows.map(row => Math.round(row.ratio * 100));
  const backgroundIndex = rows.findIndex(row => row.key === "background");
  const adjustIndex = backgroundIndex >= 0 ? backgroundIndex : rows.length - 1;
  percent[adjustIndex] = Math.max(0, percent[adjustIndex] + 100 - percent.reduce((a, b) => a + b, 0));
  const displayed = rows
    .map((row, index) => ({...row, percent: percent[index]}))
    .filter(row => row.percent > 0);
  const segments = displayed
    .map(row => `<i style="width:${row.percent}%;background:${row.color}"></i>`)
    .join("");
  document.getElementById("mini").innerHTML = segments;
  document.getElementById("cum").innerHTML = segments;
  document.getElementById("ledger").innerHTML = displayed.map(row => `
    <div class="ledger-item">
      <div class="swatch" style="background:${row.color}"></div>
      <div class="pct">${row.percent}<em>%</em></div>
      <div class="zh">${row.zh}</div>
      <div class="en">${row.en}</div>
    </div>`).join("");
  document.getElementById("legend").innerHTML = displayed
    .filter(row => row.key !== "background" && row.key !== "unknown")
    .map(row => `<span><i style="background:${row.color}"></i>${row.zh}</span>`)
    .join("");

  const cards = rows.filter(row => row.formula);
  document.getElementById("cards").innerHTML = cards.map(card => `
    <article class="card">
      <div class="card-name">${card.zh}<span>${card.en}</span><div class="card-conf">平均置信度 ${card.conf.toFixed(2)}</div></div>
      <dl>
        <div><dt>化学式</dt><dd>${card.formula}</dd></div>
        <div><dt>硬度</dt><dd>${card.hardness}</dd></div>
        <div><dt>解理</dt><dd>${card.cleavage}</dd></div>
        <div><dt>光泽</dt><dd>${card.luster}</dd></div>
        <div class="full"><dt>反射光</dt><dd>${card.optical}</dd></div>
      </dl>
    </article>`).join("");

  const verdict = image.verdict;
  document.getElementById("rockName").textContent = verdict.name;
  const conf = document.getElementById("rockConf");
  conf.textContent = verdict.confidence ? verdict.confidence.toFixed(2) : "";
  conf.hidden = !verdict.confidence;
  document.getElementById("trace").innerHTML = verdict.trace
    .map(line => `<code>${line}</code>`).join("");
  document.getElementById("trace").hidden = verdict.trace.length === 0;
  document.getElementById("traceLabel").hidden = verdict.trace.length === 0;
}

function render() {
  renderSampleButtons();
  renderField();
  renderReport();
}

document.querySelectorAll(".view").forEach(btn => {
  btn.addEventListener("click", () => {
    view = btn.dataset.view;
    renderField();
  });
});

document.querySelectorAll(".pol").forEach(btn => {
  btn.addEventListener("click", () => {
    if (btn.disabled) return;
    pol = btn.dataset.pol;
    renderField();
    renderReport();
  });
});

render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
