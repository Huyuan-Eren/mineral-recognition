import argparse
import base64
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ore_pseudo_labels as pl  # noqa: E402

OUT = Path("docs/ore-ideal-concept.html")
DEFAULT_IMAGE = Path("frontend/assets/img/ore/ore_chalcopyrite.jpg")

MINERALS = {
    "pyrite": {
        "zh": "黄铁矿", "en": "PYRITE", "color": "#FFA52F", "formula": "FeS₂",
        "hardness": "6–6.5", "cleavage": "无解理", "luster": "金属光泽",
        "optical": "反射色浅黄白，R≈54%，均质性，无双反射、无内反射",
    },
    "chalcopyrite": {
        "zh": "黄铜矿", "en": "CHALCOPYRITE", "color": "#05ACC6", "formula": "CuFeS₂",
        "hardness": "3.5–4", "cleavage": "裂开不完全", "luster": "金属光泽",
        "optical": "反射色亮黄，R≈45%，弱双反射，弱非均质性",
    },
    "galena": {
        "zh": "方铅矿", "en": "GALENA", "color": "#B500FF", "formula": "PbS",
        "hardness": "2.5", "cleavage": "三组完全解理", "luster": "金属光泽",
        "optical": "反射色亮白，R≈43%，均质性，解理三角孔常见",
    },
    "sphalerite": {
        "zh": "闪锌矿", "en": "SPHALERITE", "color": "#018700", "formula": "ZnS",
        "hardness": "3.5–4", "cleavage": "六组完全解理", "luster": "金属—半金属光泽",
        "optical": "反射色灰，R≈17%，均质性，内反射常见（淡黄/褐红）",
    },
    "magnetite": {
        "zh": "磁铁矿", "en": "MAGNETITE", "color": "#97FF00", "formula": "Fe₃O₄",
        "hardness": "5.5–6.5", "cleavage": "无解理", "luster": "金属—半金属光泽",
        "optical": "反射色灰，R≈20%，均质性，无内反射，常见八面体自形晶",
    },
    "hematite": {
        "zh": "赤铁矿", "en": "HEMATITE", "color": "#FF8EC8", "formula": "Fe₂O₃",
        "hardness": "5–6", "cleavage": "无解理", "luster": "金属—半金属光泽",
        "optical": "反射色灰白，R≈27%，双反射明显，非均质性明显，细粒见红色内反射",
    },
}
BACKGROUND = {"zh": "背景/脉石", "en": "BACKGROUND", "color": "#C9CEC9"}
UNKNOWN = {"zh": "未知/低置信", "en": "UNKNOWN", "color": "#9AA39A"}


def segment_image(
    image_path: Path, grid: int, allowed: set[str], bright_class: str | None,
    matrix_as_background: bool,
):
    import osam

    bgr = cv2.imdecode(np.fromfile(str(image_path), np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    height, width = rgb.shape[:2]
    client = osam.Client(device="cpu")

    candidates = []
    for y in range(grid // 2, height, grid):
        for x in range(grid // 2, width, grid):
            annotations = client.segment(
                "efficientsam:10m",
                rgb,
                points=np.array([[x, y]], dtype=np.float32),
                point_labels=np.array([1]),
                keep_alive=60,
            )
            if not annotations:
                continue
            mask = np.asarray(annotations[0].mask, dtype=bool)
            if mask.shape != (height, width):
                mask = cv2.resize(
                    mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
            area = int(mask.sum())
            if area < 300 or area > 0.30 * height * width:
                continue
            candidates.append(mask)

    candidates.sort(key=lambda item: int(item.sum()), reverse=True)
    unique = []
    for mask in candidates:
        if any(pl.iou(mask, kept) > 0.4 for kept in unique):
            continue
        unique.append(mask)

    unions: dict[str, np.ndarray] = {}
    for mask in unique:
        mean = bgr[mask].mean(axis=0)
        value = float(max(mean))
        if bright_class and value >= 150:
            label = bright_class
        else:
            label = pl.classify(mean, allowed)
        if label is None:
            continue
        if matrix_as_background and label in {"sphalerite", "magnetite", "hematite"}:
            label = "background"
        if label not in unions:
            unions[label] = mask.copy()
        else:
            unions[label] |= mask

    shapes = []
    totals = {}
    for label, mask in unions.items():
        polygon = pl.mask_to_polygon(mask, epsilon=2.0)
        if polygon is None:
            continue
        shapes.append({"label": label, "points": polygon})
        totals[label] = float(mask.sum())
    return shapes, totals, (width, height)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", default=DEFAULT_IMAGE, type=Path)
    parser.add_argument("--grid", default=40, type=int)
    parser.add_argument("--allowed", default="")
    parser.add_argument("--bright-class", default="")
    parser.add_argument("--matrix-as-background", action="store_true")
    parser.add_argument(
        "--credit",
        default="Mt Mulga-ccp-bnt · Geomartin · Wikimedia Commons · CC BY-SA 4.0",
    )
    parser.add_argument("--out", default=OUT, type=Path)
    args = parser.parse_args()

    allowed = {name.strip() for name in args.allowed.split(',') if name.strip()} or set(MINERALS)
    shapes, totals, (width, height) = segment_image(
        args.image, args.grid, allowed, args.bright_class or None,
        args.matrix_as_background,
    )
    total_area = sum(totals.values()) or 1.0
    ratios = {key: value / total_area for key, value in totals.items()}

    order = list(MINERALS) + ["background", "unknown"]
    rows = []
    for key in order:
        info = MINERALS.get(key, BACKGROUND if key == "background" else UNKNOWN)
        rows.append({**info, "key": key, "ratio": ratios.get(key, 0.0)})

    percent = [round(row["ratio"] * 100) for row in rows]
    background_index = next(i for i, row in enumerate(rows) if row["key"] == "background")
    percent[background_index] = max(0, percent[background_index] + 100 - sum(percent))
    for row, value in zip(rows, percent):
        row["percent"] = value

    overlay = "".join(
        f'<polygon points="{" ".join(f"{x},{y}" for x, y in shape["points"])}" '
        f'fill="{MINERALS[shape["label"]]["color"]}" fill-opacity="0.38" '
        f'stroke="{MINERALS[shape["label"]]["color"]}" stroke-width="1.4"/>'
        for shape in shapes
        if shape["label"] in MINERALS
    )
    image_data = base64.b64encode(args.image.read_bytes()).decode("ascii")

    ranked = sorted(
        ((row["ratio"], row["key"]) for row in rows if row["key"] in MINERALS),
        reverse=True,
    )
    dominant = ranked[0][1] if ranked else "chalcopyrite"
    rock_name = {
        "chalcopyrite": "黄铜矿型铜矿石",
        "pyrite": "黄铁矿型硫化物矿石",
        "galena": "方铅矿型铅锌矿石",
        "sphalerite": "闪锌矿型铅锌矿石",
        "magnetite": "磁铁矿型铁矿石",
        "hematite": "赤铁矿型铁矿石",
    }.get(dominant, "多金属硫化物矿石")
    trace = []
    present = [item for item in ranked if item[0] >= 0.01]
    if present:
        trace.append(f"{present[0][1]} {present[0][0]:.2f} ≥ 0.20")
    if len(present) > 1:
        trace.append(f"{present[1][1]} {present[1][0]:.2f} ≥ 0.08")

    html = f"""<!doctype html>
<html lang="zh">
<head>
<meta charset="utf-8">
<title>镜下 · 金属矿物智能识别</title>
<style>
:root{{--bg:#f4f3ef;--ink:#1b2420;--muted:#6f7a75;--line:#d9d8d2;--teal:#167f83}}
*{{box-sizing:border-box}}
html,body{{margin:0;background:var(--bg);color:var(--ink);font-family:"Segoe UI","Microsoft YaHei",sans-serif;-webkit-font-smoothing:antialiased}}
.wrap{{max-width:1280px;margin:0 auto;padding:26px 40px 40px}}
header{{display:flex;justify-content:space-between;align-items:flex-end;gap:24px;border-bottom:2px solid var(--ink);padding-bottom:14px}}
.brand{{font-size:24px;font-weight:600;letter-spacing:.02em}}
.brand small{{display:block;font-size:10px;letter-spacing:.26em;color:var(--muted);margin-top:6px}}
.meta{{font-size:11px;line-height:1.9;color:var(--muted);text-align:right}}
main{{display:grid;grid-template-columns:600px 1fr;gap:38px;align-items:start;margin-top:26px}}
.field{{position:relative;width:600px;height:600px;border-radius:50%;overflow:hidden;background:#0c0f0e;border:1px solid #cfcec8;box-shadow:0 22px 55px -30px rgba(22,32,28,.6)}}
.field svg{{position:absolute;inset:0;width:100%;height:100%}}
.field-tag{{position:absolute;font-size:10px;letter-spacing:.12em;color:rgba(255,255,255,.85);text-shadow:0 1px 3px rgba(0,0,0,.8)}}
.field-tag.left{{left:16px;top:16px}} .field-tag.right{{right:16px;top:16px}}
.scalebar{{position:absolute;left:18px;bottom:18px;color:#fff;font-size:10px;text-shadow:0 1px 3px rgba(0,0,0,.8)}}
.scalebar i{{display:block;width:58px;height:5px;border:1px solid #fff;border-top:0;margin-bottom:4px}}
.viewbar{{display:flex;justify-content:space-between;align-items:center;gap:16px;margin-top:14px;flex-wrap:wrap}}
.seg{{display:inline-flex;border:1px solid #bdbcb5;border-radius:3px;overflow:hidden}}
.seg button{{appearance:none;border:0;background:transparent;padding:7px 12px;font-size:11px;letter-spacing:.04em;color:var(--muted);cursor:pointer}}
.seg button.on{{background:var(--ink);color:#fff}}
.legend{{display:flex;gap:12px;flex-wrap:wrap;font-size:12px;color:var(--muted)}}
.legend i{{display:inline-block;width:11px;height:11px;margin-right:5px;vertical-align:-1px}}
.eyebrow{{font-size:10px;letter-spacing:.22em;color:var(--muted);margin:0 0 8px}}
.rock{{font-family:"Times New Roman","Songti SC",serif;font-size:38px;line-height:1.15;margin:0 0 6px}}
.conf{{display:inline-block;vertical-align:middle;margin-left:12px;font-size:11px;color:var(--teal);border:1px solid rgba(22,127,131,.4);padding:3px 7px;border-radius:2px}}
.trace-label{{font-size:10px;letter-spacing:.18em;color:var(--muted);margin:14px 0 6px}}
.trace code{{display:inline-block;font-size:11px;padding:4px 8px;border:1px solid var(--line);margin:0 6px 6px 0;background:rgba(255,255,255,.5)}}
h2{{font-size:11px;letter-spacing:.2em;color:var(--muted);font-weight:500;margin:22px 0 8px;border:0;padding:0}}
.mini{{display:flex;height:9px;background:rgba(22,32,28,.07);margin-bottom:6px}}
.mini i{{display:block;height:100%}}
.cards{{border-top:1px solid var(--line)}}
.card{{display:grid;grid-template-columns:96px 1fr;gap:14px;padding:11px 0;border-bottom:1px solid var(--line)}}
.card-name{{font-size:13px;font-weight:600}}
.card-name span{{display:block;font-size:9px;letter-spacing:.14em;color:var(--muted);margin-top:3px;font-weight:400}}
.card dl{{margin:0;display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:4px 18px;font-size:12px}}
.card dl div{{display:flex;gap:8px}}
.card dt{{color:var(--muted);min-width:52px}}
.card dd{{margin:0}}
.card .full{{grid-column:1/-1}}
.ledger{{margin-top:34px;border-top:2px solid var(--ink);padding-top:18px}}
.ledger-head{{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:14px}}
.ledger-head h2{{margin:0}}
.ledger-head span{{font-size:10px;color:var(--muted)}}
.cum{{display:flex;height:9px;margin-bottom:20px}}
.cum i{{height:100%}}
.ledger-grid{{display:grid;grid-template-columns:repeat(4,1fr);row-gap:26px}}
.ledger-item{{padding:0 18px;border-left:1px solid var(--line)}}
.ledger-item:nth-child(4n+1){{padding-left:0;border-left:0}}
.ledger-item .swatch{{height:3px;margin-bottom:10px}}
.ledger-item .pct{{font-family:"Times New Roman",serif;font-size:44px;line-height:1}}
.ledger-item .pct em{{font-style:normal;font-size:13px;color:var(--muted);margin-left:2px;font-family:inherit}}
.ledger-item .zh{{font-size:13px;margin-top:6px}}
.ledger-item .en{{font-size:9px;letter-spacing:.12em;color:var(--muted);margin-top:2px}}
footer{{margin-top:26px;font-size:11px;color:var(--muted)}}
@media (max-width:1100px){{main{{grid-template-columns:1fr}}.field{{margin:0 auto}}}}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div class="brand">镜下 · 金属矿物智能识别<small>ORE MINERAL ANALYZER</small></div>
    <div class="meta">
      样品 <b>ORE-2026-001</b><br>
      矿石光片 · 反射光 · 10× 物镜<br>
      单反射光
    </div>
  </header>

  <main>
    <section>
      <div class="field" id="field">
        <svg viewBox="0 0 {width} {height}" preserveAspectRatio="xMidYMid slice">
          <defs>
            <clipPath id="field"><circle cx="{width / 2}" cy="{height / 2}" r="{min(width, height) / 2}"/></clipPath>
          </defs>
          <g clip-path="url(#field)">
            <g class="base"><image href="data:image/jpeg;base64,{image_data}" x="0" y="0" width="{width}" height="{height}"/></g>
            <g class="overlay">{overlay}</g>
          </g>
        </svg>
        <div class="field-tag left">10× · 反射光 · 视域 2.0 mm</div>
        <div class="field-tag right">RL 单反射光</div>
        <div class="scalebar"><i></i>200 μm</div>
      </div>
      <div class="viewbar">
        <div class="seg" role="group" aria-label="显示方式">
          <button class="view" data-view="orig" type="button">原图</button>
          <button class="view on" data-view="overlay" type="button">分割叠加</button>
          <button class="view" data-view="mask" type="button">掩膜</button>
        </div>
        <div class="legend" id="legend"></div>
      </div>
    </section>

    <section>
      <p class="eyebrow">鉴定记录</p>
      <h1 class="rock">{rock_name}<span class="conf">0.86</span></h1>
      <p class="trace-label">定名依据</p>
      <div class="trace">{"".join(f"<code>{line}</code>" for line in trace)}</div>

      <h2>矿物组成</h2>
      <div class="mini" id="mini"></div>

      <h2>矿物信息</h2>
      <div class="cards" id="cards"></div>
    </section>
  </main>

  <section class="ledger">
    <div class="ledger-head">
      <h2>矿物含量 · MODAL ABUNDANCE</h2>
      <span>含背景/未知 · 按像素占比，四舍五入</span>
    </div>
    <div class="cum" id="cum"></div>
    <div class="ledger-grid" id="ledger"></div>
  </section>

  <footer>照片：{args.credit} · 含量与分割边界为示意数据。</footer>
</div>

<script>
const ROWS = {json.dumps(rows, ensure_ascii=False)};
const CARDS = {json.dumps([row for row in rows if row["key"] in MINERALS and row["percent"] > 0], ensure_ascii=False)};

function renderComposition(rows) {{
  const displayed = rows.filter(r => r.percent > 0);
  const segments = displayed.map(r => `<i style="width:${{r.percent}}%;background:${{r.color}}"></i>`).join("");
  document.getElementById("mini").innerHTML = segments;
  document.getElementById("cum").innerHTML = segments;
  document.getElementById("ledger").innerHTML = displayed.map(r => `
    <div class="ledger-item">
      <div class="swatch" style="background:${{r.color}}"></div>
      <div class="pct">${{r.percent}}<em>%</em></div>
      <div class="zh">${{r.zh}}</div>
      <div class="en">${{r.en}}</div>
    </div>`).join("");
  document.getElementById("legend").innerHTML = displayed
    .filter(r => r.key !== "background" && r.key !== "unknown")
    .map(r => `<span><i style="background:${{r.color}}"></i>${{r.zh}}</span>`).join("");
}}

function renderCards(items) {{
  document.getElementById("cards").innerHTML = items.map(m => `
    <article class="card">
      <div class="card-name">${{m.zh}}<span>${{m.en}}</span></div>
      <dl>
        <div><dt>化学式</dt><dd>${{m.formula}}</dd></div>
        <div><dt>硬度</dt><dd>${{m.hardness}}</dd></div>
        <div><dt>解理</dt><dd>${{m.cleavage}}</dd></div>
        <div><dt>光泽</dt><dd>${{m.luster}}</dd></div>
        <div class="full"><dt>反射光</dt><dd>${{m.optical}}</dd></div>
      </dl>
    </article>`).join("");
}}

const field = document.getElementById("field");
const overlayGroup = document.querySelector("g.overlay");
const baseGroup = document.querySelector("g.base");

function applyView(mode) {{
  document.querySelectorAll(".view").forEach(b => b.classList.toggle("on", b.dataset.view === mode));
  field.classList.remove("view-orig", "view-overlay", "view-mask");
  field.classList.add("view-" + mode);
  overlayGroup.style.display = mode === "orig" ? "none" : "";
  baseGroup.style.filter = mode === "mask" ? "grayscale(1) brightness(1.5) contrast(.6)" : "";
  baseGroup.style.opacity = mode === "mask" ? "0.35" : "1";
}}

document.querySelectorAll(".view").forEach(btn => btn.addEventListener("click", () => applyView(btn.dataset.view)));
applyView("overlay");
renderComposition(ROWS);
renderCards(CARDS);
</script>
</body>
</html>
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print("written", args.out, "shapes", len(shapes))
    for row in rows:
        print(f"  {row['key']:<14}{row['percent']:>4}%")
    print("rock:", rock_name, "| trace:", trace)


if __name__ == "__main__":
    main()
