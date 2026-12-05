import argparse
import base64
import json
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

COLOR_BY_LABEL = {
    "galena": (255, 0, 181),
    "sphalerite": (0, 135, 1),
    "pyrite": (47, 165, 255),
    "chalcopyrite": (198, 172, 5),
    "magnetite": (0, 255, 151),
    "bornite": (140, 0, 211),
}
FALLBACK = (90, 90, 200)


def normalize(label: str) -> str:
    return (label or "").strip().lower().replace("oripiment", "orpiment")


def polygon_area(points):
    if len(points) < 3:
        return 0.0
    total = 0.0
    for index in range(len(points)):
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % len(points)]
        total += x1 * y2 - x2 * y1
    return abs(total) / 2


def coverage(data: dict) -> float:
    width = data.get("imageWidth") or 0
    height = data.get("imageHeight") or 0
    if not width or not height:
        return 0.0
    area = sum(polygon_area(shape.get("points", [])) for shape in data.get("shapes", []))
    return area / (width * height)


def signature(data: dict):
    items = []
    for shape in data.get("shapes", []):
        points = tuple(
            (round(float(x), 1), round(float(y), 1)) for x, y in shape.get("points", [])
        )
        items.append((normalize(shape.get("label")), shape.get("shape_type"), points))
    items.sort()
    return tuple(items), data.get("imageWidth"), data.get("imageHeight")


def overlay_thumbnail(image_path: Path, data: dict, width: int = 320) -> str:
    image = cv2.imdecode(np.fromfile(str(image_path), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        return ""
    canvas = image.copy()
    for shape in data.get("shapes", []):
        points = np.array(shape.get("points", []), dtype=np.float32)
        if len(points) < 3:
            continue
        color = COLOR_BY_LABEL.get(normalize(shape.get("label")), FALLBACK)
        cv2.fillPoly(canvas, [points.astype(np.int32)], color)
    blended = cv2.addWeighted(image, 0.45, canvas, 0.55, 0)
    scale = width / blended.shape[1]
    small = cv2.resize(blended, (width, int(blended.shape[0] * scale)))
    ok, buffer = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return base64.b64encode(buffer.tobytes()).decode("ascii") if ok else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=Path("marked_photos"), type=Path)
    parser.add_argument("--out", default=Path("docs/ore-conflict-sheet.html"), type=Path)
    args = parser.parse_args()

    images = {}
    for pattern in ("*.jpg", "*.jpeg", "*.png"):
        for path in args.root.rglob(pattern):
            images.setdefault(path.stem, path)

    by_stem: defaultdict[str, list[Path]] = defaultdict(list)
    for path in args.root.rglob("*.json"):
        by_stem[path.stem].append(path)

    same_rows, diff_rows, missing_rows = [], [], []
    for stem, paths in sorted(by_stem.items()):
        entries = []
        for path in sorted(paths):
            data = json.loads(path.read_text(encoding="utf-8"))
            labels = Counter(normalize(shape.get("label")) for shape in data.get("shapes", []))
            entries.append(
                {
                    "path": path,
                    "rel": str(path.relative_to(args.root)),
                    "shapes": len(data.get("shapes", [])),
                    "labels": dict(labels),
                    "data": data,
                    "sig": signature(data),
                    "coverage": coverage(data),
                }
            )
        if len(entries) > 1:
            identical = all(entry["sig"] == entries[0]["sig"] for entry in entries)
            row = {"stem": stem, "entries": entries, "identical": identical}
            (same_rows if identical else diff_rows).append(row)
        if stem not in images:
            missing_rows.append(
                {
                    "stem": stem,
                    "rels": [entry["rel"] for entry in entries],
                    "shapes": sum(entry["shapes"] for entry in entries),
                }
            )

    for row in diff_rows:
        image_path = images.get(row["stem"])
        for entry in row["entries"]:
            entry["thumb"] = overlay_thumbnail(image_path, entry["data"]) if image_path else ""

    missing_groups: defaultdict[str, list] = defaultdict(list)
    for row in missing_rows:
        prefix = row["stem"].split("（")[0].split("(")[0].strip()
        missing_groups[prefix].append(row)

    def entry_cells(row):
        cells = []
        for entry in row["entries"]:
            labels = "、".join(f"{k}×{v}" for k, v in entry["labels"].items()) or "空"
            percent = entry["coverage"] * 100
            warn = " ⚠ 疑似整图标注" if percent > 80 else ""
            cells.append(
                f"{entry['rel']}<br><span class='dim'>图形 {entry['shapes']}（{labels}）"
                f" · 覆盖 {percent:.0f}%{warn}</span>"
            )
        return cells

    same_html = "".join(
        f"<tr><td>{row['stem']}</td><td>{'<br>'.join(entry_cells(row))}</td>"
        f"<td class='c'>相同</td><td class='c'>□ 确认删除重复</td></tr>"
        for row in same_rows
    )
    diff_html = "".join(
        f"<tr><td>{row['stem']}</td>"
        + "".join(f"<td>{cell}</td>" for cell in entry_cells(row))
        + "<td class='c'>□ A　□ B</td></tr>"
        for row in diff_rows
    )
    thumbs_html = ""
    for row in diff_rows:
        blocks = "".join(
            f"<figure><img src='data:image/jpeg;base64,{entry['thumb']}'>"
            f"<figcaption>{'A' if index == 0 else 'B'}：{entry['rel']}"
            f"（覆盖 {entry['coverage'] * 100:.0f}%）</figcaption></figure>"
            for index, entry in enumerate(row["entries"])
        )
        thumbs_html += f"<div class='pair'><div class='pair-title'>{row['stem']}</div>{blocks}</div>"

    missing_html = "".join(
        f"<tr><td>{name}</td><td class='c'>{len(rows)}</td>"
        f"<td>{'、'.join(row['stem'] for row in rows)}</td></tr>"
        for name, rows in sorted(missing_groups.items())
    )

    html = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>金属矿物标注核对单</title>
<style>
body{{font-family:"Microsoft YaHei","Segoe UI",sans-serif;margin:18px;color:#1b2420;font-size:11.5px;line-height:1.55}}
h1{{font-size:18px;margin:0 0 4px}} h2{{font-size:13px;margin:16px 0 6px;border-bottom:1px solid #1b2420;padding-bottom:3px}}
p{{margin:4px 0}} .dim{{color:#6f7a75}} .c{{text-align:center}}
table{{border-collapse:collapse;width:100%;margin-bottom:6px}}
th,td{{border:1px solid #c9c8c2;padding:4px 6px;vertical-align:top}}
th{{background:#efeee9;font-weight:600;text-align:left}}
.pair{{display:inline-block;width:49%;vertical-align:top;margin-bottom:8px}}
.pair-title{{font-weight:600;margin-bottom:3px}}
figure{{display:inline-block;margin:0 8px 6px 0;width:46%;vertical-align:top}}
figure img{{width:100%;border:1px solid #c9c8c2}}
figcaption{{font-size:10px;color:#6f7a75}}
.note{{background:#f6f1e2;border:1px solid #d9c58a;padding:6px 8px;margin:6px 0}}
</style></head><body>
<h1>金属矿物标注核对单</h1>
<p class="dim">用途：确认同名标注冲突的取舍、补齐缺失图片。请在对应格子打勾或填写，回复本页即可。</p>

<div class="note">
<strong>回复方式：</strong>在「□」处打勾；如需说明直接写在表格右侧或本页末尾。<br>
<strong>期望回复时间：</strong>__________
</div>

<h2>一、同名 JSON 冲突（共 {len(same_rows) + len(diff_rows)} 组）</h2>
<p class="dim">同一张图在两个文件夹里各有一份标注。A = 排序靠前的文件，B = 另一份。</p>
<table>
<tr><th style="width:16%">图名</th><th style="width:32%">版本 A</th><th style="width:32%">版本 B</th><th style="width:20%">处理</th></tr>
{same_html}
{diff_html}
</table>

<h2>二、冲突图的两版叠加对比（供判断）</h2>
<p class="dim">颜色只用于区分两版的标注范围；覆盖率超过 80% 的已标 ⚠，请确认是否为整图标注。</p>
{thumbs_html}

<h2>三、有标注但缺图片（{len(missing_rows)} 个 JSON）</h2>
<p class="dim">这些 JSON 找不到同名图片（.jpg/.png）。请补发对应图片，或告知这些标注作废。</p>
<table>
<tr><th style="width:18%">矿物</th><th style="width:8%">数量</th><th>缺失的图名</th></tr>
{missing_html}
</table>

<h2>四、其他需要确认</h2>
<table>
<tr><th style="width:30%">问题</th><th>请填写</th></tr>
<tr><td>文件名里（+）和（-）分别代表什么？</td><td>□ 正交 / 单偏光　□ 其他：__________</td></tr>
<tr><td>标签拼写是否统一为小写英文？</td><td>我们将 Oripiment→orpiment、Sphalerite→sphalerite、Galena→galena、Graphite→graphite 等做了统一，如不同意请说明：__________</td></tr>
<tr><td>「方铅矿（-）5」在「已完成」里是空文件，是否作废？</td><td>□ 是，用另一份　□ 否，需要重标</td></tr>
</table>

<p class="dim" style="margin-top:10px">核对人：__________　日期：__________</p>
</body></html>
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print("written", args.out, "same", len(same_rows), "diff", len(diff_rows), "missing", len(missing_rows))


if __name__ == "__main__":
    main()
