import argparse
import base64
import json
from pathlib import Path

import cv2
import numpy as np

ITEMS = [
    {
        "stem": "035-01p",
        "label": "gold",
        "zh": "自然金",
        "problem": "整幅图被一个大多边形标成自然金，但图中只有中间几块亮斑是自然金，其余为暗色脉石。",
    },
    {
        "stem": "004-01c",
        "label": "malachite",
        "zh": "孔雀石",
        "problem": "正交图整幅被标成孔雀石，但右上角明显有绿色其他矿物。",
    },
]


def encode(image: np.ndarray, width: int = 460) -> str:
    scale = width / image.shape[1]
    small = cv2.resize(image, (width, int(image.shape[0] * scale)))
    ok, buffer = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buffer.tobytes()).decode("ascii") if ok else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=Path("data/ore_labeled_excluded"), type=Path)
    parser.add_argument("--out", default=Path("docs/ore-relabel-sheet.html"), type=Path)
    args = parser.parse_args()

    blocks = []
    for item in ITEMS:
        image_path = args.source / f"{item['stem']}.jpg"
        json_path = args.source / f"{item['stem']}.json"
        image = cv2.imdecode(np.fromfile(str(image_path), np.uint8), cv2.IMREAD_COLOR)
        data = json.loads(json_path.read_text(encoding="utf-8"))
        canvas = image.copy()
        for shape in data.get("shapes", []):
            points = np.array(shape.get("points", []), dtype=np.float32)
            if len(points) >= 3:
                cv2.fillPoly(canvas, [points.astype(np.int32)], (200, 80, 200))
        overlay = cv2.addWeighted(image, 0.45, canvas, 0.55, 0)
        blocks.append(
            f"""
<div class="item">
  <h2>{item['stem']} · {item['zh']}（{item['label']}）</h2>
  <p class="problem">问题：{item['problem']}</p>
  <div class="pair">
    <figure><img src="data:image/jpeg;base64,{encode(image)}"><figcaption>原图</figcaption></figure>
    <figure><img src="data:image/jpeg;base64,{encode(overlay)}"><figcaption>当前标注（紫色为标注范围）</figcaption></figure>
  </div>
  <p class="how">期望重标方式：只沿<strong>该矿物颗粒边界</strong>描多边形；脉石、其他矿物、孔隙、划痕一律<strong>留空不圈</strong>（系统会自动算作背景）。</p>
</div>"""
        )

    html = f"""<!doctype html>
<html lang="zh"><head><meta charset="utf-8"><title>金属矿物标注 · 待重标</title>
<style>
body{{font-family:"Microsoft YaHei","Segoe UI",sans-serif;margin:20px;color:#1b2420;font-size:12px;line-height:1.6}}
h1{{font-size:18px;margin:0 0 6px}} h2{{font-size:14px;margin:0 0 4px}}
.item{{border:1px solid #c9c8c2;padding:10px 12px;margin-bottom:12px}}
.problem{{color:#8a2b2b;margin:4px 0 8px}}
.pair{{display:flex;gap:12px;flex-wrap:wrap}}
figure{{margin:0;width:48%}} figure img{{width:100%;border:1px solid #c9c8c2}}
figcaption{{font-size:11px;color:#6f7a75;margin-top:3px}}
.how{{background:#f6f1e2;border:1px solid #d9c58a;padding:6px 8px;margin:8px 0 0}}
.note{{color:#6f7a75}}
</style></head><body>
<h1>金属矿物标注 · 待重标（2 张）</h1>
<p class="note">这两张图已从训练集中剔除，不影响当前训练；重标后把同名文件（.jpg + .json）发回即可替换。</p>
{''.join(blocks)}
<p class="note">核对人：__________　日期：__________</p>
</body></html>
"""
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(html, encoding="utf-8")
    print("written", args.out)


if __name__ == "__main__":
    main()
