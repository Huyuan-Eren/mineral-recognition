import csv
import hashlib
import html
import shutil
from pathlib import Path

ROOT = Path("data/ore_public")
THUMBS = ROOT / "thumbs"

REFLECTED_SINGLE = {
    "pyrite_000.jpg": "金/黄铁矿与硅酸盐，单幅反射光",
    "pyrite_007.png": "反射光图，但主体是 selenodantopaite，不是六类目标",
    "pyrite_008.png": "同上，selenodantopaite 的另一种视图",
    "chalcopyrite_009.png": "反射光 + 矿物缩写标注（Ccp/Gn/Sp/Pys/Qz）",
    "chalcopyrite_010.jpg": "反射光，黄铜矿-斑铜矿",
    "chalcopyrite_011.jpg": "反射光 + 标注（ccp/mag/ttr/ocr/sp）",
    "chalcopyrite_012.jpg": "反射光，磁铁矿-黄铜矿",
    "chalcopyrite_013.jpg": "反射光，硫化物颗粒",
    "chalcopyrite_014.jpg": "反射光，黄铜矿（黄）与白色金属矿物",
    "chalcopyrite_015.png": "反射光 + 标注（ccp/gn/thalhammerite）",
    "sphalerite_023.jpg": "反射光，胶状环带构造",
    "magnetite_027.jpg": "反射光疑似（条带状 BIF，无仪器标识，需复核）",
}

REFLECTED_PANEL = {
    "galena_016.png": "a/b 两幅反射光，带矿物缩写",
    "magnetite_025.png": "A/B 反射光，C/D BSE，四联图",
    "hematite_031.png": "a 标本照、b BSE、c/d 反射光，四联图",
}

EXTRA_NOTES = {
    "pyrite_001.jpg": "SEM/BSE 九联图",
    "pyrite_002.jpg": "SEM/BSE（TM3030Plus 仪器标识）",
    "pyrite_003.jpg": "手标本/化石照片",
    "pyrite_004.jpg": "手标本（黄铁矿晶簇）",
    "pyrite_005.jpg": "手标本（黄铁矿-石英）",
    "pyrite_006.jpg": "手标本（黄铁矿-石英）",
    "galena_017.jpg": "BSE 单幅，带相标",
    "galena_018.jpg": "a 宏观照 + 多幅 BSE 拼图",
    "galena_019.jpg": "BSE 单幅，带相标",
    "sphalerite_020.png": "BSE/能谱示意图",
    "sphalerite_021.png": "SEM/BSE 多联图",
    "sphalerite_022.jpg": "手标本（石英-闪锌矿）",
    "sphalerite_024.jpg": "透射光干涉色照片（非矿石反射光）",
    "magnetite_026.jpg": "新石器抛光石斧照片",
    "magnetite_028.jpg": "TEM 晶格多联图",
    "magnetite_029.jpg": "TEM 晶格多联图",
    "hematite_030.jpg": "赤铁矿石斧照片/线图",
    "hematite_032.jpg": "手标本（石英含针铁矿）",
}


def main() -> None:
    rows = list(csv.DictReader((ROOT / "candidates.csv").open(encoding="utf-8")))
    for folder in ("reflected", "other", "duplicates"):
        path = ROOT / folder
        if path.exists():
            shutil.rmtree(path)
    (ROOT / "reflected/panels").mkdir(parents=True)
    (ROOT / "other").mkdir()
    (ROOT / "duplicates").mkdir()

    seen: dict[str, str] = {}
    out_rows = []
    cards = {"reflected_single": [], "reflected_panel": [], "other": [], "duplicate": []}
    for row in rows:
        name = Path(row["file"]).name
        src = THUMBS / name
        digest = hashlib.md5(src.read_bytes()).hexdigest()
        if digest in seen:
            category = "duplicate"
            note = f"与 {seen[digest]} 内容完全相同（同一文件被不同标题重复上传），标题冲突需人工确认"
            dst = ROOT / "duplicates" / name
        elif name in REFLECTED_SINGLE:
            category, note = "reflected_single", REFLECTED_SINGLE[name]
            dst = ROOT / "reflected" / name
        elif name in REFLECTED_PANEL:
            category, note = "reflected_panel", REFLECTED_PANEL[name]
            dst = ROOT / "reflected/panels" / name
        else:
            category = "other"
            note = EXTRA_NOTES.get(name, "反射光证据不足或非镜下图像")
            dst = ROOT / "other" / name
        if digest not in seen:
            seen[digest] = name
        if not dst.exists():
            shutil.copy2(src, dst)
        out_rows.append(
            {
                "mineral": row["mineral"],
                "file": str(dst.relative_to(ROOT)).replace("\\", "/"),
                "category": category,
                "note": note,
                "license": row["license"],
                "author": row["author"],
                "title": row["title"],
                "page": row["page"],
            }
        )
        cards[category].append(
            f"""<figure class="{category}"><img src="{dst.relative_to(ROOT).as_posix()}" loading="lazy">
<figcaption><b>{html.escape(row['mineral'])}</b> · {html.escape(note)}<br>
{html.escape(row['license'])} · {html.escape(row['author'])}<br>
<a href="{row['page']}" target="_blank">来源页</a></figcaption></figure>"""
        )

    with (ROOT / "classification.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)

    page = """<!doctype html><meta charset="utf-8"><title>ore candidates classified</title>
<style>body{font-family:sans-serif;margin:24px;color:#222}h2{margin-top:36px}
main{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:16px}
figure{margin:0;border:1px solid #ddd;padding:8px;background:#fff}
figure.reflected_single{border-color:#2e9e44}figure.reflected_panel{border-color:#d4a017}
figure.other{opacity:.72}img{width:100%;height:200px;object-fit:cover}
figcaption{font-size:12px;line-height:1.5}.tag{display:inline-block;padding:1px 6px;border-radius:3px;color:#fff;font-size:11px}
.reflected_single .tag{background:#2e9e44}.reflected_panel .tag{background:#d4a017}.other .tag{background:#888}.duplicate .tag{background:#c0392b}</style>
<h1>金属矿物公开图分类</h1>
<p>筛选标准：单幅反射光显微图优先；拼图/带标注的归入“反射光拼图”；手标本、SEM/BSE、TEM、示意图归入“其他”；内容哈希相同的重复文件单独列出。公开图仅作演示域，训练前仍需逐张核对矿物身份。</p>
""" + "".join(
        f"<h2>{title}（{len(cards[key])}）</h2><main>{''.join(cards[key])}</main>"
        for key, title in [
            ("reflected_single", "反射光单图"),
            ("reflected_panel", "反射光拼图/叠加标注"),
            ("other", "其他类型"),
            ("duplicate", "重复文件（内容相同、标题不同）"),
        ]
    )
    (ROOT / "report_classified.html").write_text(page, encoding="utf-8")
    print(
        "single",
        len(cards["reflected_single"]),
        "panel",
        len(cards["reflected_panel"]),
        "other",
        len(cards["other"]),
        "duplicate",
        len(cards["duplicate"]),
    )


if __name__ == "__main__":
    main()
