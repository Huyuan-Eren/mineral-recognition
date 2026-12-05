import argparse
import csv
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageDraw, ImageFont

from backend.app.services.overlay import PALETTE_BGR

CLASS_QUESTIONS = {
    "anhydrite": "模型把大量橄榄石误判成硬石膏。请重点看：这些硬石膏多边形是否其实标在橄榄石/蛇纹石上？两者在单偏光下靠什么区分？",
    "olivine": "这些橄榄石区域里，有多少被模型认成了硬石膏？该区域是否蚀变为蛇纹石/滑石，导致颜色接近硬石膏？",
    "siderite": "只有 2 张图含菱铁矿，这 200 个多边形是否具有代表性？是否主要呈细脉/胶结物？",
    "hornblende": "角闪石与辉石在单偏光下如何区分？现有标注是否混入了辉石或黑云母？",
    "cordierite": "堇青石与红柱石、石英如何区分？这些标注是否可靠？",
    "orthoclase": "正长石与微斜长石、斜长石如何区分？现有标注是否按双晶/解理做了区分？",
    "muscovite": "白云母有 20 万像素但模型完全没学会。这些标注是否与绢云母/黏土/解理缝混淆，或边界过细？",
}

ZH_NAMES = {
    "anhydrite": "硬石膏",
    "olivine": "橄榄石",
    "siderite": "菱铁矿",
    "hornblende": "普通角闪石",
    "cordierite": "堇青石",
    "orthoclase": "正长石",
    "muscovite": "白云母",
}
ORDER = [
    "anhydrite",
    "olivine",
    "siderite",
    "hornblende",
    "cordierite",
    "orthoclase",
    "muscovite",
]


def _font(size: int):
    for path in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _imread(path: Path, flags):
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)


def _save(image_bgr: np.ndarray, path: Path) -> None:
    ok, buffer = cv2.imencode(path.suffix, image_bgr)
    if not ok:
        raise ValueError(f"无法编码 {path}")
    buffer.tofile(str(path))


def _highlight(image_bgr: np.ndarray, mask: np.ndarray, index: int, color_bgr):
    base = (image_bgr.astype(np.float32) * 0.3).astype(np.uint8)
    base[mask == index] = color_bgr
    return base


def _pair(image_bgr, mask, index, color_bgr, width, height):
    original = cv2.resize(image_bgr, (width, height), interpolation=cv2.INTER_AREA)
    marked = _highlight(image_bgr, mask, index, color_bgr)
    marked = cv2.resize(marked, (width, height), interpolation=cv2.INTER_NEAREST)
    gap = 8
    canvas = np.full((height, width * 2 + gap, 3), 245, dtype=np.uint8)
    canvas[:, :width] = original
    canvas[:, width + gap :] = marked
    return canvas


def build_sheet(key, rows, class_index, color_bgr, class_names, out_path, max_per_class):
    selected = [row for row in rows if key in row["classes"].split()][:max_per_class]
    width, height = 480, 360
    gap = 16
    header = 64
    caption = 30
    columns = 2
    rows_n = (len(selected) + columns - 1) // columns
    sheet_w = gap + columns * (width * 2 + gap + gap)
    sheet_h = header + rows_n * (height + caption + gap) + 10
    sheet = Image.new("RGB", (sheet_w, sheet_h), (248, 248, 246))
    draw = ImageDraw.Draw(sheet)
    title_font = _font(26)
    small_font = _font(16)
    draw.text(
        (gap, 12),
        f"{ZH_NAMES.get(key, key)}（{key}）· 共 {len(selected)} 张 · 右侧彩色=标注区域",
        fill=(30, 30, 30),
        font=title_font,
    )
    draw.text(
        (gap, 42),
        "请判断彩色区域是否确为该矿物；四选一：正确 / 标错 / 边界差 / 不可辨",
        fill=(90, 90, 90),
        font=small_font,
    )

    for position, row in enumerate(selected):
        image = _imread(Path(row["image"]), cv2.IMREAD_COLOR)
        mask = _imread(Path(row["mask"]), cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None:
            continue
        ratio = float((mask == class_index).mean())
        pair = _pair(image, mask, class_index, color_bgr, width, height)
        row_i, col_i = divmod(position, columns)
        x = gap + col_i * (width * 2 + gap + gap)
        y = header + row_i * (height + caption + gap)
        sheet.paste(Image.fromarray(cv2.cvtColor(pair, cv2.COLOR_BGR2RGB)), (x, y))
        draw.text(
            (x, y + height + 4),
            f"S-{position + 1:02d}  {row['slide_id']}  {ratio:.1%}",
            fill=(40, 40, 40),
            font=small_font,
        )
    sheet.save(out_path)


def build_pdf(sheets, out_path, questions_path):
    doc = pymupdf.open()
    cover = doc.new_page(width=595, height=842)
    text = (
        "稀有类标注核查表（v2 17 类）\n\n"
        "用途：确认稀有矿物的标注是否正确，以及哪些类别在薄片上本来就难分。\n\n"
        "怎么看：每页左侧是原图，右侧是把该类矿物的标注区域涂成彩色的版本。\n\n"
        "每张图请四选一：\n"
        "  正确：标注区域确实是该矿物\n"
        "  标错：区域是别的矿物，或根本不该标\n"
        "  边界差：类别对，但边界明显不准\n"
        "  不可辨：这张图上无法可靠区分\n\n"
        "回答格式示例：\n"
        "  S-01 硬石膏 003(-)：标错。实际是方解石脉。\n"
        "  S-02 硬石膏 012(+)：不可辨。颗粒太细，需要更高倍数。\n\n"
        "时间：请在 12-06 前返回；只需回答每页下方注明的 S-编号。\n"
    )
    cover.insert_textbox(
        pymupdf.Rect(50, 50, 545, 800), text, fontname="china-s", fontsize=12, lineheight=1.5
    )
    for key, sheet_path in sheets:
        with Image.open(sheet_path) as sheet_image:
            scale = 1400 / sheet_image.width
            resized = sheet_image.convert("RGB").resize(
                (1400, max(1, round(sheet_image.height * scale))),
                Image.LANCZOS,
            )
        buffer = io.BytesIO()
        resized.save(buffer, format="JPEG", quality=82)
        data = buffer.getvalue()
        width, height = resized.size
        page = doc.new_page(width=width, height=height + 90)
        page.insert_image(pymupdf.Rect(0, 0, width, height), stream=data)
        question = CLASS_QUESTIONS.get(key, "")
        page.insert_textbox(
            pymupdf.Rect(20, height + 10, width - 20, height + 85),
            f"提问：{question}\n回答：",
            fontname="china-s",
            fontsize=11,
        )
    doc.save(out_path)

    lines = ["# 稀有类标注核查 · 给地质同学的问题", ""]
    lines.append("每类请看 PDF 对应页，按 S-编号四选一（正确/标错/边界差/不可辨），并补一句理由。")
    lines.append("")
    for key in ORDER:
        lines.append(f"## {ZH_NAMES.get(key, key)}（{key}）")
        lines.append("")
        lines.append(CLASS_QUESTIONS.get(key, ""))
        lines.append("")
    questions_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", default=Path("data/processed_v2"), type=Path)
    parser.add_argument("--out-dir", default=Path("docs/label-audit"), type=Path)
    parser.add_argument("--max-per-class", default=6, type=int)
    args = parser.parse_args()

    class_names = json.loads(
        (args.processed_dir / "class_names.json").read_text(encoding="utf-8")
    )
    rows = list(csv.DictReader((args.processed_dir / "manifest.csv").open(encoding="utf-8")))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sheets = []
    for key in ORDER:
        if key not in class_names:
            continue
        index = class_names.index(key)
        color_bgr = PALETTE_BGR[index % len(PALETTE_BGR)]
        path = args.out_dir / f"audit_{key}.png"
        build_sheet(key, rows, index, color_bgr, class_names, path, args.max_per_class)
        sheets.append((key, path))
        print(f"sheet {path}")

    build_pdf(sheets, args.out_dir / "label-audit.pdf", args.out_dir / "questions.md")
    print(f"pdf {args.out_dir / 'label-audit.pdf'}")


if __name__ == "__main__":
    main()
