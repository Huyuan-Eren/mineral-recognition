import argparse
import csv
import html
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

API = "https://commons.wikimedia.org/w/api.php"
UA = "MineralRecognitionCourseProject/1.0 (educational use)"

MINERALS = {
    "pyrite": "pyrite",
    "chalcopyrite": "chalcopyrite",
    "galena": "galena",
    "sphalerite": "sphalerite",
    "magnetite": "magnetite",
    "hematite": "hematite",
}
QUERIES = [
    "{name} reflected light",
    "{name} ore microscopy",
    "{name} polished section",
    "{name} 反射光",
]
ALLOWED = ("cc by", "cc0", "public domain", "pd-", "cc-by")


def _get(params: dict) -> dict:
    url = API + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                data = json.loads(response.read().decode("utf-8"))
            time.sleep(0.4)
            return data
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def _clean(text: str) -> str:
    return re.sub(r"<[^>]+>", "", html.unescape(text or "")).strip()


def _allowed(license_name: str) -> bool:
    low = (license_name or "").lower()
    return any(token in low for token in ALLOWED)


def search_titles(query: str, limit: int) -> list[str]:
    data = _get(
        {
            "action": "query",
            "list": "search",
            "srsearch": query,
            "srnamespace": 6,
            "srlimit": limit,
            "format": "json",
        }
    )
    return [item["title"] for item in data.get("query", {}).get("search", [])]


def image_info(titles: list[str], thumb_width: int) -> list[dict]:
    data = _get(
        {
            "action": "query",
            "titles": "|".join(titles),
            "prop": "imageinfo",
            "iiprop": "url|extmetadata|mime|size",
            "iiurlwidth": thumb_width,
            "format": "json",
        }
    )
    results = []
    for page in data.get("query", {}).get("pages", {}).values():
        info = (page.get("imageinfo") or [{}])[0]
        meta = info.get("extmetadata", {})
        license_name = _clean(meta.get("LicenseShortName", {}).get("value", ""))
        results.append(
            {
                "title": page.get("title", ""),
                "url": info.get("url", ""),
                "thumb": info.get("thumburl", ""),
                "mime": info.get("mime", ""),
                "width": info.get("width", 0),
                "license": license_name,
                "author": _clean(meta.get("Artist", {}).get("value", "")),
                "page": info.get("descriptionurl", ""),
            }
        )
    return results


def download(url: str, path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                path.write_bytes(response.read())
            time.sleep(0.4)
            return
        except urllib.error.HTTPError as error:
            if error.code != 429 or attempt == 3:
                raise
            time.sleep(6 * (attempt + 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=Path("data/ore_public"), type=Path)
    parser.add_argument("--per-query", default=15, type=int)
    parser.add_argument("--thumb-width", default=800, type=int)
    args = parser.parse_args()

    thumbs_dir = args.out / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    rows: list[dict] = []

    for key, name in MINERALS.items():
        titles: list[str] = []
        for template in QUERIES:
            titles.extend(search_titles(template.format(name=name), args.per_query))
        titles = list(dict.fromkeys(titles))[:40]
        for start in range(0, len(titles), 20):
            for item in image_info(titles[start : start + 20], args.thumb_width):
                if item["title"] in seen or item["mime"] not in ("image/jpeg", "image/png"):
                    continue
                if not item["thumb"] or not _allowed(item["license"]):
                    continue
                seen.add(item["title"])
                suffix = ".jpg" if item["mime"] == "image/jpeg" else ".png"
                filename = f"{key}_{len(rows):03d}{suffix}"
                try:
                    download(item["thumb"], thumbs_dir / filename)
                except Exception as error:
                    print("skip", item["title"], error)
                    continue
                rows.append(
                    {
                        "mineral": key,
                        "file": f"thumbs/{filename}",
                        "title": item["title"],
                        "license": item["license"],
                        "author": item["author"],
                        "page": item["page"],
                        "image_url": item["url"],
                    }
                )
                print(key, filename, item["license"])

    manifest = args.out / "candidates.csv"
    with manifest.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)

    cards = []
    for row in rows:
        cards.append(
            f"""<figure><img src="{row['file']}" loading="lazy">
<figcaption><b>{row['mineral']}</b> · {html.escape(row['title'])}<br>
{html.escape(row['license'])} · {html.escape(row['author'])}<br>
<a href="{row['page']}" target="_blank">来源页</a></figcaption></figure>"""
        )
    page = """<!doctype html><meta charset="utf-8"><title>ore candidates</title>
<style>body{font-family:sans-serif;margin:20px}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:16px}
figure{margin:0;border:1px solid #ddd;padding:8px}img{width:100%;height:200px;object-fit:cover}
figcaption{font-size:12px;line-height:1.5}</style>
<h1>金属矿物公开图候选（演示域）</h1>
<p>只收反射光镜下图像；请人工检查是否为镜下反射光，并确认矿物名与许可证。选中的图记下文件名，后续导入 LabelMe。</p>
<main>""" + "\n".join(cards) + "</main>"
    (args.out / "report.html").write_text(page, encoding="utf-8")
    print("rows", len(rows), "manifest", manifest, "report", args.out / "report.html")


if __name__ == "__main__":
    main()
