import re


def slide_id(stem: str) -> str:
    cleaned = re.sub(r"[\(（][\+\-][\)）]$", "", stem)
    numeric = re.match(r"^(\d+-\d+)", cleaned)
    if numeric:
        return numeric.group(1)
    chinese = re.match(r"^(.*?)\d+[-_]\d+$", cleaned)
    if chinese:
        return chinese.group(1)
    return cleaned
