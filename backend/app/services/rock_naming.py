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
