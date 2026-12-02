import pytest

from backend.app.services.rock_naming import (
    DEFAULT_RULES_PATH,
    classify_rock,
    load_rules,
)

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


def test_default_rules_match_dataset_class_keys():
    rules = load_rules(DEFAULT_RULES_PATH)
    verdict = classify_rock({"quartz": 0.45, "plagioclase": 0.2}, rules)
    assert verdict.name == "长石石英砂岩（推测）"
    assert verdict.confidence == pytest.approx(0.65)
