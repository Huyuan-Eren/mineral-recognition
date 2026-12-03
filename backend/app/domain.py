from dataclasses import dataclass, field

import numpy as np


@dataclass
class QualityReport:
    ok: bool
    warnings: list[str] = field(default_factory=list)


@dataclass
class SegmentationResult:
    mask: np.ndarray
    class_names: list[str]
    confidence: np.ndarray | None = None


@dataclass
class RockVerdict:
    name: str
    confidence: float
    rule_trace: list[str]


@dataclass
class MineralCard:
    key: str
    name_zh: str
    name_en: str
    formula: str
    hardness: str
    cleavage: str
    luster: str
    optical: str
    occurrence: str
