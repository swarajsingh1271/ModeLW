"""Records shared by the parsers, the pipeline and the exporter."""

from dataclasses import dataclass, field
from typing import Any

SMALL = "small_molecule"
MACRO = "macromolecule"
SEQUENCE = "sequence"


@dataclass
class Structure:
    name: str
    kind: str
    source_format: str
    mol: Any = None  # RDKit Mol (small molecules)
    bio: Any = None  # Biopython Structure (macromolecules)
    sequence: str = ""
    seq_type: str = ""
    meta: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)
    error: str | None = None  # set when this entry could not be parsed


@dataclass
class Metric:
    key: str
    label: str
    value: Any  # None means unavailable; see note
    unit: str = ""
    note: str = ""


@dataclass
class StageResult:
    name: str
    status: str  # "ok", "failed" or "skipped"
    metrics: list = field(default_factory=list)
    files: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    duration_s: float = 0.0
    error: str | None = None
