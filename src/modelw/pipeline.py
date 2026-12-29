"""Run analysis stages in order, skipping those whose requirements failed."""

import time
from dataclasses import dataclass, field
from pathlib import Path

from .models import StageResult


@dataclass
class Context:
    out_dir: Path
    conformers: int = 10
    seed: int = 42
    reference: object = None  # Structure to align macromolecules to
    data: dict = field(default_factory=dict)  # passed between stages


@dataclass
class Output:
    metrics: list = field(default_factory=list)
    files: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


@dataclass(frozen=True)
class Stage:
    name: str
    run: object  # (Structure, Context) -> Output
    requires: tuple = ()


def run_pipeline(structure, stages, context):
    results, succeeded = [], set()
    for stage in stages:
        missing = [name for name in stage.requires if name not in succeeded]
        if missing:
            results.append(
                StageResult(stage.name, "skipped", error=f"requires: {', '.join(missing)}")
            )
            continue
        start = time.perf_counter()
        try:
            out = stage.run(structure, context)
            result = StageResult(stage.name, "ok", out.metrics, out.files, out.warnings)
            succeeded.add(stage.name)
        except Exception as exc:
            result = StageResult(stage.name, "failed", error=f"{type(exc).__name__}: {exc}")
        result.duration_s = round(time.perf_counter() - start, 4)
        results.append(result)
    return results
