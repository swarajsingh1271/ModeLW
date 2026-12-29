"""Output folders and result.json, the contract with the UI."""

import json
import re
from dataclasses import asdict

from . import __version__

SCHEMA_VERSION = 1


def folder_name(index, name):
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._")[:60]
    return f"{index:04d}_{safe or 'structure'}"


def structure_record(structure, folder, results):
    stages = [asdict(r) for r in results]
    for stage in stages:
        stage["files"] = [f"{folder}/{f}" for f in stage["files"]]
    failed = structure.error or any(r.status == "failed" for r in results)
    return {
        "name": structure.name,
        "kind": structure.kind,
        "source_format": structure.source_format,
        "status": "failed" if failed else "ok",
        "error": structure.error,
        "warnings": structure.warnings,
        "stages": stages,
    }


def write_result(out_dir, records, options):
    document = {
        "schema_version": SCHEMA_VERSION,
        "modelw_version": __version__,
        "options": options,
        "structures": records,
    }
    path = out_dir / "result.json"
    path.write_text(json.dumps(document, indent=2, ensure_ascii=False, allow_nan=False))
    return path
