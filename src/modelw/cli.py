"""Command line: modelw run <input> --out <dir>."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .export import folder_name, structure_record, write_result
from .inputs import InputError, load
from .models import SMALL
from .pipeline import Context, run_pipeline
from .stages import stages_for


def analyze(job):
    """Run one structure. Top-level so worker processes can receive it."""
    index, structure, out_dir, options, reference = job
    folder = folder_name(index, structure.name)
    if structure.error:
        return structure_record(structure, folder, [])
    directory = Path(out_dir) / folder
    directory.mkdir(parents=True, exist_ok=True)
    context = Context(directory, options["conformers"], options["seed"], reference)
    stages = stages_for(structure.kind, reference is not None)
    return structure_record(structure, folder, run_pipeline(structure, stages, context))


def run(source, out_dir, *, reference=None, charge=0, seq_type=None, conformers=10,
        seed=42, workers=4, max_molecules=500):
    """Analyze an input and write result.json. Returns (path, records)."""
    structures = load(source, charge=charge, seq_type=seq_type, max_molecules=max_molecules)
    target = load(reference)[0] if reference else None
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    options = {"charge": charge, "conformers": conformers, "seed": seed}
    jobs = [(i, s, str(out_dir), options, target) for i, s in enumerate(structures, 1)]
    parallel = workers > 1 and len(jobs) > 1 and all(s.kind == SMALL for s in structures)
    if parallel:
        with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
            records = list(pool.map(analyze, jobs))
    else:
        records = [analyze(job) for job in jobs]
    return write_result(out_dir, records, options), records


def _positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(prog="modelw")
    command = parser.add_subparsers(dest="command", required=True).add_parser(
        "run", help="analyze a structure, sequence, SMILES or InChI")
    command.add_argument("input", help="file path, SMILES or InChI")
    command.add_argument("--out", required=True, help="output folder")
    command.add_argument("--reference", help="structure to align a PDB/mmCIF input to")
    command.add_argument("--charge", type=int, default=0, help="total charge for XYZ input")
    command.add_argument("--seq-type", choices=["protein", "DNA", "RNA"])
    command.add_argument("--conformers", type=_positive, default=10)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--workers", type=_positive, default=4)
    command.add_argument("--max-molecules", type=_positive, default=500)
    args = parser.parse_args(argv)
    try:
        path, records = run(
            args.input, args.out, reference=args.reference, charge=args.charge,
            seq_type=args.seq_type, conformers=args.conformers, seed=args.seed,
            workers=args.workers, max_molecules=args.max_molecules)
    except (InputError, OSError, UnicodeDecodeError) as exc:
        print(f"modelw: {exc}", file=sys.stderr)
        return 2
    failed = [r for r in records if r["status"] == "failed"]
    print(f"{len(records) - len(failed)}/{len(records)} succeeded -> {path}")
    for record in failed:
        reasons = record["error"] or "; ".join(
            f"{s['name']}: {s['error']}" for s in record["stages"] if s["status"] == "failed")
        print(f"  {record['name']}: {reasons}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
