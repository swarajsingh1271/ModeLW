"""Turn a file or an inline string into Structure records."""

import csv
import warnings
from pathlib import Path

from Bio import SeqIO
from Bio.PDB import MMCIFParser, PDBParser
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from Bio.PDB.parse_pdb_header import parse_pdb_header
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi, rdDetermineBonds

from .models import MACRO, SEQUENCE, SMALL, Structure

RDLogger.DisableLog("rdApp.*")

FASTA_EXT = {".fasta", ".fa", ".faa", ".fna"}
FILE_EXT = FASTA_EXT | {".smi", ".csv", ".sdf", ".mol", ".xyz", ".pdb", ".ent", ".cif", ".mmcif"}


class InputError(ValueError):
    """The input as a whole cannot be used."""


def load(source, *, charge=0, seq_type=None, max_molecules=500):
    """Return a list of Structure records; bad batch entries carry `error`."""
    text = str(source)
    if text.lstrip().startswith(">"):
        import io

        return _fasta(io.StringIO(text), "inline", seq_type, max_molecules)
    path = Path(text).expanduser()
    suffix = path.suffix.lower()
    try:
        is_file = path.is_file()
    except OSError:  # a long SMILES string is not a valid file name
        is_file = False
    if not is_file:
        if suffix in FILE_EXT:
            raise InputError(f"file not found: {path}")
        if text.startswith("InChI="):
            return [_from_inchi(text, "molecule")]
        return [_from_smiles(text.strip(), "molecule")]
    if suffix not in FILE_EXT:
        raise InputError(f"unsupported file type: {suffix or path.name}")
    if suffix in FASTA_EXT:
        with path.open() as handle:
            return _fasta(handle, path.stem, seq_type, max_molecules)
    if suffix in {".pdb", ".ent", ".cif", ".mmcif"}:
        return [_macromolecule(path, "pdb" if suffix in {".pdb", ".ent"} else "mmcif")]
    reader = {".smi": _smi, ".csv": _csv, ".sdf": _sdf, ".mol": _molfile, ".xyz": _xyz}[suffix]
    records = reader(path, charge) if suffix == ".xyz" else reader(path, max_molecules)
    if not records:
        raise InputError(f"no molecules found in {path.name}")
    return records


def _check_limit(count, limit):
    if count > limit:
        raise InputError(f"input has more than {limit} entries (raise --max-molecules)")


def _bad(name, fmt, message, kind=SMALL):
    return Structure(name, kind, fmt, error=message)


def _from_smiles(smiles, name, fmt="smiles"):
    if not smiles:
        return _bad(name, fmt, "empty SMILES")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raw = Chem.MolFromSmiles(smiles, sanitize=False)
        if raw is None:
            return _bad(name, fmt, f"SMILES syntax error: {smiles!r}")
        try:
            Chem.SanitizeMol(raw)
        except Exception as exc:
            return _bad(name, fmt, f"invalid chemistry: {exc}")
        return _bad(name, fmt, f"could not read SMILES: {smiles!r}")
    return Structure(name, SMALL, fmt, mol=mol)


def _from_inchi(text, name):
    mol = inchi.MolFromInchi(text.strip())
    if mol is None:
        return _bad(name, "inchi", "invalid InChI")
    return Structure(name, SMALL, "inchi", mol=mol)


def _line_notation(text, name):
    if text.startswith("InChI="):
        return _from_inchi(text, name)
    return _from_smiles(text, name)


def _smi(path, limit):
    records = []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        parts = line.split(maxsplit=1)
        if not parts or parts[0].startswith("#"):
            continue
        if not records and parts[0].lower() == "smiles":
            continue
        name = parts[1].strip() if len(parts) > 1 else f"line{number}"
        records.append(_line_notation(parts[0], name))
        _check_limit(len(records), limit)
    return records


def _csv(path, limit):
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = {c.strip().lower(): c for c in reader.fieldnames or []}
        source = columns.get("smiles") or columns.get("inchi")
        if not source:
            raise InputError("CSV needs a 'smiles' or 'inchi' column")
        label = columns.get("name") or columns.get("id")
        records = []
        for number, row in enumerate(reader, 2):
            name = ((row.get(label) or "") if label else "").strip() or f"row{number}"
            records.append(_line_notation((row.get(source) or "").strip(), name))
            _check_limit(len(records), limit)
    return records


def _from_block_mol(mol, name, fmt):
    if mol is None:
        return _bad(name, fmt, "unreadable or chemically invalid molecule block")
    has_3d = False
    if mol.GetNumConformers():
        conformer = mol.GetConformer()
        has_3d = conformer.Is3D() and bool(abs(conformer.GetPositions()[:, 2]).max() > 1e-3)
    title = mol.GetProp("_Name").strip() if mol.HasProp("_Name") else ""
    return Structure(title or name, SMALL, fmt, mol=mol, meta={"has_3d": has_3d})


def _sdf(path, limit):
    records = []
    for number, mol in enumerate(Chem.SDMolSupplier(str(path), removeHs=False), 1):
        records.append(_from_block_mol(mol, f"{path.stem}_{number}", "sdf"))
        _check_limit(len(records), limit)
    return records


def _molfile(path, limit):
    return [_from_block_mol(Chem.MolFromMolFile(str(path), removeHs=False), path.stem, "mol")]


def _xyz(path, charge):
    name = path.stem
    lines = path.read_text().splitlines()
    mol = Chem.MolFromXYZFile(str(path))
    if mol is None:
        return [_bad(name, "xyz", "unreadable XYZ file")]
    try:
        rdDetermineBonds.DetermineBonds(mol, charge=charge, maxIterations=100_000)
        Chem.SanitizeMol(mol)
    except Exception as exc:
        return [_bad(name, "xyz", f"could not infer bonds with total charge {charge}: {exc}")]
    record = Structure(name, SMALL, "xyz", mol=mol, meta={"has_3d": True})
    record.warnings.append(f"bonds inferred from coordinates (total charge {charge})")
    if any(line.strip() for line in lines[int(lines[0]) + 2 :]):
        record.warnings.append("only the first frame of the XYZ file was read")
    return [record]


def _macromolecule(path, fmt):
    parser = (PDBParser if fmt == "pdb" else MMCIFParser)(QUIET=False)
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            bio = parser.get_structure(path.stem, str(path))
        if next(bio.get_atoms(), None) is None:
            raise InputError("no atoms found")
    except Exception as exc:
        return _bad(path.stem, fmt, f"could not parse {path.name}: {exc}", MACRO)
    record = Structure(path.stem, MACRO, fmt, bio=bio)
    record.warnings += [str(w.message).strip() for w in caught[:5]]
    if len(caught) > 5:
        record.warnings.append(f"{len(caught) - 5} further parser warnings not shown")
    try:
        record.meta["missing_residues"] = _missing_residues(path, fmt)
    except Exception as exc:
        record.meta["missing_residues"] = None
        record.warnings.append(f"missing-residue records could not be read: {exc}")
    return record


def _missing_residues(path, fmt):
    """Residues the file itself declares as unobserved (first model)."""
    if fmt == "pdb":
        found = parse_pdb_header(str(path)).get("missing_residues", [])
        return [
            {"chain": r["chain"], "number": r["ssseq"], "name": r["res_name"]}
            for r in found
            if r.get("model") in (None, 1)
        ]
    data = MMCIF2Dict(str(path))
    prefix = "_pdbx_unobs_or_zero_occ_residues."
    names = data.get(prefix + "auth_comp_id", [])
    chains = data.get(prefix + "auth_asym_id", [])
    numbers = data.get(prefix + "auth_seq_id", [])
    models = data.get(prefix + "PDB_model_num", ["1"] * len(names))
    polymer = data.get(prefix + "polymer_flag", ["Y"] * len(names))
    return [
        {"chain": c, "number": int(n), "name": r}
        for r, c, n, m, p in zip(names, chains, numbers, models, polymer)
        if m == "1" and p == "Y"
    ]


def _guess_seq_type(sequence):
    letters = set(sequence)
    if letters <= set("ACGTN"):
        return "DNA"
    if letters <= set("ACGUN"):
        return "RNA"
    return "protein"


def _fasta(handle, stem, seq_type, limit):
    records = []
    try:
        for number, entry in enumerate(SeqIO.parse(handle, "fasta-blast"), 1):
            name = entry.id or f"{stem}_{number}"
            sequence = str(entry.seq).upper().rstrip("*")
            if not sequence or not sequence.isalpha():
                records.append(_bad(name, "fasta", "empty or non-letter sequence", SEQUENCE))
            else:
                kind = seq_type or _guess_seq_type(sequence)
                record = Structure(name, SEQUENCE, "fasta", sequence=sequence, seq_type=kind)
                if not seq_type:
                    record.warnings.append(f"sequence type guessed as {kind}")
                records.append(record)
            _check_limit(len(records), limit)
    except ValueError as exc:
        raise InputError(f"could not read FASTA: {exc}") from exc
    if not records:
        raise InputError("no FASTA records found")
    return records
