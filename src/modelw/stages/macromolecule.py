"""Summary, gaps, size, ligand contacts and C-alpha alignment (first model only)."""

import json

import numpy as np
from Bio.Align import PairwiseAligner
from Bio.PDB import MMCIFIO, PDBIO, NeighborSearch, Superimposer
from Bio.PDB.PDBExceptions import PDBIOException
from Bio.SeqUtils import seq1

from ..models import Metric
from ..pipeline import Output, Stage

CONTACT_CUTOFF = 4.5
LARGE_STRUCTURE = 50_000


def _category(residue):
    flag = residue.id[0]
    if flag == " ":
        return "polymer"
    if flag == "W":
        return "water"
    # Modified residues (e.g. MSE) are HETATM records but part of the chain.
    if all(a in residue for a in ("N", "CA", "C")) or all(a in residue for a in ("P", "C1'")):
        return "polymer"
    return "ligand"


def _residues(model, category):
    return [r for chain in model for r in chain if _category(r) == category]


def _label(residue):
    number, insertion = residue.id[1], residue.id[2].strip()
    return f"{residue.get_parent().id}:{residue.resname}{number}{insertion}"


def _save(bio, directory, stem, fmt):
    """Write in the source format, falling back to mmCIF when PDB cannot hold it."""
    if fmt == "pdb":
        writer = PDBIO()
        writer.set_structure(bio)
        try:
            writer.save(str(directory / f"{stem}.pdb"))
            return f"{stem}.pdb"
        except PDBIOException:
            (directory / f"{stem}.pdb").unlink(missing_ok=True)
    writer = MMCIFIO()
    writer.set_structure(bio)
    writer.save(str(directory / f"{stem}.cif"))
    return f"{stem}.cif"


def summary(structure, context):
    models = list(structure.bio)
    model = models[0]
    atoms = sum(1 for _ in model.get_atoms())
    out = Output()
    if len(models) > 1:
        out.warnings.append(f"{len(models)} models present; only the first is analyzed")
    if atoms > LARGE_STRUCTURE:
        out.warnings.append(f"large structure ({atoms} atoms); analysis may be slow")
    chains = {
        chain.id: sum(1 for r in chain if _category(r) == "polymer") for chain in model
    }
    out.metrics = [
        Metric("atoms", "Atoms", atoms, "count"),
        Metric("chains", "Chains", len(chains), "count"),
        Metric("residues_per_chain", "Residues per chain", chains, "count", "author numbering"),
        Metric("polymer_residues", "Polymer residues", sum(chains.values()), "count"),
        Metric("ligands", "Ligands", [_label(r) for r in _residues(model, "ligand")]),
        Metric("waters", "Waters", len(_residues(model, "water")), "count"),
    ]
    out.files = [_save(structure.bio, context.out_dir, "structure", structure.source_format)]
    return out


def gaps(structure, context):
    model = next(iter(structure.bio))
    jumps = []
    for chain in model:
        numbers = [r.id[1] for r in chain if _category(r) == "polymer"]
        for before, after in zip(numbers, numbers[1:]):
            if after - before > 1:
                jumps.append({"chain": chain.id, "after": before, "before": after})
    declared = structure.meta.get("missing_residues")
    path = context.out_dir / "gaps.json"
    path.write_text(json.dumps({"numbering_gaps": jumps, "declared_missing": declared}, indent=2))
    note = "residues the file declares as unobserved"
    return Output(
        metrics=[
            Metric("numbering_gaps", "Numbering gaps", len(jumps), "count",
                   "jumps in residue numbers; not proof of missing residues"),
            Metric("missing_residues", "Declared missing residues",
                   None if declared is None else len(declared), "count", note),
        ],
        files=[path.name],
    )


def radius_of_gyration(structure, context):
    model = next(iter(structure.bio))
    atoms = [a for chain in model for r in chain if _category(r) != "water" for a in r]
    if not atoms:
        raise ValueError("no non-water atoms")
    coords = np.array([a.coord for a in atoms], dtype=float)
    masses = np.array([a.mass if a.mass and a.mass > 0 else 12.011 for a in atoms], dtype=float)
    center = (coords * masses[:, None]).sum(axis=0) / masses.sum()
    value = float(np.sqrt((masses * ((coords - center) ** 2).sum(axis=1)).sum() / masses.sum()))
    return Output(metrics=[Metric("rg", "Radius of gyration", round(value, 3), "Å", "mass-weighted")])


def ligand_contacts(structure, context):
    model = next(iter(structure.bio))
    ligands = _residues(model, "ligand")
    polymer = [a for r in _residues(model, "polymer") for a in r if a.element != "H"]
    contacts = {}
    if ligands and polymer:
        search = NeighborSearch(polymer)
        for ligand in ligands:
            near = {}
            for atom in ligand:
                if atom.element == "H":
                    continue
                for other in search.search(atom.coord, CONTACT_CUTOFF):
                    residue = other.get_parent()
                    distance = float(np.linalg.norm(atom.coord - other.coord))
                    key = _label(residue)
                    near[key] = min(distance, near.get(key, distance))
            contacts[_label(ligand)] = {k: round(v, 3) for k, v in sorted(near.items())}
    path = context.out_dir / "contacts.json"
    path.write_text(json.dumps({"cutoff_angstrom": CONTACT_CUTOFF, "contacts": contacts}, indent=2))
    total = sum(len(v) for v in contacts.values())
    note = f"within {CONTACT_CUTOFF} Å" if ligands else "no ligands found"
    return Output(
        metrics=[Metric("ligand_contacts", "Ligand contact residues", total, "count", note)],
        files=[path.name],
    )


def _trace(model):
    """Per chain: [(one-letter code, C-alpha atom)] in file order."""
    chains = {}
    for chain in model:
        items = [
            (seq1(r.resname, custom_map={"MSE": "M"}), r["CA"])
            for r in chain
            if _category(r) == "polymer" and "CA" in r
        ]
        if items:
            chains[chain.id] = items
    return chains


def _pairs(mobile, target):
    aligner = PairwiseAligner(mode="global", match_score=2, mismatch_score=-1,
                              open_gap_score=-10, extend_gap_score=-0.5)
    a, b = "".join(x for x, _ in mobile), "".join(x for x, _ in target)
    blocks = aligner.align(a, b)[0].aligned
    for (start_a, end_a), (start_b, end_b) in zip(*blocks):
        for i, j in zip(range(start_a, end_a), range(start_b, end_b)):
            yield mobile[i], target[j]


def align(structure, context):
    reference = context.reference
    if reference is None or reference.bio is None:
        raise ValueError(f"reference unusable: {getattr(reference, 'error', 'not a structure')}")
    mobile = _trace(next(iter(structure.bio)))
    target = _trace(next(iter(reference.bio)))
    shared = [c for c in mobile if c in target]
    chain_pairs = [(c, c) for c in shared] or list(zip(mobile, target))
    pairs = [p for m, t in chain_pairs for p in _pairs(mobile[m], target[t])]
    if len(pairs) < 3:
        raise ValueError("fewer than 3 matching C-alpha atoms (protein chains are required)")
    superimposer = Superimposer()
    superimposer.set_atoms([t[1] for _, t in pairs], [m[1] for m, _ in pairs])
    moved = structure.bio.copy()
    superimposer.apply([a for r in moved.get_residues() for a in r.get_unpacked_list()])
    identity = 100 * sum(m[0] == t[0] for m, t in pairs) / len(pairs)
    return Output(
        metrics=[
            Metric("rmsd", "C-alpha RMSD", round(float(superimposer.rms), 4), "Å",
                   "all matched residues; no outlier rejection"),
            Metric("aligned_residues", "Aligned residues", len(pairs), "count"),
            Metric("sequence_identity", "Sequence identity", round(identity, 1), "%"),
            Metric("chain_pairs", "Chains paired", [f"{m}->{t}" for m, t in chain_pairs]),
        ],
        files=[_save(moved, context.out_dir, "aligned", structure.source_format)],
    )


STAGES = [
    Stage("summary", summary),
    Stage("gaps", gaps, ("summary",)),
    Stage("radius_of_gyration", radius_of_gyration, ("summary",)),
    Stage("ligand_contacts", ligand_contacts, ("summary",)),
]
ALIGN = Stage("align", align, ("summary",))
