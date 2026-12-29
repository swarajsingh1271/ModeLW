"""Descriptors, 2D drawing, conformers and conformer RMSD."""

from rdkit import Chem
from rdkit.Chem import AllChem, Crippen, Descriptors, rdMolAlign, rdMolDescriptors
from rdkit.Chem.Draw import rdMolDraw2D

from ..models import Metric
from ..pipeline import Output, Stage


def validate(structure, context):
    mol = structure.mol
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError("molecule has no atoms")
    out = Output()
    if len(Chem.GetMolFrags(mol)) > 1:
        out.warnings.append("molecule has several disconnected fragments")
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    unassigned = sum(1 for _, label in centers if label == "?")
    if unassigned and not structure.meta.get("has_3d"):
        out.warnings.append(f"{unassigned} stereocenter(s) unspecified; conformers may mix isomers")
    out.metrics = [
        Metric("formula", "Formula", rdMolDescriptors.CalcMolFormula(mol)),
        Metric("heavy_atoms", "Heavy atoms", mol.GetNumHeavyAtoms()),
    ]
    return out


def descriptors(structure, context):
    mol = structure.mol
    values = [
        ("mw", "Molecular weight", Descriptors.MolWt(mol), "g/mol"),
        ("exact_mass", "Exact mass", Descriptors.ExactMolWt(mol), "Da"),
        ("logp", "LogP (Crippen)", Crippen.MolLogP(mol), ""),
        ("tpsa", "TPSA", rdMolDescriptors.CalcTPSA(mol), "Å²"),
        ("hbd", "H-bond donors", rdMolDescriptors.CalcNumHBD(mol), "count"),
        ("hba", "H-bond acceptors", rdMolDescriptors.CalcNumHBA(mol), "count"),
        ("rotatable_bonds", "Rotatable bonds", rdMolDescriptors.CalcNumRotatableBonds(mol), "count"),
        ("rings", "Rings", rdMolDescriptors.CalcNumRings(mol), "count"),
        ("aromatic_rings", "Aromatic rings", rdMolDescriptors.CalcNumAromaticRings(mol), "count"),
        ("formal_charge", "Formal charge", Chem.GetFormalCharge(mol), "e"),
    ]
    return Output(
        metrics=[
            Metric(k, label, round(v, 4) if isinstance(v, float) else v, unit)
            for k, label, v, unit in values
        ]
    )


def depict_2d(structure, context):
    mol = Chem.RemoveHs(Chem.Mol(structure.mol))
    mol.RemoveAllConformers()  # draw a fresh flat layout
    drawer = rdMolDraw2D.MolDraw2DSVG(400, 300)
    rdMolDraw2D.PrepareAndDrawMolecule(drawer, mol)
    drawer.FinishDrawing()
    path = context.out_dir / "structure_2d.svg"
    path.write_text(drawer.GetDrawingText())
    return Output(files=[path.name])


def _optimize(mol):
    """Return (force field name, [(not_converged, energy), ...])."""
    if AllChem.MMFFHasAllMoleculeParams(mol):
        return "MMFF94", AllChem.MMFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=1000)
    if AllChem.UFFHasAllMoleculeParams(mol):
        return "UFF", AllChem.UFFOptimizeMoleculeConfs(mol, numThreads=1, maxIters=1000)
    return None, []


def _embed(mol, count, seed):
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    ids = list(AllChem.EmbedMultipleConfs(mol, count, params))
    if not ids:
        params.useRandomCoords = True
        ids = list(AllChem.EmbedMultipleConfs(mol, count, params))
    if not ids:
        raise ValueError("could not generate any 3D conformer")
    return ids


def conformers(structure, context):
    out = Output()
    if structure.meta.get("has_3d"):
        mol = Chem.Mol(structure.mol)
        ids, energies, field_name, source = [mol.GetConformer().GetId()], [None], None, "input file"
    else:
        mol = Chem.AddHs(Chem.Mol(structure.mol))
        mol.RemoveAllConformers()
        ids = _embed(mol, context.conformers, context.seed)
        field_name, results = _optimize(mol)
        source = "ETKDGv3"
        if field_name is None:
            out.warnings.append("no force-field parameters; conformers are not optimized")
            energies = [None] * len(ids)
        else:
            energies = [energy for _, energy in results]
            unconverged = sum(1 for flag, _ in results if flag != 0)
            if unconverged:
                out.warnings.append(f"{unconverged} conformer(s) did not converge")
    order = sorted(range(len(ids)), key=lambda i: (energies[i] is None, energies[i] or 0.0))
    path = context.out_dir / "conformers.sdf"
    with Chem.SDWriter(str(path)) as writer:
        for i in order:
            if energies[i] is not None:
                mol.SetProp("energy_kcal_mol", f"{energies[i]:.4f}")
            writer.write(mol, confId=ids[i])
    context.data["mol3d"] = mol
    context.data["conformer_ids"] = [ids[i] for i in order]
    best = energies[order[0]]
    spread = None if best is None else round(energies[order[-1]] - best, 4)
    out.files = [path.name]
    out.metrics = [
        Metric("conformers", "Conformers", len(ids), "count"),
        Metric("coordinate_source", "Coordinate source", source),
        Metric("force_field", "Force field", field_name or "none"),
        Metric("energy_min", "Lowest energy", None if best is None else round(best, 4), "kcal/mol"),
        Metric("energy_range", "Energy range", spread, "kcal/mol"),
    ]
    return out


def conformer_rmsd(structure, context):
    ids = context.data["conformer_ids"]
    if len(ids) < 2:
        note = "needs at least two conformers"
        return Output(metrics=[Metric("rmsd_max", "Max RMSD to best", None, "Å", note)])
    heavy = Chem.RemoveHs(Chem.Mol(context.data["mol3d"]))  # a copy: RMSD moves atoms
    values = [rdMolAlign.GetBestRMS(heavy, heavy, i, ids[0], maxMatches=1000) for i in ids[1:]]
    return Output(
        metrics=[
            Metric("rmsd_mean", "Mean RMSD to best", round(sum(values) / len(values), 4), "Å"),
            Metric("rmsd_max", "Max RMSD to best", round(max(values), 4), "Å"),
        ]
    )


STAGES = [
    Stage("validate", validate),
    Stage("descriptors", descriptors, ("validate",)),
    Stage("depict_2d", depict_2d, ("validate",)),
    Stage("conformers", conformers, ("validate",)),
    Stage("conformer_rmsd", conformer_rmsd, ("conformers",)),
]
