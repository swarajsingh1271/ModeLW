import pytest
from rdkit import Chem

from conftest import metric, stage
from modelw.inputs import InputError, load

ASPIRIN = "CC(=O)Oc1ccccc1C(=O)O"


def test_aspirin_values(analyze):
    (record,), out = analyze(ASPIRIN)
    assert record["status"] == "ok"
    assert metric(record, "validate", "formula") == "C9H8O4"
    assert metric(record, "descriptors", "mw") == pytest.approx(180.16, abs=0.01)
    assert (out / stage(record, "depict_2d")["files"][0]).read_text().count("<svg") == 1
    assert metric(record, "conformers", "conformers") == 10


def test_inchi_input(analyze):
    (record,), _ = analyze("InChI=1S/C2H6O/c1-2-3/h3H,2H2,1H3")
    assert metric(record, "validate", "formula") == "C2H6O"


def test_same_seed_same_conformers(tmp_path):
    from modelw.cli import run

    for name in ("a", "b"):
        run("CCCCO", tmp_path / name)
    first, second = (next((tmp_path / n).rglob("conformers.sdf")).read_text() for n in "ab")
    assert first == second


def test_bad_entry_does_not_stop_batch(analyze, tmp_path):
    path = tmp_path / "batch.smi"
    path.write_text("smiles name\nCCO ethanol\nC1CC broken\nc1ccccc1 benzene\n")
    records, _ = analyze(path, workers=2)
    assert [r["status"] for r in records] == ["ok", "failed", "ok"]
    assert [r["name"] for r in records] == ["ethanol", "broken", "benzene"]


def test_csv_and_limit(tmp_path):
    path = tmp_path / "m.csv"
    path.write_text("name,SMILES\na,CCO\nb,CCN\n")
    assert [s.name for s in load(path)] == ["a", "b"]
    with pytest.raises(InputError, match="more than 1"):
        load(path, max_molecules=1)


def test_sdf_keeps_3d_coordinates(analyze, tmp_path):
    (_,), out = analyze("CCO")
    sdf = next(out.rglob("conformers.sdf"))
    one = tmp_path / "one.sdf"
    one.write_text(sdf.read_text().split("$$$$")[0] + "$$$$\n")
    before = Chem.SDMolSupplier(str(one), removeHs=False)[0].GetConformer().GetPositions()
    from modelw.cli import run

    path, (record,) = run(one, tmp_path / "again")
    assert metric(record, "conformers", "coordinate_source") == "input file"
    kept = next(path.parent.rglob("conformers.sdf"))
    after = Chem.SDMolSupplier(str(kept), removeHs=False)[0].GetConformer().GetPositions()
    assert abs(before - after).max() < 1e-3
    assert stage(record, "conformer_rmsd")["metrics"][0]["value"] is None


def test_xyz_bonds_and_charge(analyze, tmp_path):
    path = tmp_path / "water.xyz"
    path.write_text("3\nwater\nO 0 0 0\nH 0.96 0 0\nH -0.24 0.93 0\n")
    (record,), _ = analyze(path)
    assert metric(record, "validate", "formula") == "H2O"
    assert "bonds inferred" in record["warnings"][0]
    assert "could not infer bonds" in load(path, charge=1)[0].error


def test_malformed_files(tmp_path):
    bad = tmp_path / "bad.xyz"
    bad.write_text("not an xyz file\n")
    assert load(bad)[0].error
    mol = tmp_path / "bad.mol"
    mol.write_text("garbage\n")
    assert load(mol)[0].error
    with pytest.raises(InputError, match="file not found"):
        load(tmp_path / "absent.sdf")


def test_failed_stage_skips_dependents():
    from modelw.models import Structure
    from modelw.pipeline import Context, run_pipeline
    from modelw.stages import small_molecule

    empty = Structure("x", "small_molecule", "smiles")
    results = run_pipeline(empty, small_molecule.STAGES, Context(None))
    assert [r.status for r in results] == ["failed"] + ["skipped"] * 4
    assert Chem  # imported
