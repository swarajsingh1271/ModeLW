import json

import numpy as np
import pytest
from Bio.PDB import MMCIFIO, PDBParser

from conftest import atom_lines, hetatm, metric, stage, xyz_of


@pytest.fixture
def complex_pdb(tmp_path, peptide):
    near = xyz_of(atom_lines(peptide)[0]) + [3.0, 0.0, 0.0]
    lines = ["REMARK 465 MISSING RESIDUES", "REMARK 465   M RES C SSSEQI",
             "REMARK 465     MET A     0"]
    lines += atom_lines(peptide)
    lines += [hetatm(900, " C1", "LIG", "A", 101, near, "C"),
              hetatm(901, " O", "HOH", "A", 201, near + 20, "O")]
    path = tmp_path / "complex.pdb"
    path.write_text("\n".join(lines) + "\n")
    return path


def test_pdb_summary_and_contacts(analyze, complex_pdb):
    (record,), out = analyze(complex_pdb)
    assert record["status"] == "ok", record
    assert metric(record, "summary", "polymer_residues") == 8
    assert metric(record, "summary", "ligands") == ["A:LIG101"]
    assert metric(record, "summary", "waters") == 1
    assert metric(record, "gaps", "missing_residues") == 1
    assert metric(record, "radius_of_gyration", "rg") > 3
    contacts = json.loads((out / stage(record, "ligand_contacts")["files"][0]).read_text())
    assert "A:GLY1" in contacts["contacts"]["A:LIG101"]


def test_align_to_rotated_copy(analyze, tmp_path, peptide):
    lines = atom_lines(peptide)
    angle = 1.1
    rotation = np.array([[np.cos(angle), -np.sin(angle), 0],
                         [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    moved = []
    for line in lines:
        x, y, z = rotation @ xyz_of(line) + [5, -3, 9]
        moved.append(f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}")
    (tmp_path / "ref.pdb").write_text("\n".join(lines) + "\n")
    (tmp_path / "moved.pdb").write_text("\n".join(moved) + "\n")
    (record,), _ = analyze(tmp_path / "moved.pdb", reference=tmp_path / "ref.pdb")
    assert metric(record, "align", "rmsd") < 0.01
    assert metric(record, "align", "aligned_residues") == 8


def test_mmcif_with_unobserved_residue(analyze, tmp_path, complex_pdb):
    writer = MMCIFIO()
    writer.set_structure(PDBParser(QUIET=True).get_structure("c", str(complex_pdb)))
    path = tmp_path / "complex.cif"
    writer.save(str(path))
    columns = ["id", "PDB_model_num", "polymer_flag", "auth_asym_id", "auth_comp_id", "auth_seq_id"]
    loop = "loop_\n" + "".join(f"_pdbx_unobs_or_zero_occ_residues.{c}\n" for c in columns)
    path.write_text(path.read_text() + loop + "1 1 Y A MET 0\n#\n")
    (record,), _ = analyze(path)
    assert record["status"] == "ok", record
    assert metric(record, "gaps", "missing_residues") == 1
    assert metric(record, "summary", "polymer_residues") == 8


def test_unparseable_structure(analyze, tmp_path):
    path = tmp_path / "junk.pdb"
    path.write_text("hello\n")
    (record,), _ = analyze(path)
    assert record["status"] == "failed" and record["error"]
