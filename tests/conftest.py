import json

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from modelw.cli import run


def peptide_block(sequence="GAVKLFSG"):
    mol = Chem.AddHs(Chem.MolFromSequence(sequence), addResidueInfo=True)
    params = AllChem.ETKDGv3()
    params.randomSeed = 7
    assert AllChem.EmbedMolecule(mol, params) == 0
    return Chem.MolToPDBBlock(Chem.RemoveHs(mol)).replace("END\n", "")


def atom_lines(block):
    return [l for l in block.splitlines() if l.startswith(("ATOM", "HETATM"))]


def hetatm(serial, name, resname, chain, number, xyz, element):
    return (f"HETATM{serial:5d} {name:<4} {resname:>3} {chain}{number:4d}    "
            f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}  1.00  0.00          {element:>2}")


def xyz_of(line):
    return np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])])


@pytest.fixture(scope="session")
def peptide():
    return peptide_block()


@pytest.fixture
def analyze(tmp_path):
    def _analyze(source, **options):
        path, records = run(source, tmp_path / "out", **options)
        assert json.loads(path.read_text())["schema_version"] == 1
        return records, path.parent

    return _analyze


def stage(record, name):
    return next(s for s in record["stages"] if s["name"] == name)


def metric(record, stage_name, key):
    return next(m for m in stage(record, stage_name)["metrics"] if m["key"] == key)["value"]
