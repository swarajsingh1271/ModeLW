import pytest

from conftest import metric
from modelw.cli import main
from modelw.inputs import InputError, load


def test_protein_and_dna(analyze, tmp_path):
    path = tmp_path / "s.fasta"
    path.write_text("; a comment\n>prot\nMKTAYIAKQR\n>dna\nACGTGGCC\n")
    (protein, dna), _ = analyze(path)
    assert metric(protein, "properties", "length") == 10
    assert metric(protein, "properties", "mw") == pytest.approx(1208, abs=2)
    assert metric(dna, "properties", "gc") == 75.0


def test_ambiguous_letters_are_reported_not_dropped(analyze):
    (record,), _ = analyze(">p\nMKXW\n")
    assert metric(record, "properties", "length") == 4
    assert metric(record, "properties", "mw") is None


def test_bad_fasta(tmp_path):
    path = tmp_path / "empty.fasta"
    path.write_text("")
    with pytest.raises(InputError):
        load(path)


def test_cli_exit_codes(tmp_path):
    assert main(["run", "CCO", "--out", str(tmp_path / "a")]) == 0
    assert main(["run", "C1CC", "--out", str(tmp_path / "b")]) == 1
    assert main(["run", "missing.pdb", "--out", str(tmp_path / "c")]) == 2
