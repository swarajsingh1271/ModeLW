# ModeLW

Local analysis of molecular structures and sequences. Currently only Python analysis/calculation; no UI yet.

## Setup

    python3 -m venv .venv
    .venv/bin/pip install -e '.[test]'

## Use

    .venv/bin/modelw run "CC(=O)Oc1ccccc1C(=O)O" --out out/aspirin
    .venv/bin/modelw run protein.cif --reference other.pdb --out out/aligned

Inputs: SMILES, InChI, `.smi`, `.csv`, `.sdf`, `.mol`, `.xyz` (`--charge`), `.pdb`, `.cif`, FASTA.
Each run writes `result.json` plus structure and SVG files in the output folder.

## Limits

- Protein and nucleic acid analysis uses the first model only.
- Alignment pairs C-alpha atoms, so it works for proteins only, with no outlier rejection.
- FASTA entries get sequence metrics; there is no structure prediction.

## Test

    .venv/bin/pytest -n 4
