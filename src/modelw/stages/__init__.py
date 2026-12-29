from ..models import MACRO, SEQUENCE, SMALL
from . import macromolecule, sequence, small_molecule


def stages_for(kind, has_reference=False):
    if kind == SMALL:
        return small_molecule.STAGES
    if kind == MACRO:
        return macromolecule.STAGES + ([macromolecule.ALIGN] if has_reference else [])
    if kind == SEQUENCE:
        return sequence.STAGES
    raise ValueError(f"unknown structure kind: {kind}")
