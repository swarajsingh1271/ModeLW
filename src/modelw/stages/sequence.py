"""Composition and simple physicochemical properties of a sequence."""

from collections import Counter

from Bio.SeqUtils import molecular_weight
from Bio.SeqUtils.ProtParam import ProteinAnalysis

from ..models import Metric
from ..pipeline import Output, Stage

STANDARD = {"protein": set("ACDEFGHIKLMNPQRSTVWY"), "DNA": set("ACGT"), "RNA": set("ACGU")}


def properties(structure, context):
    sequence, kind = structure.sequence, structure.seq_type
    counts = Counter(sequence)
    metrics = [
        Metric("sequence_type", "Type", kind),
        Metric("length", "Length", len(sequence), "residues"),
        Metric("composition", "Composition", dict(sorted(counts.items())), "count"),
    ]
    unknown = sorted(set(sequence) - STANDARD[kind])
    note = f"unavailable: non-standard letters {', '.join(unknown)}" if unknown else ""
    if kind == "protein":
        analysis = None if unknown else ProteinAnalysis(sequence)
        values = [
            ("mw", "Molecular weight", lambda: analysis.molecular_weight(), "g/mol"),
            ("pi", "Isoelectric point", lambda: analysis.isoelectric_point(), "pH"),
            ("gravy", "GRAVY hydropathy", lambda: analysis.gravy(), ""),
            ("aromaticity", "Aromatic fraction", lambda: analysis.aromaticity(), ""),
        ]
    else:
        gc = 100 * (counts["G"] + counts["C"]) / len(sequence)
        metrics.append(Metric("gc", "GC content", round(gc, 2), "%"))
        values = [
            ("mw", "Molecular weight (single strand)",
             lambda: molecular_weight(sequence, seq_type=kind), "g/mol"),
        ]
    for key, label, compute, unit in values:
        value = None if unknown else round(float(compute()), 4)
        metrics.append(Metric(key, label, value, unit, note))
    return Output(metrics=metrics, warnings=[note] if note else [])


STAGES = [Stage("properties", properties)]
