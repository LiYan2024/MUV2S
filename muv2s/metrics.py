"""Corpus error and quality-score reductions for MUV2S."""

from math import fsum, isfinite


def corpus_error(rows):
    """Sum edit counts before dividing. Inputs must use the same unit (word or character)."""
    edits = units = 0
    for row in rows:
        e, n = row["errors"], row["reference_units"]
        if min(e, n) < 0 or not all(isinstance(v, int) for v in (e, n)):
            raise ValueError("Expected nonnegative integer edit and reference counts")
        edits += e
        units += n
    if not units:
        raise ValueError("No reference units")
    return edits / units


def summarize(values, required):
    values = list(values)
    if required <= 0 or len(values) > required or not all(map(isfinite, values)):
        raise ValueError("Invalid coverage or nonfinite score")
    mean = fsum(values) / len(values) if values else None
    return {
        "count": len(values),
        "required": required,
        "mean": mean if len(values) == required else None,
        "valid_only_mean": mean,
    }
