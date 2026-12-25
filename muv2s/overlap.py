"""Training-only frequent-unit overlap (Table V and codebook-size sweep)."""

import csv
from itertools import combinations
from statistics import mean

LANGS = ("es", "pt", "fr", "it", "en", "zh")


def frequent(hist):
    """Shortest prefix covering >=80%, with ties broken by raw token ID."""
    total = sum(hist)
    if total <= 0 or min(hist) < 0:
        raise ValueError("Expected nonnegative counts with a positive total")
    count = 0
    chosen = set()
    for token in sorted(range(len(hist)), key=lambda i: (-hist[i], i)):
        count += hist[token]
        chosen.add(token)
        if 5 * count >= 4 * total:
            return chosen


def intersections(path, k):
    with path.open(newline="") as src:
        rows = csv.reader(src)
        if next(rows) != list(LANGS):
            raise ValueError("Unexpected language order")
        counts = [list(map(int, row)) for row in rows]
    if len(counts) != k or any(len(r) != len(LANGS) for r in counts):
        raise ValueError("Malformed histogram")
    sets = [frequent(col) for col in zip(*counts)]
    return [[len(a & b) for b in sets] for a in sets]


def contrasts(matrix):
    return {
        "Romance": mean(matrix[i][j] for i, j in combinations(range(4), 2)),
        "English": mean(matrix[i][4] for i in range(4)),
        "Chinese": mean(matrix[i][5] for i in range(4)),
    }
