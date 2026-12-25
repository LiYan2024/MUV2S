"""Reaggregate saved evidence; this command never loads a model or runs ASR."""

import argparse
import csv
from decimal import ROUND_HALF_UP, Decimal
from math import fsum, isfinite
from pathlib import Path

from .overlap import LANGS, contrasts, intersections

KEYS = ("table", "setting", "language")
QUALITY = ("pesq", "stoi", "dnsmos", "utmos")


def records(path):
    with path.open(newline="") as src:
        return list(csv.DictReader(src))


def write(path, rows, fields=None):
    with path.open("w", newline="") as dst:
        writer = csv.DictWriter(dst, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reproduce(root):
    scores = {}
    cohorts = {r["language"]: int(r["clips"]) for r in records(root / "cohorts.csv")}
    for s in records(root / "scores.csv"):
        key = s["language"], s["model"]
        if key in scores or s["metric"] != ("CER" if key[0] == "zh" else "WER"):
            raise ValueError(f"Duplicate score or wrong unit: {key}")
        if int(s["clips"]) != cohorts[key[0]] or not 0 < int(s["pesq_count"]) <= int(s["clips"]):
            raise ValueError(f"Invalid coverage: {key}")
        if not all(isfinite(float(s[m])) for m in ("error_rate", "pesq_valid", *QUALITY[1:])):
            raise ValueError(f"Nonfinite metric: {key}")
        scores[key] = s
    rows = []
    for spec in records(root / "pairs.csv"):
        out = {key: spec[key] for key in KEYS}
        lang = spec["language"]
        if lang == "avg":
            group = [
                r
                for r in rows
                if r["table"] == out["table"]
                and r["setting"] == out["setting"]
                and r["language"] in LANGS[:4]
            ]
            if len(group) != 4 or {r["language"] for r in group} != set(LANGS[:4]):
                raise ValueError("Expected four distinct Romance languages")
            for key in group[0]:
                if key not in KEYS:
                    out[key] = fsum(r[key] for r in group) / 4
        else:
            for side in ("reference", "joint"):
                s = scores[lang, spec[side]]
                out[side + "_error_percent"] = 100 * float(s["error_rate"])
                out[side + "_pesq"] = (
                    float(s["pesq_valid"]) if s["pesq_count"] == s["clips"] else None
                )
                for metric in QUALITY[1:]:
                    out[side + "_" + metric] = float(s[metric])
            out["delta_error_pp"] = out["joint_error_percent"] - out["reference_error_percent"]
        rows.append(out)
    return rows


def display_arithmetic(row, rows, key):
    """Check the alternative convention of calculating from displayed percentages."""

    def pct(value):
        return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)

    if key == "delta_error_pp":

        def shown(name):
            if row["language"] == "avg":
                return display_arithmetic(row, rows, name)
            return pct(row[name])

        return shown("joint_error_percent") - shown("reference_error_percent")
    if key.endswith("_error_percent") and row["language"] == "avg":
        values = [
            pct(r[key])
            for r in rows
            if r["table"] == row["table"]
            and r["setting"] == row["setting"]
            and r["language"] in LANGS[:4]
        ]
        return pct(sum(values) / 4)
    return None


def differences(rows, reported):
    if len(rows) != len(reported):
        raise ValueError("Table lengths differ")
    for row, paper in zip(rows, reported):
        if row.keys() != paper.keys() or any(row[k] != paper[k] for k in KEYS):
            raise ValueError("Table row mismatch")
        for key, value in row.items():
            if key in KEYS:
                continue
            digits = 3 if key.endswith(("_pesq", "_stoi")) else 2
            if value is None or Decimal(f"{value:.{digits}f}") != Decimal(paper[key]):
                reason = "display mismatch"
                if value is None:
                    reason = "partial coverage"
                elif display_arithmetic(row, rows, key) == Decimal(paper[key]):
                    reason = "matches rounded-input arithmetic"
                yield {
                    **{k: paper[k] for k in KEYS},
                    "field": key,
                    "reported": paper[key],
                    "recomputed": value,
                    "reason": reason,
                }


def run(root, output):
    root = root.resolve()
    if root == output.resolve() or root in output.resolve().parents:
        raise ValueError("Use an output directory outside the evidence tree")
    rows = reproduce(root)
    diff = list(differences(rows, records(root / "reported.csv")))
    output.mkdir(parents=True, exist_ok=True)
    write(output / "recomputed.csv", rows)
    write(output / "differences.csv", diff, (*KEYS, "field", "reported", "recomputed", "reason"))
    print(f"Tables II-IV: {len(rows)} rows, {len(diff)} cells differ or lack full coverage")
    for k in range(1000, 6001, 1000):
        matrix = intersections(root / "histograms" / f"k{k}.csv", k)
        data = [
            dict(language=lang, **dict(zip(LANGS, values))) for lang, values in zip(LANGS, matrix)
        ]
        if k == 5000:
            reference = records(root / "table_v.csv")
            if reference != [{key: str(v) for key, v in r.items()} for r in data]:
                raise ValueError("Table V mismatch")
        write(output / f"overlap_k{k}.csv", data)
        print(f"K={k}:", ", ".join(f"{key} {v:.2f}" for key, v in contrasts(matrix).items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, default=Path("evidence"))
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    run(args.evidence, args.output)


if __name__ == "__main__":
    main()
