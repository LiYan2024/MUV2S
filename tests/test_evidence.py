import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from muv2s.metrics import corpus_error, summarize
from muv2s.overlap import frequent
from muv2s.reproduce import records, run

ROOT = Path(__file__).resolve().parents[1]


class EvidenceTests(unittest.TestCase):
    def test_codebook_index(self):
        index = records(ROOT / "evidence/model_map.csv")
        mapping = {(r["language"], r["model"]): r["configuration"] for r in index}
        scores = records(ROOT / "evidence/scores.csv")
        self.assertEqual(len(index), len(mapping))
        self.assertEqual(set(mapping), {(r["language"], r["model"]) for r in scores})
        by_table = {"II": set(), "III": set(), "IV": set()}
        for row in records(ROOT / "evidence/pairs.csv"):
            if row["language"] != "avg":
                for role in ("reference", "joint"):
                    by_table[row["table"]].add(mapping[row["language"], row[role]])
        self.assertEqual({k: len(v) for k, v in by_table.items()}, {"II": 11, "III": 14, "IV": 5})
        names = set.union(*by_table.values())
        self.assertEqual(len(names), 23)
        sums = (ROOT / "codebooks/K5000_SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(sums), len(names))
        self.assertEqual({s.split()[1] for s in sums}, {f"{k}.k5000.npy" for k in names})
        self.assertEqual(len({s.split()[0] for s in sums}), len(names))

    def test_paper_tables(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            run(ROOT / "evidence", out)
            self.assertEqual(len(records(out / "recomputed.csv")), 37)
            diff = records(out / "differences.csv")
            self.assertEqual(
                Counter(r["reason"] for r in diff),
                {
                    "matches rounded-input arithmetic": 16,
                    "partial coverage": 4,
                    "display mismatch": 2,
                },
            )
            self.assertEqual(
                Counter(r["field"] for r in diff),
                {
                    "reference_pesq": 2,
                    "joint_pesq": 2,
                    "joint_stoi": 2,
                    "joint_error_percent": 3,
                    "delta_error_pp": 13,
                },
            )
            self.assertFalse(
                any(r["field"].endswith("error_percent") and r["language"] != "avg" for r in diff)
            )
            self.assertEqual(
                records(out / "overlap_k5000.csv"), records(ROOT / "evidence/table_v.csv")
            )

    def test_threshold_and_tie(self):
        self.assertEqual(frequent([6, 2, 2]), {0, 1})
        with self.assertRaises(ValueError):
            frequent([0, 0])

    def test_metrics(self):
        self.assertEqual(
            corpus_error(
                [{"errors": 1, "reference_units": 1}, {"errors": 0, "reference_units": 9}]
            ),
            0.1,
        )
        self.assertIsNone(summarize([1, 2], 3)["mean"])
        self.assertEqual(summarize([1, 2], 2)["mean"], 1.5)
        with self.assertRaises(ValueError):
            summarize([float("nan")], 1)
