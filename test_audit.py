import unittest
from collections import Counter

from audit import (ARCHIVE, FILE, LABELS, RESULT, Verifier, address, archive_search,
                   article, bank, questions, read, report)
from expand import EXTRA


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_data = report()

    def test_artifact_and_labels(self):
        self.assertEqual(self.run_data, read(RESULT))
        self.assertEqual(set(LABELS), {q["id"] for q in questions()[1]})
        docs = bank() | read(FILE)["excerpts"]
        self.assertEqual(len({article(k) for k in docs}), 61)
        for label in LABELS.values():
            self.assertTrue(label["basis"])
            self.assertTrue(set(label["positive"]) <= docs.keys())
        self.assertIn("цитирование", docs["1274/1"])
        for text in docs.values():
            self.assertNotIn("ГАРАНТ:", text)

    def test_old_ranking_and_common_evidence(self):
        decisions = read(EXTRA/"decisions.json")["transfer"]
        for row, decision in zip(self.run_data["legal"], decisions, strict=True):
            self.assertEqual(row["id"], decision["id"])
            self.assertEqual(row["old_first"], decision["ranked"][0])
        for r in read(EXTRA/"final.json")["rows"]:
            if r["group"] == "transfer":
                key = next(iter(r["evidence"] or {}), None)
                if key:
                    self.assertEqual(" ".join(r["evidence"][key]), bank()[key])
                self.assertEqual(r["sufficient"], key in LABELS[r["id"]]["positive"])
                self.assertEqual(r["supported"], r["correct"] and r["sufficient"])
                if r["accepted_quote"]:
                    self.assertIn(r["accepted_quote"], bank()[key])

    def test_partition_and_fixed_sources(self):
        totals = self.run_data["summary"]
        self.assertEqual(sum(totals["partition"].values()), 45)
        self.assertEqual(totals["crossed"]["oracle_oracle"], 36)
        for row in self.run_data["legal"]:
            refs = LABELS[row["id"]]["positive"]
            if refs:
                self.assertIn(row["positive"], refs)
                self.assertNotIn(row["negative"], refs)
                pair = row["checks"]["contrast"]
                if row["first"] == row["positive"]:
                    self.assertEqual(row["accept"], pair[0])
                if not row["hit"]:
                    self.assertEqual(row["accept"], pair[1])
            else:
                self.assertNotIn("checks", row)

    def test_verifier_contrast_and_tie(self):
        v = Verifier({"181": "оспоримая сделка", "181/1": "ничтожная сделка"})
        self.assertTrue(v.accepts("ничтожная сделка", "181/1"))
        self.assertFalse(v.accepts("ничтожная сделка", "181"))
        self.assertFalse(v.accepts("сделка", "181/1"))
        self.assertFalse(v.accepts("", "181"))

    def test_archive_variants_and_missing(self):
        index = read(FILE)["index"]
        self.assertEqual(set(index), {n["target"] for n in read(ARCHIVE)["notes"]})
        self.assertEqual(address("Ст. 123.26, п. 2"), ("123.26", "2"))
        self.assertIsNone(archive_search("п. 3 ст. 88", index, True))
        self.assertIsNone(archive_search("пункт 1 статьи 123", index, True))
        self.assertIsNone(archive_search("ст. 90", index, False))
        for q in questions()[0]:
            self.assertEqual(archive_search(q["question"], index, True),
                             read(ARCHIVE)["notes"][q["gold"]]["target"])
        trials = [r for r in self.run_data["archive"] if r["method"] == "context"]
        self.assertEqual(Counter(r["mode"] for r in trials),
                         dict(address=8, article=8, free=16, absent=4))
        self.assertEqual(len({r["question"] for r in trials}), 36)
        self.assertTrue(any(r["answer_ok"] and not r["source_ok"] for r in trials))

    def test_model_pairs_have_distinct_proofs(self):
        rows = self.run_data["model"]
        self.assertEqual(len(rows), 34)
        for row in rows:
            self.assertNotEqual(*row["proof_calls"])
            self.assertNotEqual(row["kind"], "comment")
