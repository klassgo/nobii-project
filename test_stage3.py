import json
import unittest
from final import extract

from stage3 import ARCHIVE, BASE, DATA, OUT, ROOT, answer, read, retrieve
from stage3_score import archive_score, semantic


class StageThreeTests(unittest.TestCase):
    def test_expanded_sample(self):
        from expand import EXTRA, questions
        archive, legal = questions()
        self.assertEqual(len({q["gold"] for q in archive}), 127)
        self.assertEqual(len({q["question"] for q in legal}), 45)
        previous = {c["id"] for c in DATA["cases"]}
        previous.update(json.loads(line)["id"] for line in
                        (ROOT/"data/pilot.jsonl").read_text("utf8").splitlines())
        self.assertEqual(len({q["id"] for q in legal} - previous), 45)
        rows = read(EXTRA/"final.json")["rows"]
        self.assertEqual(len(rows), 4 * (127 + 45))
        index = {(r["id"], r["method"]):r for r in rows}
        self.assertEqual(len(index), len(rows))
        for row in read(ROOT/"results/final.json")["rows"]:
            current = index[row["id"], row["method"]]
            self.assertTrue(all(current[k] == v for k,v in row.items()))

    def test_extract_from_text_only(self):
        data = read(ARCHIVE)
        texts = [n["quote"] for n in reversed(data["notes"])]
        for case in data["questions"]:
            value, i = extract(case["question"], texts)
            gold = data["notes"][case["gold"]]
            self.assertTrue(archive_score(gold, value))
            self.assertEqual(texts[i], gold["quote"])
        q = "пункт 1 статьи 5"
        line = "от 2 мая 2021 г. N 77-ФЗ " + q
        self.assertEqual(extract(q, [line]), ("02.05.2021 № 77-ФЗ", 0))
        for invalid in ([], [line, line], [line+"0"], [q]):
            self.assertEqual(extract(q, invalid), ("", None))

    def test_selection_and_retrieval(self):
        archive = read(ARCHIVE)
        public = read(ROOT / "data/stage3-transfer.json")
        old_ids = {row["id"] for row in DATA["cases"]}
        old_ids.update(json.loads(l)["id"] for l in (ROOT / "data/pilot.jsonl").read_text("utf8").splitlines())
        self.assertEqual(len({c["id"] for c in public} - old_ids), 10)
        self.assertEqual(len(archive["questions"]), 24)
        for q in archive["questions"]:
            hit = retrieve(q["question"], archive["notes"], True)
            self.assertEqual(hit, q["gold"])
            note = archive["notes"][hit]
            self.assertTrue(archive_score(note, note["date"] + " № " + note["number"]))
            self.assertFalse(archive_score(note, note["date"] + " № 9999-ФЗ"))

    def test_cost_and_fallback(self):
        calls = {}
        for folder in (BASE, OUT):
            for line in (folder / "calls.jsonl").read_text("utf8").splitlines():
                call = json.loads(line)
                calls[call["hash"]] = call
        prior = {r["id"]: r for r in read(BASE / "decisions.json")}
        for row in read(OUT / "decisions.json")["old"]:
            for mode, methods in row["conditions"].items():
                dec = prior[row["id"]]["conditions"][mode]
                self.assertEqual(methods["APE"]["route"], dec["routes"]["full"])
                self.assertEqual(answer(calls[methods["APE"]["chosen"]]), dec["answers"]["full"])
                expected = "direct" if dec["authentic"] else "closed"
                self.assertEqual(methods["A"]["route"], dec["routes"][expected])

    def test_semantic_grading(self):
        cases = {c["id"]:c for c in DATA["cases"]}
        self.assertTrue(semantic(cases["forma-sdelki-jurlica"], "в простой письменной форме"))
        self.assertFalse(semantic(cases["forma-sdelki-jurlica"], "не в письменной форме"))
        self.assertTrue(semantic(cases["peni-80000-30-20"], "4 800 ₽"))
        self.assertFalse(semantic(cases["peni-80000-30-20"], "4800 или 8400"))
