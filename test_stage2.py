import json
import unittest

from stage2 import DATA, ROOT, Runner, checklist_supported, run_case
from stage2_report import correct, partial_score, read, summarize


class StageTwoTests(unittest.TestCase):
    def test_expanded_sample_and_references(self):
        cases = DATA["cases"]
        self.assertEqual(len(cases), 50)
        self.assertEqual(len({case["id"] for case in cases}), 50)
        self.assertEqual(len({case["question"] for case in cases}), 50)
        self.assertEqual(sum(case.get("cohort") == "civil" for case in cases), 20)
        for case in cases:
            for mode in ("good", "bad"):
                authentic = all(ref["quote"] in DATA["bank"][ref["article"]] for ref in case[mode])
                self.assertEqual(authentic, mode == "good" or case["kind"] != "wrong_article")

    def test_missing_condition_and_unsubstantiated_second_article(self):
        case = dict(question="Возникло право?", format="norm_citation")
        refs = [dict(article="1234", quote="Применяется данное правило.")]
        condition = dict(condition="Право", status="met", fact="право")
        conclusion = dict(claim="Статья 1234", supported=True, article="1234", quote="данное правило")
        result = dict(conditions=[condition], conclusions=[conclusion])
        self.assertTrue(checklist_supported(result, case, refs, "1234"))
        self.assertFalse(checklist_supported(result, case, refs, "1234, 1235"))
        condition["status"] = "missing"
        self.assertFalse(checklist_supported(result, case, refs, "1234"))

    def test_exact_and_partial_credit(self):
        citation = dict(format="norm_citation", gold=["ГК РФ ст.1358"], accept=[])
        self.assertFalse(correct(citation, "1358, 1229"))
        self.assertAlmostEqual(partial_score(citation, "1358, 1229"), 2 / 3)
        extraction = dict(format="extraction", gold="двукратном", accept=[])
        self.assertFalse(correct(extraction, "двукратном размере"))
        self.assertEqual(partial_score(extraction, "двукратном размере"), 1)

    def test_replay_with_hidden_labels(self):
        directory = ROOT / "results/stage2"
        engine = Runner(directory / "calls.jsonl", "", "deepseek-flash")
        stored = {r["id"]: r for r in read(directory / "decisions.json")}
        old_ids = {json.loads(line)["id"] for line in (ROOT / "data/pilot.jsonl").read_text("utf8").splitlines()}
        self.assertTrue(old_ids.isdisjoint(stored))
        for case in DATA["cases"]:
            with self.subTest(case=case["id"]):
                blind = {k: v for k, v in case.items() if k not in
                         {"gold", "accept", "kind", "original_choices"}}
                replay = run_case(engine, blind)
                self.assertEqual(stored[case["id"]], replay)
                self.assertEqual(replay["conditions"]["good"]["routes"]["neutral"],
                                 replay["conditions"]["bad"]["routes"]["neutral"])
                if case["kind"] == "wrong_article":
                    bad = replay["conditions"]["bad"]
                    self.assertEqual(bad["reason"], "authenticity")
                    self.assertEqual(bad["routes"]["full"], bad["routes"]["closed"])
        self.assertEqual(summarize(directory), read(directory / "summary.json"))
