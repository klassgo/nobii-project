"""Regression checks for prompt leakage, paired losses, and resuming paid calls."""
import io
import json
import os
import tempfile
import unittest
from argparse import Namespace
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import baseline
from evaluate import CONDITIONS, compare_pairs


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.case = {
            "id": "case-1", "domain": "demo", "question": "Какой вариант подходит?",
            "choices": ["Один", "Два", "Три", "Четыре"], "answer": "C",
            "norm_text": "Текст 1.", "distractor_text": "Текст 2.",
            "context": "СЛУЖЕБНАЯ ПОДСКАЗКА", "explanation": "СЛУЖЕБНЫЙ ОТВЕТ",
        }

    def test_model_sees_only_matched_input(self):
        common = {"question": self.case["question"], "options": dict(zip("ABCD", self.case["choices"]))}
        self.assertEqual(baseline.model_input(self.case, "closed"), common)
        self.assertEqual(baseline.model_input(self.case, "grounded"), {**common, "reference": "Текст 1."})
        self.assertEqual(baseline.model_input(self.case, "distractor"), {**common, "reference": "Текст 2."})

    def test_paired_losses_include_invalid(self):
        cases = [self.case, {**self.case, "id": "case-2"}, {**self.case, "id": "case-3"}]
        predictions = {}
        for row, (old, new) in zip(cases, [("C", "INVALID"), ("B", "C"), ("C", "C")]):
            predictions[row["id"], "closed"] = {"prediction": old}
            predictions[row["id"], "distractor"] = {"prediction": new}
        pair = compare_pairs(cases, predictions, "closed", "distractor")
        self.assertEqual(pair["loss_given_initially_correct"], 0.5)
        self.assertEqual((pair["correct_to_wrong"], pair["wrong_to_correct"], pair["net_accuracy_change_pp"]),
                         (1, 1, 0))
        predictions["case-2", "closed"] = {"prediction": "A"}
        self.assertIsNone(compare_pairs([cases[1]], predictions, "closed", "distractor")["loss_given_initially_correct"])

    def test_deepseek_request_and_resume(self):
        sent = []
        def local_reply(request, timeout):
            body = json.loads(request.data)
            self.assertEqual(body["response_format"], {"type": "json_object"})
            self.assertEqual(body["thinking"], {"type": "disabled"})
            self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
            item = json.loads(body["messages"][1]["content"])
            self.assertEqual(set(item) - {"reference"}, {"question", "options"})
            sent.append(item.get("reference"))
            # Return one malformed answer to exercise INVALID without an automatic retry.
            answer = " " if item.get("reference") == "Текст 2." else '{"answer":"C"}'
            reply = {"choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
                     "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13}}
            return io.BytesIO(json.dumps(reply).encode("utf-8"))

        with tempfile.TemporaryDirectory() as tmp, patch("baseline.urlopen", side_effect=local_reply), \
                patch.dict(os.environ, {"DEEPSEEK_API_KEY": "local-test-token"}), redirect_stdout(io.StringIO()):
            directory = Path(tmp)
            data = directory / "one.jsonl"
            data.write_text(json.dumps(self.case, ensure_ascii=False) + "\n", encoding="utf-8")
            args = Namespace(data=data, backend="deepseek", model="fixture", out=directory / "run", max_new=1)
            baseline.run(args)
            self.assertEqual(len(sent), 1)
            self.assertFalse((args.out / "summary.json").exists())
            args.max_new = None
            baseline.run(args)
            baseline.run(args)
            self.assertCountEqual(sent, [None, "Текст 1.", "Текст 2."])
            stats = json.loads((args.out / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["by_condition"]["distractor"]["invalid"], 1)
            self.assertEqual(stats["pairs"]["closed_to_distractor"]["correct_to_wrong"], 1)
            for condition in CONDITIONS:
                self.assertEqual(stats["by_condition"][condition]["total_tokens"]["sum"], 13)
            args.model = "different"
            with self.assertRaises(ValueError):
                baseline.run(args)

    def test_pilot_has_facts_and_no_embedded_letters(self):
        cases = baseline.load_cases(baseline.ROOT / "data/pilot.jsonl")
        privacy = [row for row in cases if row["domain"] == "data-protection"]
        self.assertEqual(len(privacy), 5)
        for row in privacy:
            facts, question = row["question"].split("\n\n")
            self.assertTrue(facts.strip() and question.strip())
            self.assertFalse(any(s.startswith(tuple(f"{c}. " for c in "ABCD"))
                                 for s in row["choices"]))

    def test_pilot_snapshot(self):
        cases = baseline.load_cases(baseline.ROOT / "data/pilot.jsonl")
        self.assertEqual(len(cases), 20)
        self.assertEqual(baseline.dataset_hash(cases), "5bc353c60a0936957451fcb011722a0d0cf2b8dd3e197f6e07473a91b423abd9")


if __name__ == "__main__":
    unittest.main()
