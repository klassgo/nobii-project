"""Paired accuracy and answer changes on the same four-choice questions."""
import csv
import hashlib
import io
import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from statistics import median

CONDITIONS = ("closed", "grounded", "distractor")
LETTERS = "ABCD"


def load_cases(path):
    cases = []
    ids = set()
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        fields = ("id", "domain", "question", "norm_text", "distractor_text")
        if any(not isinstance(row.get(k), str) or not row[k].strip() for k in fields):
            raise ValueError("Each case needs an id, domain, question and both references")
        options = row.get("choices")
        if not isinstance(options, list) or len(options) != 4:
            raise ValueError(f"{row['id']}: expected four choices")
        if not all(isinstance(s, str) and s.strip() for s in options) or len(set(options)) != 4:
            raise ValueError(f"{row['id']}: empty or duplicate choices")
        if row.get("answer") not in list(LETTERS) or row["id"] in ids:
            raise ValueError(f"{row['id']}: invalid gold answer or duplicate ID")
        ids.add(row["id"])
        cases.append(row)
    if not cases:
        raise ValueError("Empty dataset")
    return cases


def atomic_write(path, data):
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            stream.write(data)
        except BaseException:
            stream.close()
            tmp.unlink(missing_ok=True)
            raise
    try:
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))


def dataset_hash(cases):
    # A checkout may turn LF into CRLF on Windows. Hash logical records.
    encoded = json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def compare_pairs(cases, by_key, old, new):
    lost, gained, old_correct = [], [], 0
    changed = 0
    for row in cases:
        before = by_key[row["id"], old]["prediction"]
        after = by_key[row["id"], new]["prediction"]
        gold = row["answer"]
        old_correct += before == gold
        changed += before != after
        if before == gold and after != gold:
            lost.append(row["id"])
        if before != gold and after == gold:
            gained.append(row["id"])
    return {
        "n": len(cases), "initially_correct": old_correct, "changed_answers": changed,
        "correct_to_wrong": len(lost), "wrong_to_correct": len(gained),
        "loss_given_initially_correct": len(lost) / old_correct if old_correct else None,
        "net_accuracy_change_pp": round(100 * (len(gained) - len(lost)) / len(cases), 4),
        "lost_ids": lost, "gained_ids": gained,
    }


def write_report(out, cases, predictions, config):
    expected = {(r["id"], c) for r in cases for c in CONDITIONS}
    by_key = {(r["id"], r["condition"]): r for r in predictions}
    if len(by_key) != len(predictions) or set(by_key) != expected:
        raise ValueError("Paired report requires one prediction per case and condition")
    summary = {"config": config, "n": len(cases), "by_condition": {}, "pairs": {}}
    for condition in CONDITIONS:
        rows = [by_key[r["id"], condition] for r in cases]
        correct = sum(r["prediction"] == case["answer"] for r, case in zip(rows, cases))
        stats = {
            "correct": correct, "n": len(cases), "accuracy": correct / len(cases),
            "invalid": sum(r["prediction"] == "INVALID" for r in rows),
            "predicted_letters": dict(Counter(r["prediction"] for r in rows)),
        }
        if config["backend"] == "deepseek":
            stats["median_latency_s"] = median(r["latency_s"] for r in rows)
            for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                values = [r["usage"][key] for r in rows if isinstance(r["usage"].get(key), int)]
                stats[key] = {"reported": len(values), "sum": sum(values) if values else None}
        summary["by_condition"][condition] = stats

    for old, new in (("closed", "grounded"), ("closed", "distractor"), ("grounded", "distractor")):
        summary["pairs"][f"{old}_to_{new}"] = compare_pairs(cases, by_key, old, new)
    write_json(out / "summary.json", summary)
    ordered = [by_key[r["id"], c] for r in cases for c in CONDITIONS]
    jsonl = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered)
    atomic_write(out / "predictions.jsonl", jsonl.encode("utf-8"))
    table = io.StringIO(newline="")
    writer = csv.writer(table)
    writer.writerow(["id", "domain", "gold", *CONDITIONS, "question"])
    for row in cases:
        writer.writerow([row["id"], row["domain"], row["answer"],
                         *(by_key[row["id"], c]["prediction"] for c in CONDITIONS), row["question"]])
    atomic_write(out / "pairs.csv", table.getvalue().encode("utf-8-sig"))
    return summary
