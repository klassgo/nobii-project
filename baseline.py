"""Evaluate four-choice questions without a reference, with the intended reference, and with a distractor."""
import argparse
import getpass
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from evaluate import CONDITIONS, LETTERS, dataset_hash, load_cases, write_report

ROOT = Path(__file__).resolve().parent
API_URL = "https://api.deepseek.com/chat/completions"
SYSTEM_PROMPT = (
    "Реши задачу по российскому праву. Выбери один из четырёх предложенных вариантов. "
    "При наличии справочного фрагмента можешь учитывать его. "
    'Верни только JSON вида {"answer":"<буква>"}, где <буква> — A, B, C или D.'
)


def model_input(case, condition):
    """Only these fields may reach either backend."""
    item = {"question": case["question"], "options": dict(zip(LETTERS, case["choices"]))}
    if condition == "grounded":
        item["reference"] = case["norm_text"]
    elif condition == "distractor":
        item["reference"] = case["distractor_text"]
    elif condition != "closed":
        raise ValueError(f"Unknown condition: {condition}")
    return item


def trigrams(text):
    counts = Counter()
    for token in re.findall(r"[а-яa-z0-9]+", text.lower().replace("ё", "е")):
        word = "^" + token + "$"
        counts.update(word[i:i + 3] for i in range(len(word) - 2))
    return counts


def lexical_answer(item):
    # Estimate IDF from the four options of this question only.
    options = [trigrams(option) for option in item["options"].values()]
    document_frequency = Counter()
    for terms in options:
        document_frequency.update(terms.keys())
    idf = {term: 1 + math.log(5 / (1 + df)) for term, df in document_frequency.items()}

    def unit_vector(counts):
        weighted = {term: (1 + math.log(count)) * idf[term]
                    for term, count in counts.items() if term in idf}
        length = math.sqrt(sum(weight * weight for weight in weighted.values())) or 1
        return {term: weight / length for term, weight in weighted.items()}

    query = unit_vector(trigrams(item["question"]))
    reference = unit_vector(trigrams(item.get("reference", "")))
    scores = {}
    for letter, counts in zip(LETTERS, options):
        option = unit_vector(counts)
        q_score = sum(weight * query.get(term, 0) for term, weight in option.items())
        r_score = sum(weight * reference.get(term, 0) for term, weight in option.items())
        scores[letter] = (q_score + r_score) / 2 if "reference" in item else q_score
    prediction = max(LETTERS, key=scores.get)  # Exact ties use A, B, C, D in that order.
    return {"prediction": prediction, "scores": {k: round(v, 8) for k, v in scores.items()}}


def longest_answer(item):
    """Options-only control. Ties go to the first letter in A, B, C, D order."""
    lengths = {letter: len(item["options"][letter]) for letter in LETTERS}
    return {"prediction": max(LETTERS, key=lengths.get), "lengths": lengths}


def deepseek_answer(item, model, api_key):
    payload = {
        "model": model, "temperature": 0, "max_tokens": 96, "stream": False,
        "thinking": {"type": "disabled"}, "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(item, ensure_ascii=False)},
        ],
    }
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request(API_URL, data=data, headers={
        "Content-Type": "application/json", "Authorization": "Bearer " + api_key,
    })
    start = time.perf_counter()
    try:
        with urlopen(request, timeout=90) as response:
            body = json.load(response)
    except HTTPError as exc:
        detail = "No provider error message."
        try:
            body = json.loads(exc.read(8192))
            message = body["error"]["message"]
            if isinstance(message, str) and message.strip():
                message = message.replace(api_key, "[redacted]")
                message = re.sub(r"(?i)(?:bearer\s+|sk-)[\w.*/+=-]+", "[redacted]", message)
                detail = " ".join("".join(c if c.isprintable() else " " for c in message).split())[:300]
        except (ValueError, KeyError, TypeError):
            pass
        raise RuntimeError(f"DeepSeek HTTP {exc.code}. {detail}") from None
    except (OSError, URLError) as exc:
        raise RuntimeError(f"DeepSeek connection failed: {exc.reason if isinstance(exc, URLError) else exc}") from exc
    elapsed = time.perf_counter() - start
    choice = body["choices"][0]
    raw = choice["message"].get("content")
    pred = "INVALID"
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict) and set(parsed) == {"answer"}:
            value = parsed["answer"]
            if isinstance(value, str) and value.strip().upper() in list(LETTERS):
                if choice.get("finish_reason") == "stop":
                    pred = value.strip().upper()
    except (ValueError, TypeError):
        pass
    return {
        "prediction": pred, "raw_answer": raw, "finish_reason": choice.get("finish_reason"),
        "usage": body.get("usage") or {}, "latency_s": round(elapsed, 3),
        "request_sha256": hashlib.sha256(data).hexdigest(),
        "api_model": body.get("model"), "api_request_id": body.get("id"),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def run_config(args, cases):
    code = hashlib.sha256()
    for name in ("baseline.py", "evaluate.py"):
        code.update((ROOT / name).read_text(encoding="utf-8").encode("utf-8"))
    config = {"backend": args.backend, "dataset_sha256": dataset_hash(cases),
              "code_sha256": code.hexdigest(), "conditions": list(CONDITIONS)}
    if args.backend == "deepseek":
        config.update(model=args.model, temperature=0, thinking="disabled", max_tokens=96)
    return config


def init_checkpoint(db, config):
    db.execute("BEGIN IMMEDIATE")
    db.execute("CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY, config TEXT NOT NULL)")
    db.execute("CREATE TABLE IF NOT EXISTS answers "
               "(id TEXT, condition TEXT, record TEXT NOT NULL, PRIMARY KEY (id, condition))")
    stored = db.execute("SELECT config FROM run WHERE id=1").fetchone()
    if stored is None:
        db.execute("INSERT INTO run VALUES (1, ?)", (json.dumps(config, sort_keys=True),))
    elif json.loads(stored[0]) != config:
        raise ValueError("This folder contains another run. Choose a new --out directory.")
    db.commit()


def run(args):
    cases = load_cases(args.data)
    out = args.out or ROOT / "runs" / args.backend
    out.mkdir(parents=True, exist_ok=True)
    config = run_config(args, cases)
    published = out / "summary.json"
    if published.exists() and json.loads(published.read_text(encoding="utf-8")).get("config") != config:
        raise ValueError("Existing report belongs to another run. Choose a new --out directory.")
    api_key = None
    new = 0
    total = len(cases) * len(CONDITIONS)
    db = sqlite3.connect(out / "progress.sqlite3", timeout=120)
    try:
        init_checkpoint(db, config)
        for case in cases:
            # Each request is a fresh conversation. Vary the order across questions.
            order = sorted(CONDITIONS, key=lambda c: hashlib.sha256(f"{case['id']}|{c}".encode()).digest())
            for condition in order:
                with db:
                    db.execute("BEGIN IMMEDIATE")
                    key = (case["id"], condition)
                    if db.execute("SELECT 1 FROM answers WHERE id=? AND condition=?", key).fetchone():
                        continue
                    if args.max_new is not None and new >= args.max_new:
                        count = db.execute("SELECT COUNT(*) FROM answers").fetchone()[0]
                        print(f"Saved {count}/{total}. Resume with the same output folder.")
                        return
                    item = model_input(case, condition)
                    if args.backend == "deepseek":
                        if api_key is None:
                            api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
                            if not api_key and sys.stdin.isatty():
                                api_key = getpass.getpass("DeepSeek API key (hidden): ").strip()
                            if not api_key:
                                raise ValueError("Set DEEPSEEK_API_KEY or run in an interactive terminal.")
                        prediction = deepseek_answer(item, args.model, api_key)
                    elif args.backend == "longest":
                        prediction = longest_answer(item)
                    else:
                        prediction = lexical_answer(item)
                    row = {"id": case["id"], "condition": condition, **prediction}
                    db.execute("INSERT INTO answers VALUES (?, ?, ?)",
                               (*key, json.dumps(row, ensure_ascii=False)))
                    new += 1
                if args.backend == "deepseek":
                    print(f"{case['id']} | {condition} | {prediction['prediction']}", flush=True)
        predictions = [json.loads(record) for (record,) in db.execute("SELECT record FROM answers")]
    finally:
        db.close()
    summary = write_report(out, cases, predictions, config)
    for cond, stats in summary["by_condition"].items():
        print(f"{cond:11}  {stats['correct']}/{stats['n']}  ({stats['accuracy']:.0%}), invalid={stats['invalid']}")
    for name, pair in summary["pairs"].items():
        print(f"{name}: lost {pair['correct_to_wrong']}/{pair['initially_correct']} initially correct,"
              f" gained {pair['wrong_to_correct']}, delta {pair['net_accuracy_change_pp']:+g} pp")
    print(f"Saved reports to {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("lexical", "longest", "deepseek"), default="lexical")
    parser.add_argument("--model", default="deepseek-flash", help="DeepSeek model ID")
    parser.add_argument("--data", type=Path, default=ROOT / "data/pilot.jsonl")
    parser.add_argument("--out", type=Path, help="Folder for this run and checkpoint")
    parser.add_argument("--max-new", type=int, help="Stop after this many NEW predictions")
    args = parser.parse_args()
    if args.max_new is not None and args.max_new < 0:
        parser.error("--max-new must be non-negative")
    try:
        run(args)
    except (ValueError, OSError, RuntimeError, sqlite3.Error, KeyError, IndexError, TypeError) as exc:
        print(f"Run stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
