"""Recount answer quality and citation support from frozen transfer runs."""
import json

from stage3 import OUT, ROOT, answer, read
from stage2_report import correct


def summarize():
    calls = {c["hash"]: c for c in map(json.loads, (OUT / "calls.jsonl").read_text("utf8").splitlines())}
    items = read(OUT / "transfer_review.json")
    reviews = {(r["id"], r["proof"]): r for r in items}
    decisions = read(OUT / "decisions.json")["transfer"]
    questions = read(ROOT / "data/stage3-transfer.json")
    seen = set()
    for method in ("fallback", "retry"):
        hits = quoted = supported = 0
        for row, q in zip(decisions, questions, strict=True):
            assert q["id"] == row["id"]
            run = row["methods"][method]
            case = dict(format=q["answer_type"], gold=q["answer"], accept=q["accept"] or [])
            ok = correct(case, answer(calls[run["chosen"]]))
            hits += ok
            if run["chosen"] == row["methods"]["neutral"]["chosen"]:
                continue
            proof = run["route"][-1]
            key = (row["id"], proof)
            review = reviews[key]
            assert review["quote"] == calls[proof]["parsed"]["quote"]
            seen.add(key)
            quoted += 1
            supported += ok and review["supports"]
        yield method, hits, quoted, supported
    assert len(items) == len(reviews) == len(seen)


if __name__ == "__main__":
    print("Метод | По ключу | С принятой цитатой | Верно и подтверждено")
    for result in summarize():
        print(*result, sep=" | ")
