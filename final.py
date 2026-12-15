"""Итоговое сравнение без сети. В поиске доступны только тексты помет."""
import json
import re
import argparse
from expand import EXTRA, questions as extended_questions

from stage3 import ARCHIVE, BASE, DATA, MONTHS, OUT, ROOT, answer, read
from stage3_score import archive_score, correct

ADDRESS = re.compile(r"пункт \d+(?:\.\d+)? статьи \d+(?:\.\d+)?\b")
LAW = re.compile(r"от (\d+) (\w+) (\d{4}) г\. N (\d+-ФЗ)")


def extract(question, texts):
    address = ADDRESS.search(question)
    if not address:
        return "", None
    hits = [i for i, text in enumerate(texts)
            if address[0] in ADDRESS.findall(text)]
    if len(hits) != 1:
        return "", None
    law = LAW.search(texts[hits[0]])
    if not law or law[2] not in MONTHS:
        return "", None
    date = f"{int(law[1]):02}.{MONTHS.index(law[2])+1:02}.{law[3]}"
    return f"{date} № {law[4]}", hits[0]


LABELS = read(ROOT / "data/audit_labels.json")


def evidence_for(row, method, calls):
    """Score the entire source of the chosen answer, never the length of its quote."""
    path = row["methods"][method]
    if path["chosen"] == row["methods"]["neutral"]["chosen"]:
        return None, None
    if method == "direct":
        return row["ranked"][0], None
    index = 0 if method == "fallback" else len(row["audits"]) - 1
    audit = row["audits"][index]
    article = audit["article"]
    quote = calls[path["route"][-1]]["parsed"]["quote"]
    if not audit["accepted"] or not quote.strip() or not any(quote in p for p in DATA["bank"][article]):
        raise ValueError(f"Inconsistent audit for {row['id']}")
    return article, quote


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extended", action="store_true")
    extended = parser.parse_args().extended
    calls = {}
    for folder in ([BASE, OUT, EXTRA] if extended else [BASE, OUT]):
        for line in (folder / "calls.jsonl").read_text("utf8").splitlines():
            record = json.loads(line)
            calls[record["hash"]] = record
    decisions = read((EXTRA if extended else OUT) / "decisions.json")
    archive = read(ARCHIVE)
    questions = read(ROOT / "data/stage3-transfer.json")
    if extended:
        archive["questions"], questions = extended_questions()
    texts = [n["quote"] for n in archive["notes"]]
    rows = []

    def save(group, case, method, output, ok, enough, evidence, route, reason=""):
        rows.append(dict(group=group, id=case["id"], method=method, answer=output,
                         correct=ok, sufficient=enough, supported=ok and enough,
                         evidence=evidence, reason=reason, calls=len(route),
                         tokens=sum(calls[h]["usage"]["total_tokens"] for h in route)))

    for case, row in zip(archive["questions"], decisions["new"], strict=True):
        assert case["id"] == row["id"]
        d = row["conditions"]["ordinary"]
        for method in ("recall", "direct", "precise", "rules"):
            if method == "rules":
                output, index = extract(case["question"], texts)
                route = []
            else:
                route = [d[method]]
                output = answer(calls[d[method]])
                index = {"recall": None, "direct": d["first"], "precise": d["found"]}[method]
            gold = case["gold"]
            save("archive", case, method, output, archive_score(archive["notes"][gold], output),
                 index == gold, texts[index] if index is not None else None, route)

    for case, row in zip(questions, decisions["transfer"], strict=True):
        assert case["id"] == row["id"]
        key = dict(format=case["answer_type"], gold=case["answer"], accept=case["accept"] or [])
        label = LABELS[case["id"]]
        for method, path in row["methods"].items():
            output = answer(calls[path["chosen"]])
            article, quote = evidence_for(row, method, calls)
            enough = article in label["positive"]
            evidence = {article: DATA["bank"][article]} if article else None
            reason = label["basis"] if article else "Ответ без источника."
            save("transfer", case, method, output, correct(key, output), enough,
                 evidence, path["route"], reason)
            rows[-1]["accepted_quote"] = quote
            if extended:
                # Отдельная чувствительность к записи номера и единицы срока.
                equivalents = {
                    "ai-gov-citation-free-use": ["1274"],
                    "public-offer-article-gk": ["437"],
                    "public-contract-article-gk": ["426"],
                    "prinyatie-nasledstva-srok": ["6 месяцев"],
                    "meeting-protocol-mandatory-form-181-2": ["ст. 181.2"],
                    "ooo-osu-notarial-confirmation-art67": ["пункт 3 статьи 67.1"],
                }
                rows[-1]["adjusted"] = rows[-1]["correct"] or output in equivalents.get(case["id"], [])

    summary = {}
    for row in rows:
        label = row["group"] + "/" + row["method"]
        totals = summary.setdefault(label, {})
        for field in ("correct", "sufficient", "supported", "calls", "tokens", "adjusted"):
            if field not in row:
                continue
            totals[field] = totals.get(field, 0) + row[field]
    print(json.dumps(summary, indent=2))
    result = dict(summary=summary, rows=rows)
    path = EXTRA/"final.json" if extended else ROOT/"results/final.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf8")


if __name__ == "__main__":
    main()
