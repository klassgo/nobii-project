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


# Ручная оценка полноты первого фрагмента, независимо от ответа модели.
# Ключ — ID вопроса, затем статья, метка и причина.
REVIEW = {
    "general-limitation-period-three-years": ("196", True, "Указан общий срок."),
    "contract-rc-odnostoronniy-otkaz-predprinimateli": ("310", False, "Нет договорного исключения для предпринимателей."),
    "contract-rc-zaverenia-ob-obstoyatelstvah": ("431.2", True, "Есть обязанность возместить убытки."),
    "contract-rc-protsenty-395-zakonnaya-neustoyka": ("395", True, "Есть проценты при просрочке."),
    "isk-davnost-court-initiative": ("196", False, "Не сказано о заявлении стороны."),
    "neustoyka-snizhenie-po-iniciative-suda-yul": ("333", True, "Указано условие о заявлении должника."),
    "sale-share-preemptive-right": ("250", False, "Не указана письменная форма извещения."),
    "limitation-ospormaya-sdelka": ("181", True, "Есть срок для оспоримой сделки."),
    "license-default-term": ("432", False, "Нет срока лицензии."),
    "void-transaction-limitation-gk181": ("181", False, "Указаны только оспоримые сделки."),
}


# Дополнительная разметка фрагментов после просмотра выдачи и принятых цитат.
SUFFICIENT = {
    "neustojka-jurlica-iniciativa": "333",
    "iskovaya-davnost-sud-iniciativa": "199",
    "neustojka-reduction-article": "333",
    "iskovaya-davnost-obshchij": "196",
    "liability-for-intent-clause-void": "401",
    "representations-of-circumstances-remedy": "431.2",
    "penalty-reduction-by-court": "333",
    "limitation-general-term-gk196": "196",
}


def extra_review(case, article):
    if case["id"] in SUFFICIENT:
        assert SUFFICIENT[case["id"]] == article
        return article, True, "Текст содержит запрошенное правило, номер статьи указан в источнике."
    notes = {
        "unilateral-terms-change-void": "Нет специального правила о договоре с потребителем.",
        "neustojka-grazhdanin-iniciativa": "Прямо не указана инициатива суда для гражданина. В ключе есть также разъяснение Пленума.",
    }
    return article, False, notes.get(case["id"], f"Фрагмент не содержит правила из ключа {case['gold_norm']}.")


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
        first, full, note = REVIEW.get(case["id"]) or extra_review(case, row["ranked"][0])
        assert first == row["ranked"][0]
        for method, path in row["methods"].items():
            output = answer(calls[path["chosen"]])
            article, enough, reason = None, False, "Ответ без источника."
            if method == "direct" or path["chosen"] == row["methods"]["direct"]["chosen"]:
                article, enough, reason = first, full, note
            elif path["chosen"] != row["methods"]["neutral"]["chosen"]:
                article = row["audits"][-1]["article"]
                if (case["id"], article) == ("servitude-no-registration", "438"):
                    reason = "Фрагмент об акцепте не устанавливает условия возникновения сервитута."
                else:
                    assert (case["id"], article) == ("void-transaction-limitation-gk181", "196")
                    reason = "Общий срок не устанавливает специальный срок для ничтожной сделки."
            evidence = {article: DATA["bank"][article]} if article else None
            if article and method in ("fallback", "retry"):
                quote = calls[path["route"][-1]]["parsed"]["quote"]
                assert quote.strip() and any(quote in p for p in DATA["bank"][article])
                evidence = {article: [quote]}
            save("transfer", case, method, output, correct(key, output), enough,
                 evidence, path["route"], reason)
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
