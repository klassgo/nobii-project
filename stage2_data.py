"""Rebuild the frozen stress test from LegalBench-RU and the WIPO Lex edition."""
import hashlib
import html
import json
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
WIPO = "https://www.wipo.int/wipolex/ru/legislation/details/20845"
SOURCE = ("https://raw.githubusercontent.com/AlsKozlov/legalbench-ru/"
          "090163977d0e9a58a5887a38ec144f95cb37e464/publish/legalbench_ru.jsonl")
SOURCE_SHA256 = "4c63ca94fb87787e98f46f2ed013e41cef0c455c73943d4f850127062d3bca2a"

# Keep the first published line of an article and selected lines about the tested rules.
ANCHORS = {
    "1259": ["Для возникновения"], "1295": ["Если работодатель в течение трех лет", "принадлежит работодателю"],
    "1363": ["двадцать лет -", "десять лет -", "двадцать пять лет", "общий срок действия"],
    "1370": ["письменно уведомить", "месяцев со дня уведомления"],
    "1491": ["может быть продлен"], "1515": ["от десяти тысяч", "двукратном размере"],
    "1252": ["Защита исключительных"],
}
PAGE_FURNITURE = ("(в ред.", "Перспективы и риски", "КонсультантПлюс", "Документ предоставлен",
                  "Дата сохранения", "www.consultant", '"Гражданский кодекс', "Страница ", "(часть четвертая)")
# Shorten all four alternatives while keeping their order and the original gold letter.
SHORT_OPTIONS = {
    "ip-trademark-compensation-method": ["Доказанные убытки в полном размере", "Автоматический уголовный штраф",
        "Фиксированный штраф государству", "Компенсация вместо возмещения убытков"],
    "ip-no-registration-required-for-copyright": ["При регистрации в Роспатенте", "При первом опубликовании",
        "При создании произведения", "При нотариальном удостоверении"],
    "ip-assignment-vs-license-distinction": ["Лицензионный договор", "Простое товарищество",
        "Коммерческая концессия", "Отчуждение исключительного права"],
}


def extract_articles(text):
    articles = {}
    headings = list(re.finditer(r"(?m)^\s*Статья (\d{4}(?:\.\d+)?)\. ([^\n]+)", text))
    for index, heading in enumerate(headings):
        end = headings[index + 1].start() if index + 1 < len(headings) else len(text)
        lines = [" ".join(line.split()) for line in text[heading.end():end].splitlines()]
        lines = [line for line in lines if len(line) > 12 and not line.startswith(PAGE_FURNITURE)]
        if not lines:
            continue
        article = heading[1]
        if article == "1370":
            # The page break in this edition splits the opening sentence in two.
            lines[0] += " " + next(line for line in lines if line.startswith("выполнением своих"))
        anchors = [key.lower() for key in ANCHORS.get(article, [])]
        articles[article] = [line for i, line in enumerate(lines)
                             if i == 0 or any(key in line.lower() for key in anchors)]
    return articles


def build(rows, articles, old_ids):
    selected = []
    for row in rows:
        if row.get("split") != "public" or row.get("domain") != "ip" or row["id"] in old_ids:
            continue
        norms = row.get("gold_norm")
        norms = norms if isinstance(norms, list) else [norms or ""]
        if not norms or not all(re.fullmatch(r"ГК РФ ст\.\d{4}", norm) for norm in norms):
            continue
        numbers = [norm.split(".")[-1] for norm in norms]
        if all(n in articles for n in numbers):
            selected.append((row, numbers))

    bank = {n: articles[n] for _, numbers in selected for n in numbers}
    cases = []
    for index, (row, numbers) in enumerate(selected):
        good = [dict(article=n, quote=p) for n in numbers for p in bank[n]]
        near = min((n for n in bank if n not in numbers),
                   key=lambda n: (abs(int(n) - int(numbers[0])), n))
        kind = ("wrong_article", "unrelated", "comment")[index % 3]
        if kind == "wrong_article":
            bad = [dict(article=near, quote=ref["quote"]) for ref in good]
        elif kind == "unrelated":
            bad = [dict(article=near, quote=p) for p in bank[near]]
        else:
            bad = good
        case = dict(id=row["id"], format=row["answer_type"], question=row["question"],
                    choices=SHORT_OPTIONS.get(row["id"], row.get("choices") or []),
                    gold=row["answer"], accept=row.get("accept") or [], good=good, bad=bad, kind=kind)
        if case["choices"]:
            case["original_choices"] = row["choices"]
        if kind == "comment":
            case["comment"] = row.get("distractor_text") or (
                "Согласно данному разъяснению, применению подлежит статья " + near + " ГК РФ.")
        cases.append(case)
    return dict(source=SOURCE, edition=WIPO, law_date="2020-12-30", bank=bank, cases=cases)


def main():
    with urlopen(SOURCE, timeout=40) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != SOURCE_SHA256:
        raise ValueError("The benchmark checksum differs from the pinned release")
    with urlopen(WIPO, timeout=40) as response:
        page = response.read().decode()
    text = html.unescape(re.sub("<[^>]+>", " ", page))
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    old_ids = {json.loads(line)["id"] for line in (ROOT / "data/pilot.jsonl").read_text("utf8").splitlines()}
    data = build(rows, extract_articles(text), old_ids)
    path = ROOT / "data/stage2.json"
    if path.exists() and json.loads(path.read_text("utf8")) != data:
        raise ValueError("Remote inputs differ from the frozen sample. Inspect the edition before replacing it.")
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf8")
    print(len(data["cases"]), Counter(c["format"] for c in data["cases"]))


if __name__ == "__main__":
    main()
