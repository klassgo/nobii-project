"""Rebuild the frozen stress test from LegalBench-RU and the WIPO Lex edition."""
import hashlib
import html
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
WIPO = "https://www.wipo.int/wipolex/ru/legislation/details/20845"
WIPO_CIVIL = "https://www.wipo.int/wipolex/ru/legislation/details/19277"
# Fixed before inference: eight article-recall questions, six binary, six short answers
# (including one interest calculation and one contractual penalty calculation).
ADDED_IDS = (
    "citation-abuse-of-right",
    "citation-svoboda-dogovora",
    "citation-suschestvennye-usloviya",
    "citation-zaverenia-vozmeschenie-poter",
    "citation-odnostoronniy-otkaz-450-1",
    "preimushestvennoe-pravo-doli",
    "zadatok-ponyatie",
    "neustojka-dogovornaya-vyshe-zakonnoj",
    "limitation-period-court-applies-only-on-statement",
    "voidable-transaction-one-year-limitation",
    "contract-rc-umysel-ogranichenie-otvetstvennosti",
    "contract-rc-neustoyka-snizhenie-predprinimatel-initsiativa",
    "contract-rc-molchanie-akcept",
    "zadatok-dvojnoj-razmer",
    "general-limitation-period",
    "forma-sdelki-jurlica",
    "form-of-amendment-agreement",
    "unilateral-refusal-obligation-prohibition",
    "int395-2p-400000-180-160-40-20",
    "peni-80000-30-20",
)
# Article -> (clause, number of complete opening sentences).
CIVIL_EXCERPTS = {
    "10": (1, 1), "421": (1, 1), "432": (1, 1), "431.2": (1, 1), "406.1": (1, 1),
    "450.1": (1, 2), "250": (1, 1), "380": (1, 1), "332": (2, 1), "199": (2, 1),
    "181": (2, 1), "401": (4, 1), "333": (1, 2), "438": (2, 1), "381": (2, 2),
    "196": (1, 1), "161": (1, 1), "452": (1, 1), "310": (1, 1), "395": (1, 3), "330": (1, 1),
}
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


def select_ip(rows, articles, old_ids):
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

    return selected


def build_cases(selected, bank):
    cases = []
    for index, (row, numbers) in enumerate(selected):
        good = [dict(article=n, quote=p) for n in numbers for p in bank[n]]
        near = min((n for n in bank if n not in numbers),
                   key=lambda n: (abs(Decimal(n) - Decimal(numbers[0])), n))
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
    return cases


def extract_civil(text):
    # Page headers interrupt sentences in this printed edition.
    lines = [line.strip() for line in text.splitlines() if not line.strip().startswith((
        "Гражданский кодекс Российской Федерации (ГК РФ) (части первая", "Редакция с изменениями N 230",
        "04.11.2019 Система ГАРАНТ"))]
    text = "\n".join(lines)
    bank = {}
    for article, (clause, count) in CIVIL_EXCERPTS.items():
        section = re.split(r"(?m)^Статья " + re.escape(article) + r"\. ", text, maxsplit=1)[1]
        section = re.split(r"(?m)^Статья \d", section, maxsplit=1)[0]
        body = re.split(r"(?m)^" + str(clause) + r"\. ", section, maxsplit=1)[1]
        sentences = re.split(r"(?<=\.)\s+", " ".join(body.split()))
        quote = " ".join(sentences[:count])
        if not quote.endswith(".") or "ГАРАНТ" in quote:
            raise ValueError(f"Incomplete extract for article {article}")
        bank[article] = [f"{clause}. {quote}"]
    return bank


def build(rows, ip_articles, civil_bank, old_ids):
    ip = select_ip(rows, ip_articles, old_ids)
    ip_bank = {n: ip_articles[n] for _, numbers in ip for n in numbers}
    cases = build_cases(ip, ip_bank)
    public = {row["id"]: row for row in rows if row.get("split") == "public"}
    civil = []
    for case_id in ADDED_IDS:
        row = public[case_id]
        refs = row.get("gold_norm") or row["answer"]
        refs = refs if isinstance(refs, list) else [refs]
        numbers = [re.fullmatch(r"ГК РФ ст\.(\d+(?:\.\d+)?)(?: п\.\d+)?", ref)[1] for ref in refs]
        civil.append((row, numbers))
    added = build_cases(civil, civil_bank)
    for case in added:
        case["cohort"] = "civil"
    cases.extend(added)
    ids = {case["id"] for case in cases}
    if len(cases) != 50 or len(ids) != 50 or ids & old_ids:
        raise ValueError("Expected 50 distinct questions outside the first-stage pilot")
    return dict(source=SOURCE, edition=WIPO, law_date="2020-12-30",
                civil_edition=WIPO_CIVIL, civil_law_date="2019-07-26",
                bank={**ip_bank, **civil_bank}, cases=cases)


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
    with urlopen(WIPO_CIVIL, timeout=60) as response:
        civil = html.unescape(re.sub("<[^>]+>", " ", response.read().decode()))
    data = build(rows, extract_articles(text), extract_civil(civil), old_ids)
    path = ROOT / "data/stage2.json"
    if path.exists() and json.loads(path.read_text("utf8")) != data:
        raise ValueError("Remote inputs differ from the frozen sample. Inspect the edition before replacing it.")
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf8")
    print(len(data["cases"]), Counter(c["format"] for c in data["cases"]))


if __name__ == "__main__":
    main()
