"""Rebuild additional passages and archive search fields from the cited WIPO edition."""
import argparse
import html
import json
import re
from pathlib import Path
from urllib.request import urlopen

from stage3 import ARCHIVE, ROOT, WIPO_CIVIL, freeze, read

FILE = ROOT / "data/audit_bank.json"
# Article/clause. A dash denotes an unnumbered passage.
SELECTION = """310/2 250/2 1235/4 181/1 1270/1 782/1 782/2 717/- 67.1/3 181.4/1
181.5/- 151/- 609/2 651/2 556/1 274/3 756/- 755/1 353/1 683/1 1274/1
1154/1 1149/1 437/2 426/1 708/1 314/2 181.2/4 181.2/5 181.4/5 200/1
310/3 1235/3 181.4/3 437/1 426/2 1154/2 200/2 683/2 274/2 1149/2
196/2 250/3 395/2 333/2 199/1 431.2/2 401/3 708/2 556/2 353/2""".split()
START = {"717": "Если иное не предусмотрено договором подряда", "151": "Если гражданину",
         "756": "При предъявлении требований", "181.5": "Если иное не предусмотрено законом"}
STOP = r"(?m)^(?:\d+(?:\.\d+)?\. |ГАРАНТ:|Информация об изменениях:|Глава |§ |См\. |Раздел |Подраздел )"


def build(page):
    notes = read(ARCHIVE)["notes"]
    if freeze(page)["notes"] != notes:
        raise ValueError("Unexpected archive edition")
    text = html.unescape(re.sub("<[^>]+>", " ", page))
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    body = "\n".join(line for line in lines if not line.startswith((
        "Гражданский кодекс Российской Федерации (ГК РФ) (части первая",
        "Редакция с изменениями N 230", "04.11.2019 Система ГАРАНТ")))
    parts = re.split(r"(?m)^Статья (\d+(?:\.\d+)?)\. ", body)
    sections = dict(zip(parts[1::2], parts[2::2], strict=True))

    def passage(article, clause):
        prefix = START[article] if clause == "-" else clause + ". "
        section = sections[article]
        pos = section.index("\n" + prefix) + 1
        tail = section[pos + len(prefix):]
        if (article, clause) == ("1274", "1"):
            tail = re.sub(r'(?s)Информация об изменениях:.*?(?=1\) цитирование)', '', tail)
            tail = tail.split("\n2) ")[0]
        return " ".join((prefix + re.split(STOP, tail)[0]).split())

    excerpts = {key: passage(*key.split("/")) for key in SELECTION}
    # The index contains neither dates nor law numbers from the amendment notes.
    index = {}
    for note in notes:
        clause, article = note["target"].split()[1::2]
        first = passage(article, clause)[len(clause)+2:]
        index[note["target"]] = re.split(r"(?<=[.:]) ", first, maxsplit=1)[0]
    return dict(url=WIPO_CIVIL, edition="2019-07-26", excerpts=excerpts, index=index)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--html", type=Path, help="Local copy of the WIPO Lex page")
    args = parser.parse_args()
    if args.html:
        page = args.html.read_text("utf8")
    else:
        with urlopen(WIPO_CIVIL, timeout=60) as response:
            page = response.read().decode()
    data = build(page)
    if FILE.exists() and read(FILE) != data:
        raise ValueError("Source has changed. Inspect before updating the snapshot.")
    FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf8")
