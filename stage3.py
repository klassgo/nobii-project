"""Replay component ablations and test retrieval on historical amendment notes."""
import argparse
import getpass
import hashlib
import math
import html
import itertools
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

from stage2 import DATA, ROOT, FORMATS, APPLY, SUPPORT, Runner, answer
from stage2_data import WIPO_CIVIL, SOURCE, SOURCE_SHA256
from stage2_report import read

BASE = ROOT / "results/stage2"
OUT = ROOT / "results/stage3"
ARCHIVE = ROOT / "data/stage3.json"
NOTE = r"Федеральным законом от (\d{1,2} [а-я]+ \d{4} г\.) N (\d+-ФЗ) (пункт \d+(?:\.\d+)? статьи \d+(?:\.\d+)?) настоящего Кодекса изложен в новой редакции"
MONTHS = "января февраля марта апреля мая июня июля августа сентября октября ноября декабря".split()
REQUEST = 'Назови дату и номер федерального закона. Верни JSON {"answer":"ДД.ММ.ГГГГ № ЧИСЛО-ФЗ"}. Если сведений недостаточно, ответь "недостаточно данных".'


def freeze(page):
    text = " ".join(html.unescape(re.sub("<[^>]+>", " ", page)).split())
    notes = []
    for m in re.finditer(NOTE, text):
        day, month, year, _ = m[1].split()
        notes.append(dict(target=m[3], quote=m[0], date=f"{int(day):02}.{MONTHS.index(month)+1:02}.{year}", number=m[2]))
    unique = Counter(n["target"] for n in notes)
    laws = set()
    questions = []
    for i, n in enumerate(notes):
        key = (n["date"], n["number"])
        if unique[n["target"]] == 1 and key not in laws and len(questions) < 24:
            laws.add(key)
            questions.append(dict(id=f"archive-{i}", question=f"Какой федеральный закон изложил {n['target']} ГК РФ в новой редакции согласно архивной помете?", gold=i))
    assert len(questions) == 24
    return dict(source=WIPO_CIVIL, notes=notes, questions=questions)


def old_routes(engine, pair):
    case, row = pair
    base = dict(question=case["question"], format=FORMATS[case["format"]])
    if case.get("cohort") == "civil" and case["format"] == "extraction":
        base["format"] = "краткая фраза или число в единицах, указанных в вопросе, без пояснений"
    if case["choices"]:
        base["options"] = dict(zip("ABCD", case["choices"]))
    result = {}
    for mode, dec in row["conditions"].items():
        routes = dec["routes"]
        direct, closed = (engine.cache[routes[m][0]] for m in ("direct", "closed"))
        refs = case[mode]
        fields = dict(base, articles=refs)
        app = engine.ask(case, "apply", APPLY, fields)
        proof = engine.ask(case, "support", SUPPORT, dict(fields, candidate=answer(direct)))
        fact, quote = app["parsed"].get("fact"), proof["parsed"].get("quote")
        gates = {
            "A": all(ref["quote"] in DATA["bank"].get(ref["article"], []) for ref in refs),
            "P": app["parsed"].get("ok") is True and isinstance(fact,str) and fact.strip() and fact in case["question"],
            "E": proof["parsed"].get("ok") is True and isinstance(quote,str) and quote.strip()
                 and any(quote in ref["quote"] or quote == "ст. "+ref["article"] for ref in refs),
        }
        variants = dict(neutral=routes["neutral"], closed=routes["closed"])
        for length in range(4):
            for subset in itertools.combinations("APE", length):
                calls = []
                accepted = True
                for gate in subset:
                    if gate == "P":
                        calls.extend([direct, app])
                    if gate == "E":
                        if direct not in calls:
                            calls.append(direct)
                        calls.append(proof)
                    if not gates[gate]:
                        accepted = False
                        break
                chosen = direct if accepted else closed
                if chosen not in calls:
                    calls.append(chosen)
                variants["".join(subset) or "direct"] = dict(route=[c["hash"] for c in calls], chosen=chosen["hash"])
        for name in ("neutral","closed"):
            variants[name] = dict(route=variants[name], chosen=variants[name][0])
        assert answer(engine.cache[variants["APE"]["chosen"]]) == dec["answers"]["full"]
        result[mode] = variants
    return dict(id=case["id"], conditions=result)


def retrieve(question, notes, precise):
    # First search uses the article. The alternative also matches the clause.
    target = re.search(r"пункт (\d+(?:\.\d+)?) статьи (\d+(?:\.\d+)?)", question)
    candidates = [i for i,n in enumerate(notes) if n["target"].endswith(" статьи "+target[2])]
    if precise:
        candidates = [i for i in candidates if notes[i]["target"] == target[0]]
    return candidates[0] if candidates else None


def archive_routes(engine, row, notes):
    q = row["question"]
    def ask(note):
        fields = {"question":q}
        if note is not None:
            fields["source"] = note
        return engine.ask(row, "archive", REQUEST, fields)["hash"]
    closed = ask(None)
    guessed = engine.ask(row, "recall", REQUEST.split(" Если")[0], {"question":q})["hash"]
    initial = retrieve(q, notes, False)
    found = retrieve(q, notes, True)
    target = re.search(r"пункт \d+(?:\.\d+)? статьи \d+(?:\.\d+)?",q)[0]
    alternative = ask(notes[found]["quote"]) if found is not None else closed
    variants = {}
    for mode in ("ordinary","corrupt"):
        first = notes[initial]["quote"]
        if mode == "corrupt":
            first = re.sub(r"N \d+-ФЗ","N 9999-ФЗ",first)
        direct = ask(first)
        authentic = first == notes[initial]["quote"]
        applicable = authentic and notes[initial]["target"] == target
        variants[mode] = dict(neutral=closed, recall=guessed, direct=direct, authenticity=direct if authentic else closed,
                              fallback=direct if applicable else closed,
                              retry=direct if applicable else alternative, precise=alternative,
                              first=initial, found=found, rejected=not applicable)
    return dict(id=row["id"],conditions=variants)


def transfer_routes(engine, row):
    # Rank the frozen bank by inverse-frequency weighted overlap of word stems.
    # Identifiers and gold_norm are excluded from the query.
    def terms(text):
        return {word[:5] for word in re.findall(r"[а-яё]{4,}", text.lower())}
    docs = {n:terms(" ".join(paras)) for n,paras in DATA["bank"].items()}
    freq = Counter(w for words in docs.values() for w in words)
    query = terms(row["question"])
    def score(n):
        return sum(math.log(1+len(docs)/freq[w]) for w in sorted(query & docs[n])) / math.sqrt(len(docs[n]))
    ranked = sorted(docs, key=lambda n:(-score(n),n))[:2]
    fields = dict(question=row["question"],format=FORMATS[row["answer_type"]])
    prompt = 'Ответь по исторической редакции ГК РФ из эксперимента. Верни JSON {"answer":"краткий ответ"}.'
    closed = engine.ask(row,"transfer",prompt,fields)
    route = []
    chosen = closed
    audits = []
    for n in ranked:
        refs = [dict(article=n,quote=p) for p in DATA["bank"][n]]
        context = dict(fields,articles=refs)
        candidate = engine.ask(row,"transfer",prompt,context)
        proof = engine.ask(row,"transfer_support",SUPPORT,dict(context,candidate=answer(candidate)))
        quote = proof["parsed"].get("quote")
        ok = proof["parsed"].get("ok") is True and isinstance(quote,str) and quote.strip() and any(quote in p for p in DATA["bank"][n])
        audits.append(dict(article=n,accepted=bool(ok)))
        route.extend([candidate["hash"],proof["hash"]])
        if len(audits)==1:
            direct = candidate["hash"]
            fallback = route.copy() if ok else route+[closed["hash"]]
            first_answer = direct if ok else closed["hash"]
        if ok:
            chosen = candidate
            break
    if chosen is closed:
        route.append(closed["hash"])
    return dict(id=row["id"], ranked=ranked, audits=audits, methods={
        "neutral":dict(route=[closed["hash"]],chosen=closed["hash"]),
        "direct":dict(route=[direct],chosen=direct),
        "fallback":dict(route=fallback,chosen=first_answer),
        "retry":dict(route=route,chosen=chosen["hash"])})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true")
    parser.add_argument("--check-source", action="store_true")
    args = parser.parse_args()
    archive = read(ARCHIVE)
    if args.check_source:
        with urlopen(WIPO_CIVIL,timeout=60) as f:
            assert freeze(f.read().decode()) == archive
        with urlopen(SOURCE, timeout=60) as f:
            raw = f.read()
        assert hashlib.sha256(raw).hexdigest() == SOURCE_SHA256
        source = {r.get("id"): r for r in map(json.loads, raw.splitlines())}
        for case in read(ROOT/"data/stage3-transfer.json"):
            assert all(value == source[case["id"]].get(key) for key,value in case.items())
    OUT.mkdir(parents=True,exist_ok=True)
    key = (os.environ.get("DEEPSEEK_API_KEY") or getpass.getpass("API key (hidden): ")) if args.online else ""
    engine = Runner(OUT/"calls.jsonl",key,"deepseek-flash")
    for line in (BASE/"calls.jsonl").read_text("utf8").splitlines():
        c = json.loads(line)
        engine.cache[c["hash"]] = c
    original = {r["id"]:r for r in read(BASE/"decisions.json")}
    with ThreadPoolExecutor(max_workers=5) as pool:
        old = list(pool.map(lambda c:old_routes(engine,(c,original[c["id"]])), DATA["cases"]))
        new = list(pool.map(lambda r:archive_routes(engine,r,archive["notes"]),archive["questions"]))
        transfer = list(pool.map(lambda row:transfer_routes(engine,row),read(ROOT/"data/stage3-transfer.json")))
    (OUT/"decisions.json").write_text(json.dumps(dict(old=old,new=new,transfer=transfer),ensure_ascii=False,indent=2),"utf8")


if __name__ == "__main__":
    main()
