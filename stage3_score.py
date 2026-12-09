"""Offline evaluation; the two disputed questions remain in the original strict score."""
import json
import math
import re
from collections import Counter
from statistics import median

from stage3 import BASE, OUT, ROOT, DATA, ARCHIVE, MONTHS, read, answer
from stage2_report import correct, normalized, cost

DISPUTED = {
    "ip-citation-software-as-work": "Вопрос охватывает программы и базы данных; в ключе только статья 1261. Базы данных отдельно описаны в ст. 1260.",
    "unilateral-refusal-obligation-prohibition": "Вопрос о предпринимателях совмещает общий запрет и исключение по договору (ст. 310, пп. 1–2). Ключ допускает только отрицательный ответ.",
}
ALIASES = {
    "forma-sdelki-jurlica": ["в письменной форме", "в простой письменной форме", "простой письменной", "простой письменной форме"],
    "ip-tz-compensation-multiplier": ["двукратном размере"],
}


def semantic(case, output):
    if case["format"] == "norm_citation" and "соответственно" in case["question"]:
        nums = r"\b\d+(?:\.\d+)?\b"
        return re.findall(nums, output) == re.findall(nums, " ".join(case["gold"]))
    if case["id"].startswith(("int395-", "peni-")):
        value = re.fullmatch(r"([\d\s]+)\s*(?:₽|руб\.?|рублей)?", output.strip().lower())
        return bool(value and int("".join(value[1].split())) == int(case["gold"]))
    return correct(case, output) or normalized(output) in {
        normalized(s) for s in ALIASES.get(case["id"], [])}


def archive_score(note, output):
    text = output.strip().lower()
    for i, month in enumerate(MONTHS, 1):
        text = re.sub(r"(\d{1,2}) " + month + r" (\d{4})", lambda m:f"{int(m[1]):02}.{i:02}.{m[2]}", text)
    match = re.fullmatch(r"(\d{2}\.\d{2}\.\d{4})(?:\s*г\.?)?\s*(?:№|n)?\s*(\d+)\s*[-–‑]?\s*фз\.?",text)
    return bool(match and (match[1], match[2]+"-ФЗ") == (note["date"],note["number"]))


def paired(gains, losses):
    n = gains + losses
    return min(1, 2 * sum(math.comb(n,i) for i in range(min(gains,losses)+1)) / 2**n)


def main():
    calls = {}
    for folder in (BASE,OUT):
        records = [json.loads(l) for l in (folder/"calls.jsonl").read_text("utf8").splitlines()]
        calls.update({r["hash"]:r for r in records})
    result = dict(new_api=cost(records),old={},archive={},transfer={})
    decisions = read(OUT/"decisions.json")
    cases = {c["id"]:c for c in DATA["cases"]}
    archive = read(ARCHIVE)
    for mode in ("good","bad"):
        totals = {}
        for m in decisions["old"][0]["conditions"][mode]:
            strict = meaning = gains = losses = 0
            used = []
            times = []
            for row in decisions["old"]:
                c = cases[row["id"]]
                methods = row["conditions"][mode]
                route = methods[m]
                output = answer(calls[route["chosen"]])
                strict += correct(c, output)
                if c["id"] not in DISPUTED:
                    meaning += semantic(c,output)
                direct = correct(c,answer(calls[methods["direct"]["chosen"]]))
                gains += correct(c,output) and not direct
                losses += direct and not correct(c,output)
                path = [calls[h] for h in route["route"]]
                times.append(sum(x["seconds"] for x in path))
                used.extend(path)
            totals[m] = dict(strict=strict,semantic=meaning,gains=gains,losses=losses,
                             paired_p_vs_direct=paired(gains,losses),median_sec=round(median(times),2),**cost(used))
        result["old"][mode] = totals
    for mode in ("ordinary","corrupt"):
        totals = {}
        for m in ("neutral","recall","direct","authenticity","fallback","retry","precise"):
            used = []; flags = []; gains = losses = abstain = 0
            for q,row in zip(archive["questions"], decisions["new"],strict=True):
                assert row["id"]==q["id"]
                d = row["conditions"][mode]
                call = calls[d[m]]
                used.append(call)
                note = archive["notes"][q["gold"]]
                ok = archive_score(note,answer(call))
                abstain += "недостаточно" in answer(call).lower() or "не могу" in answer(call).lower()
                base = archive_score(note,answer(calls[d["fallback"]]))
                gains += ok and not base
                losses += base and not ok
                flags.append(ok)
            totals[m] = dict(correct=sum(flags),abstain=abstain,gains=gains,losses=losses,
                             paired_p_vs_fallback=paired(gains,losses),**cost(used))
        result["archive"][mode] = totals
    transfer = read(ROOT/"data/stage3-transfer.json")
    for m in ("neutral","direct","fallback","retry"):
        used=[]; hits=0
        for c,r in zip(transfer,decisions["transfer"],strict=True):
            assert c["id"]==r["id"]
            route=r["methods"][m]
            used.extend(calls[h] for h in route["route"])
            hits += correct(dict(format=c["answer_type"],gold=c["answer"],accept=c["accept"] or []),answer(calls[route["chosen"]]))
        result["transfer"][m]=dict(correct=hits,**cost(used))
    (OUT/"summary.json").write_text(json.dumps(result,ensure_ascii=False,indent=2),"utf8")
    print("Сохранено в", OUT/"summary.json")


if __name__=="__main__":
    main()
