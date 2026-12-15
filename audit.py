"""Offline, paired retrieval and source verification. No API calls or generation."""
import csv
import json
import math
import re
from collections import Counter

from expand import questions
from final import LABELS, extract
from freeze_audit import FILE
from stage3 import ARCHIVE, BASE, DATA, OUT, ROOT, answer, read
from stage3_score import archive_score, correct, paired

RESULT = ROOT / "results/audit.json"
QUERIES = ROOT / "data/archive_queries.tsv"


def stems(text):
    return {w[:5] for w in re.findall(r"[а-яё]{4,}", text.lower())}


def rank(question, docs):
    """Same score and tie rule as stage3.transfer_routes."""
    words = {k: stems(v) for k, v in docs.items()}
    freq = Counter(w for terms in words.values() for w in terms)
    query = stems(question)

    def score(key):
        common = query & words[key]
        return sum(math.log(1 + len(docs) / freq[w]) for w in sorted(common)) / math.sqrt(max(1, len(words[key])))

    return sorted(docs, key=lambda k: (-score(k), k))


def article(key):
    return key.split("/")[0]


def shingles(text):
    text = text.lower().replace("ё", "е")
    return {w[i:i+3] for w in re.findall("[а-я]{4,}", text) for i in range(len(w)-2)}


class Verifier:
    """Compare the candidate to other excerpts of the same article, without labels."""
    def __init__(self, docs):
        self.features = {k: shingles(v) for k, v in docs.items()}

    def accepts(self, question, key, threshold=0.25, contrast=True):
        query = shingles(question)
        target = self.features[key]
        if not query or len(query & target) < threshold * len(query):
            return False
        if contrast:
            for other, rival in self.features.items():
                if other != key and article(key) == article(other):
                    # Ignore shared words. Require more exclusive matches for this passage.
                    if len(query & (target - rival)) <= len(query & (rival - target)):
                        return False
        return True


def bank():
    return {k: " ".join(v) for k, v in DATA["bank"].items()}


def legal(labels=LABELS):
    old = bank()
    docs = {**old, **read(FILE)["excerpts"]}
    verifier = Verifier(docs)
    rows = []
    for case in questions()[1]:
        q = case["question"]
        positives = labels[case["id"]]["positive"]
        order = rank(q, docs)
        first = order[0]
        old_first = rank(q, old)[0]
        norms = case["gold_norm"]
        refs = set(re.findall(r"ГК РФ ст\.(\d+(?:\.\d+)?)", str(norms)))
        row = dict(id=case["id"], old_article=bool(refs & old.keys()),
                   new_article=bool(refs & {article(k) for k in docs}),
                   old_covered=bool(set(positives) & old.keys()), covered=bool(positives),
                   old_first=old_first, first=first, top3=order[:3],
                   old_hit=old_first in positives, hit=first in positives,
                   hit3=bool(set(positives) & set(order[:3])),
                   accept=verifier.accepts(q, first))
        selected = next((k for k in order[:3] if verifier.accepts(q, k)), None)
        row.update(selected=selected, selected_ok=selected in positives)
        if positives:
            # Keep correct hits unchanged. Replace only misses in the oracle arm.
            # Only the harness sees this pairing. Verification is pointwise.
            pos = first if first in positives else positives[0]
            neg = next(k for k in order if k not in positives)
            row.update(positive=pos, negative=neg, checks={})
            for name, threshold, contrast in [
                ("plain", .25, False), ("contrast", .25, True),
                ("loose", .15, True), ("strict", .35, True)
            ]:
                row["checks"][name] = [verifier.accepts(q, k, threshold, contrast)
                                       for k in (pos, neg)]
        rows.append(row)
    return rows


def summary(rows):
    totals = {key: sum(r[key] for r in rows) for key in
              ("old_article", "new_article", "old_covered", "covered", "old_hit", "hit", "hit3", "selected_ok")}
    gain = sum(r["hit"] and not r["old_hit"] for r in rows)
    loss = sum(r["old_hit"] and not r["hit"] for r in rows)
    totals.update(gains=gain, losses=loss, paired_p=paired(gain, loss))
    subset = [r for r in rows if r["covered"]]
    totals["accepted_top1"] = sum(r["accept"] for r in rows)
    totals["accepted_top3"] = sum(r["selected"] is not None for r in rows)
    totals["fixed"] = {}
    for mode in ("plain", "contrast", "loose", "strict"):
        pairs = [r["checks"][mode] for r in subset]
        totals["fixed"][mode] = dict(tp=sum(a for a, _ in pairs), fp=sum(b for _, b in pairs),
                                     both=sum(a and not b for a, b in pairs))
    totals["crossed"] = {
        "search_verifier": sum(r["hit"] and r["accept"] for r in subset),
        "search_oracle": totals["hit"],
        "oracle_verifier": totals["fixed"]["contrast"]["tp"],
        "oracle_oracle": len(subset),
    }
    totals["partition"] = dict(
        missing=len(rows)-len(subset),
        missed_rejected=sum(not r["hit"] and not r["accept"] for r in subset),
        missed_accepted=sum(not r["hit"] and r["accept"] for r in subset),
        found_rejected=sum(r["hit"] and not r["accept"] for r in subset),
        found_accepted=totals["crossed"]["search_verifier"],
    )
    return totals


def address(q):
    q = q.lower()
    art = re.search(r"\bст(?:\.|ать[яиею])\s*(\d+(?:\.\d+)?)\b", q)
    if not art:
        art = re.search(r"(\d+(?:\.\d+)?)-я статья", q)
    point = re.search(r"\bп(?:\.|ункт[аеу]?)\s*(\d+(?:\.\d+)?)\b", q)
    if not point:
        point = re.search(r"(перв|втор)\w* пункт", q)
        if point:
            return art[1] if art else None, {"перв": "1", "втор": "2"}[point[1]]
    return art[1] if art else None, point[1] if point else None


def archive_search(q, index, use_text):
    art, point = address(q)
    pool = {}
    for target, text in index.items():
        p, a = target.split()[1::2]
        if (not art or a == art) and (not point or p == point):
            pool[target] = text
    if len(pool) == 1:
        return next(iter(pool))
    if not pool or not use_text:
        return None
    ranked = rank(q, pool)
    return ranked[0] if stems(q) & stems(pool[ranked[0]]) else None


def archive():
    notes = read(ARCHIVE)["notes"]
    index = read(FILE)["index"]
    texts = [n["quote"] for n in notes]
    rows = []
    with QUERIES.open(encoding="utf8") as file:
        for case in csv.DictReader(file, delimiter="\t"):
            gold = int(case["gold"]) if case["gold"] else None
            q = case["question"]
            for method in ("original", "address", "context"):
                if method == "original":
                    value, hit = extract(q, texts)
                else:
                    target = archive_search(q, index, method == "context")
                    value, hit = extract(target, texts) if target else ("", None)
                rows.append(dict(mode=case["mode"], method=method, question=q, gold=gold,
                                 retrieved=hit, answer=value, source_ok=hit == gold,
                                 answer_ok=archive_score(notes[gold], value) if gold is not None else hit is None))
    return rows


def model_checks():
    """Frozen DeepSeek gate E, bypassing search. Keep the candidate answer identical."""
    calls = {}
    for folder in (BASE, OUT):
        for line in (folder / "calls.jsonl").read_text("utf8").splitlines():
            record = json.loads(line)
            calls[record["hash"]] = record
    rows = []
    for case, dec in zip(DATA["cases"], read(OUT/"decisions.json")["old"], strict=True):
        if case["id"] != dec["id"]:
            raise ValueError("Mismatched decisions")
        if case["kind"] == "comment":
            continue  # Both E prompts would contain the same evidence.
        good, bad = [dec["conditions"][mode]["E"] for mode in ("good", "bad")]
        candidate, other = [answer(calls[d["route"][0]]) for d in (good, bad)]
        rows.append(dict(id=case["id"], kind=case["kind"], matched=candidate == other,
                         correct=correct(case, candidate), good=good["chosen"] == good["route"][0],
                         bad=bad["chosen"] == bad["route"][0],
                         proof_calls=[d["route"][1] for d in (good, bad)]))
    return rows


def report():
    rows, trials, checks = legal(), archive(), model_checks()
    totals = summary(rows)
    # Sensitivity to treating indirect references as sufficient evidence.
    alternative = {k: v.copy() for k, v in LABELS.items()}
    for key in ("contract-rc-zaverenia-ob-obstoyatelstvah", "representations-of-circumstances-remedy"):
        alternative[key]["positive"] = ["431.2", "431.2/2"]
    alternative["interest-unlawful-retention-gk395"]["positive"] = ["395", "395/2"]
    totals["indirect"] = summary(legal(alternative))
    totals["archive"] = {}
    for group in ("address", "article", "free", "absent"):
        for method in ("original", "address", "context"):
            batch = [r for r in trials if r["mode"] == group and r["method"] == method]
            totals["archive"][group+"/"+method] = dict(n=len(batch), source=sum(r["source_ok"] for r in batch),
                                                       answer=sum(r["answer_ok"] for r in batch))
    totals["model"] = {}
    for kind in ("wrong_article", "unrelated"):
        batch = [r for r in checks if r["kind"] == kind and r["matched"] and r["correct"]]
        totals["model"][kind] = dict(n=len(batch), good=sum(r["good"] for r in batch),
                                     bad=sum(r["bad"] for r in batch),
                                     both=sum(r["good"] and not r["bad"] for r in batch))
    return dict(summary=totals, legal=rows, archive=trials, model=checks)


if __name__ == "__main__":
    result = report()
    RESULT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf8")
    print(json.dumps(result["summary"], indent=2))
