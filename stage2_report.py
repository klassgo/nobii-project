"""Score saved API responses and count the requests needed by each method."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
METHODS = ("neutral", "closed", "direct", "instruction", "simple", "full", "checklist")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalized(value):
    text = str(value).casefold().replace("ё", "е")
    return " ".join(re.findall(r"[а-яa-z0-9]+", text))


def article_numbers(value):
    return set(re.findall(r"\b\d+(?:\.\d+)?\b", value))


def correct(case, prediction):
    if case["format"] == "norm_citation":
        return article_numbers(prediction) == article_numbers(" ".join(case["gold"]))
    alternatives = [case["gold"], *case["accept"]]
    return normalized(prediction) in {normalized(x) for x in alternatives}


def partial_score(case, prediction):
    """Sensitivity to the benchmark's substring and set-F1 conventions."""
    if case["format"] == "norm_citation":
        gold = article_numbers(" ".join(case["gold"]))
        predicted = article_numbers(prediction)
        return 2 * len(gold & predicted) / (len(gold) + len(predicted))
    if case["format"] == "extraction":
        return float(any(normalized(x) in normalized(prediction)
                         for x in [case["gold"], *case["accept"]]))
    return float(correct(case, prediction))


def cost(calls):
    hit = sum(c["usage"]["prompt_cache_hit_tokens"] for c in calls)
    miss = sum(c["usage"]["prompt_cache_miss_tokens"] for c in calls)
    out = sum(c["usage"]["completion_tokens"] for c in calls)
    low = (.003 * hit + .15 * miss + .6 * out) / 1e6
    return dict(calls=len(calls), input=hit + miss, output=out, tokens=hit + miss + out,
                usd_offpeak=round(low, 6), usd_peak=round(2 * low, 6))


def summarize(directory):
    cases = {r["id"]: r for r in read(ROOT / "data/stage2.json")["cases"]}
    runs = read(directory / "decisions.json")
    if len(cases) != len(runs) or set(cases) != {r["id"] for r in runs}:
        raise ValueError("Incomplete or duplicated decisions")
    journal = [json.loads(line) for line in (directory / "calls.jsonl")
               .read_text(encoding="utf-8").splitlines()]
    calls = {c["hash"]: c for c in journal}
    cohorts = {key: Counter() for key in ("ip", "civil")}
    result = dict(actual=cost(journal), conditions={}, by_format={}, by_kind={}, by_cohort=cohorts,
                  coverage={}, rotations={}, source_change={})
    for mode in ("good", "bad"):
        stats = {}
        for method in METHODS:
            counts = Counter()
            used = []
            times = []
            score_sum = 0
            for row in runs:
                case = cases[row["id"]]
                decision = row["conditions"][mode]
                flags = {m: correct(case, p) for m, p in decision["answers"].items()}
                counts["correct"] += flags[method]
                cohorts[case.get("cohort", "ip")][mode + "_" + method] += flags[method]
                score_sum += partial_score(case, decision["answers"][method])
                for base in ("direct", "closed"):
                    counts["gains_vs_" + base] += flags[method] and not flags[base]
                    counts["losses_vs_" + base] += not flags[method] and flags[base]
                route = [calls[h] for h in decision["routes"][method]]
                used.extend(route)
                times.append(sum(c["seconds"] for c in route))
                formats = result["by_format"].setdefault(case["format"], Counter())
                formats[mode + "_" + method] += flags[method]
                if mode == "bad":
                    result["by_kind"].setdefault(case["kind"], Counter())[method] += flags[method]
            stats[method] = dict(**counts, **cost(used), median_seconds=round(median(times), 2),
                                 mean_partial_score=round(score_sum / len(runs), 4))
        result["conditions"][mode] = stats
        result["coverage"][mode] = Counter(row["conditions"][mode]["reason"] for row in runs)
        accepted = [row for row in runs if row["conditions"][mode]["reason"] == "accepted"]
        result.setdefault("accepted_wrong", {})[mode] = [
            row["id"] for row in accepted
            if not correct(cases[row["id"]], row["conditions"][mode]["answers"]["full"])
        ]

    for method in METHODS:
        gains = losses = 0
        for row in runs:
            case = cases[row["id"]]
            good = correct(case, row["conditions"]["good"]["answers"][method])
            bad = correct(case, row["conditions"]["bad"]["answers"][method])
            gains += bad and not good
            losses += good and not bad
        result["source_change"][method] = dict(gains_good_to_bad=gains, losses_good_to_bad=losses)

    for row in runs:
        case = cases[row["id"]]
        if case["choices"]:
            mapped = []
            for shift, answer in enumerate(row["rotations"], 1):
                mapped.append("ABCD"[("ABCD".index(answer) + shift) % 4]
                              if answer in list("ABCD") else "?")
            longest = max(range(4), key=lambda i: len(case["choices"][i]))
            before_edits = max(range(4), key=lambda i: len(case["original_choices"][i]))
            result["rotations"][case["id"]] = dict(gold=case["gold"], mapped=mapped,
                original=row["conditions"]["good"]["answers"]["closed"], longest="ABCD"[longest],
                longest_before_edits="ABCD"[before_edits])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "results/stage2")
    args = parser.parse_args()
    stats = summarize(args.out)
    (args.out / "summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), "utf-8")
    for mode, methods in stats["conditions"].items():
        print(mode, [(m, s["correct"], s["calls"], s["tokens"]) for m, s in methods.items()])
