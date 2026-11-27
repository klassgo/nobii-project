"""Rebuild the 20-question pilot from the pinned public LegalBench-RU release."""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
REVISION = "090163977d0e9a58a5887a38ec144f95cb37e464"
URL = f"https://raw.githubusercontent.com/AlsKozlov/legalbench-ru/{REVISION}/publish/legalbench_ru.jsonl"
SOURCE_SHA256 = "4c63ca94fb87787e98f46f2ed013e41cef0c455c73943d4f850127062d3bca2a"
SEED = "legalbench-course-pilot-v1"
PER_DOMAIN = 5
FIELDS = ("id", "domain", "question", "choices", "answer", "norm_text", "distractor_text")


def rank(row):
    return hashlib.sha256(f"{SEED}|{row['id']}".encode()).hexdigest()


def select_cases(source):
    if hashlib.sha256(source).hexdigest() != SOURCE_SHA256:
        raise ValueError("Unexpected source checksum. Use the pinned release.")
    groups = defaultdict(list)
    for line in source.decode("utf-8").splitlines():
        item = json.loads(line)
        if item.get("split") != "public" or item.get("track") != "reasoning":
            continue
        if item["answer_type"] != "multiple_choice" or len(item["choices"]) != 4:
            continue
        if not all(item.get(key, "").strip() for key in ("norm_text", "distractor_text")):
            continue
        groups[item["domain"]].append(item)
    ordered = [sorted(groups[domain], key=rank) for domain in sorted(groups)]
    if len(ordered) != 4 or min(map(len, ordered)) < PER_DOMAIN:
        raise ValueError("Unexpected data coverage for this pilot")
    selected = [group[index] for index in range(PER_DOMAIN) for group in ordered]
    pilot = []
    for row in selected:
        clean = {key: row[key] for key in FIELDS}
        # В этих пяти проверенных записях context содержит именно факты.
        # У остальных вопросов уже есть фабула, а context может раскрывать ключ.
        if row["domain"] == "data-protection":
            clean["question"] = row["context"].strip() + "\n\n" + row["question"]
            clean["choices"] = [option[3:].strip() if option[:3] in ("A. ", "B. ", "C. ", "D. ") else option
                                for option in row["choices"]]
        pilot.append(clean)
    return pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Local original legalbench_ru.jsonl")
    parser.add_argument("--out", type=Path, default=ROOT / "data/pilot.jsonl")
    args = parser.parse_args()
    if args.source:
        source = args.source.read_bytes()
    else:
        with urlopen(URL, timeout=60) as response:
            source = response.read()
    cases = select_cases(source)
    content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in cases).encode("utf-8")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(content)
    print(f"{len(cases)} cases | SHA256 {hashlib.sha256(content).hexdigest()}")


if __name__ == "__main__":
    main()
