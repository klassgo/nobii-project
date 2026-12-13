"""Дополнительные задания. Старые журналы остаются неизменными."""
import argparse
import getpass
import os
import json
from concurrent.futures import ThreadPoolExecutor

from stage3 import (ROOT, OUT, ARCHIVE, Runner, REQUEST, retrieve,
                    transfer_routes, read)

EXTRA = ROOT / "results/extra"


def questions():
    archive = read(ARCHIVE)
    original = archive["questions"]
    used = {q["gold"] for q in original}
    template = original[0]["question"]
    target = archive["notes"][original[0]["gold"]]["target"]
    more = [dict(id=f"archive-{i}", question=template.replace(target, n["target"]), gold=i)
            for i, n in enumerate(archive["notes"]) if i not in used]
    return original + more, read(ROOT/"data/stage3-transfer.json") + read(ROOT/"data/extra.json")


def generate():
    parser = argparse.ArgumentParser()
    parser.add_argument("--online", action="store_true")
    args = parser.parse_args()
    key = ""
    if args.online:
        key = os.getenv("DEEPSEEK_API_KEY") or getpass.getpass("API key: ")
    EXTRA.mkdir(exist_ok=True)
    engine = Runner(EXTRA/"calls.jsonl", key, "deepseek-flash")
    for line in (OUT/"calls.jsonl").read_text("utf8").splitlines():
        record = json.loads(line)
        engine.cache[record["hash"]] = record
    archive, transfer = questions()
    notes = read(ARCHIVE)["notes"]

    def ordinary(case):
        # Повторяем только три сравнения из итоговой таблицы.
        q = case["question"]
        first = retrieve(q, notes, False)
        found = retrieve(q, notes, True)
        def ask(i):
            return engine.ask(case, "archive", REQUEST,
                              dict(question=q, source=notes[i]["quote"]))["hash"]
        recall = engine.ask(case, "recall", REQUEST.split(" Если")[0], {"question":q})
        d = dict(first=first, found=found, recall=recall["hash"],
                 direct=ask(first), precise=ask(found))
        return dict(id=case["id"], conditions=dict(ordinary=d))

    with ThreadPoolExecutor(max_workers=5) as pool:
        legal = list(pool.map(lambda row: transfer_routes(engine, row), transfer))
        new = list(pool.map(ordinary, archive))
    (EXTRA/"decisions.json").write_text(json.dumps(dict(new=new, transfer=legal),
                                                 ensure_ascii=False, indent=2), "utf8")


if __name__ == "__main__":
    generate()
