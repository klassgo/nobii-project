"""Check the two proposed edits with the upstream LegalBench-RU scorer."""
import json
import sys
from pathlib import Path

from stage3 import OUT


def main():
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
    from score import score_extraction, score_norm_f1

    rows = [json.loads(line) for line in (OUT / "legalbench_proposal.jsonl").read_text("utf8").splitlines()]
    citation, refusal = rows
    examples = [
        (citation, score_norm_f1, "ГК РФ ст.1261", 1),
        (citation, score_norm_f1, "ГК РФ ст.1260", 0),
        (refusal, score_extraction, "не допускается", 1),
        (refusal, score_extraction, "допускается", 0),
        (refusal, score_extraction, "Нет ограничений на отказ", 0),
    ]
    for row, score, output, expected in examples:
        actual = score(row, output)
        if actual != expected:
            raise ValueError(f"{row['id']}: {output!r}, получено {actual}, ожидалось {expected}")
        print(row["id"], output, actual)


if __name__ == "__main__":
    main()
