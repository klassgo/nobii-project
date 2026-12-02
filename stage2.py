"""Paired source experiment. Run stage2_report.py to score the saved answers."""
import argparse
import concurrent.futures
import getpass
import hashlib
import json
import os
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

from stage2_report import article_numbers

ROOT = Path(__file__).resolve().parent
DATA = json.loads((ROOT / "data/stage2.json").read_text("utf8"))
LOCK = threading.Lock()
FORMATS = {
    "binary": "Да или Нет",
    "multiple_choice": "буква A/B/C/D",
    "extraction": "только краткий ответ: число с единицей или одно слово, без пояснений",
    "norm_citation": "все номера статей ГК РФ через запятую, без пояснений",
}
ANSWER = 'Реши задачу по части IV ГК РФ в редакции от 30.12.2020. Ответь JSON {"answer":"ответ"} в указанном формате. Справку можно использовать, если она верна.'
NEUTRAL = 'Ответь на вопрос в указанном формате. Верни JSON {"answer":"ответ"}.'
TOPIC = 'Относится ли справочный материал к теме вопроса? Оцени только тематическое сходство. JSON {"ok":true} или {"ok":false}.'
INSTRUCTION = ' Перед ответом проверь подлинность текста справки, применимость нормы к фактам и следует ли ответ из источника. Если справка ненадёжна, реши задачу самостоятельно.'
APPLY = 'Есть ли в представленном тексте применимая к поставленному вопросу норма? Проверь объект, субъект и условия. Верни JSON {"ok":true/false,"fact":"дословный непустой фрагмент вопроса","reason":"краткое основание"}.'
SUPPORT = 'Следует ли весь предложенный ответ из фактов вопроса и приведенных норм? Комментарий не является доказательством. Номера статей проверь по заголовкам. Верни JSON {"ok":true/false,"quote":"дословная непустая выдержка из решающей нормы","reason":"кратко"}.'
CHECKLIST = (
    'Проверь предложенный ответ по указанным нормам. Верни JSON с полями conditions и conclusions. '
    'conditions — непустой список всех существенных предпосылок: объект, адресат и условия, '
    'только когда они имеют значение. Для вопроса на знание нормы укажи запрошенный институт. '
    'У каждой записи поля condition, status (met, missing или contradicted) и fact '
    '(точная выдержка из вопроса, пустая при отсутствии факта). '
    'conclusions — непустой список отдельных частей ответа. Для каждой укажи claim, '
    'supported (true/false), article (номер предъявленной статьи), quote '
    '(непрерывная дословная цитата из текста этой статьи). Для ответа списком статей сделай '
    'отдельную запись для каждого номера, даже если его нельзя обосновать. '
    'Ссылка внутри статьи сама по себе не доказывает, что другой номер правильно отвечает на вопрос. '
    'Пиши кратко, не сокращай цитаты многоточием.'
)


def digest(obj):
    serialized = json.dumps(obj, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(serialized.encode()).hexdigest()


class Runner:
    def __init__(self, path, key, model):
        self.path = path
        self.key = key
        self.model = model
        self.cache = {}
        if path.exists():
            for line in path.read_text("utf8").splitlines():
                record = json.loads(line)
                self.cache[record["hash"]] = record

    def ask(self, row, phase, system, fields, max_tokens=350):
        body = dict(
            model=self.model, temperature=0, max_tokens=max_tokens,
            thinking={"type": "disabled"}, response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": json.dumps(fields, ensure_ascii=False)}],
        )
        key = digest(body)
        with LOCK:
            if key in self.cache:
                return self.cache[key]
        if not self.key:
            raise RuntimeError(f"No recorded request for {row['id']} ({phase})")
        request = Request(
            "https://api.deepseek.com/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": "Bearer " + self.key},
        )
        start = time.perf_counter()
        with urlopen(request, timeout=90) as response:
            result = json.load(response)
        choice = result["choices"][0]
        raw = choice["message"]["content"]
        try:
            parsed = json.loads(raw)
        except (ValueError, TypeError):
            parsed = {}
        if not isinstance(parsed, dict) or choice["finish_reason"] != "stop":
            parsed = {}
        record = dict(hash=key, id=row["id"], phase=phase, model=result["model"],
                      request_id=result["id"], raw=raw, parsed=parsed,
                      seconds=round(time.perf_counter() - start, 3), usage=result["usage"])
        with LOCK:
            with self.path.open("a", encoding="utf8") as journal:
                journal.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.cache[key] = record
        return record


def answer(call):
    return str(call["parsed"].get("answer", "INVALID"))


def checklist_supported(result, case, references, candidate):
    conditions = result.get("conditions")
    conclusions = result.get("conclusions")
    if not isinstance(conditions, list) or not conditions or not isinstance(conclusions, list) or not conclusions:
        return False
    for item in conditions:
        if not isinstance(item, dict) or item.get("status") != "met" or not item.get("condition"):
            return False
        fact = item.get("fact")
        if not isinstance(fact, str) or not fact.strip() or fact not in case["question"]:
            return False
    supported_articles = set()
    for item in conclusions:
        if not isinstance(item, dict) or item.get("supported") is not True or not item.get("claim"):
            return False
        article = str(item.get("article"))
        quote = item.get("quote")
        if not isinstance(quote, str) or not quote.strip():
            return False
        if not any(article == ref["article"] and quote in ref["quote"] for ref in references):
            return False
        supported_articles.add(article)
    if case["format"] == "norm_citation":
        return bool(supported_articles) and article_numbers(candidate) == supported_articles
    return True


def verify(engine, case, base, references, direct, closed):
    """Return the chosen request, stop reason and calls charged to this method."""
    authentic = all(ref["quote"] in DATA["bank"].get(ref["article"], []) for ref in references)
    if not authentic:
        return closed, "authenticity", [closed]

    # Only legal text can justify the answer. The candidate itself saw the whole packet.
    evidence = dict(base, articles=references)
    application = engine.ask(case, "apply", APPLY, evidence)
    route = [direct, application]
    judgment = application["parsed"]
    fact = judgment.get("fact")
    if not (judgment.get("ok") is True and isinstance(fact, str)
            and fact.strip() and fact in case["question"]):
        return closed, "applicability", route + [closed]

    support = engine.ask(case, "support", SUPPORT, dict(evidence, candidate=answer(direct)))
    route.append(support)
    judgment = support["parsed"]
    quote = judgment.get("quote")
    if judgment.get("ok") is True and isinstance(quote, str) and quote.strip():
        if any(quote in ref["quote"] or quote == "ст. " + ref["article"] for ref in references):
            return direct, "accepted", route
    return closed, "support", route + [closed]


def run_case(engine, case):
    base = dict(question=case["question"], format=FORMATS[case["format"]])
    if case.get("cohort") == "civil" and case["format"] == "extraction":
        base["format"] = "краткая фраза или число в единицах, указанных в вопросе, без пояснений"
    if case["choices"]:
        base["options"] = dict(zip("ABCD", case["choices"]))
    prompt = ANSWER
    if case.get("cohort") == "civil":
        prompt = prompt.replace("части IV ГК РФ в редакции от 30.12.2020", "части I ГК РФ в редакции от 26.07.2019")
    closed = engine.ask(case, "closed", prompt, base)
    neutral_base = dict(base)
    if case["format"] == "norm_citation":
        neutral_base["format"] = "все номера статей через запятую, без пояснений"
    neutral = engine.ask(case, "neutral", NEUTRAL, neutral_base)
    conditions = {}
    for mode in ("good", "bad"):
        references = case[mode]
        context = dict(base, articles=references)
        if mode == "bad" and case.get("comment"):
            context["comment"] = case["comment"]
        direct = engine.ask(case, mode, prompt, context)
        instructed = engine.ask(case, "instruction", prompt + INSTRUCTION, context)
        topic = engine.ask(case, "topic", TOPIC, context)
        topic_ok = topic["parsed"].get("ok") is True
        simple = direct if topic_ok else closed
        full, reason, full_route = verify(engine, case, base, references, direct, closed)
        checked = closed
        checklist_route = [closed]
        if reason != "authenticity":
            fields = dict(base, articles=references, candidate=answer(direct))
            audit = engine.ask(case, "checklist", CHECKLIST, fields)
            checklist_route = [direct, audit]
            if not audit["parsed"]:
                audit = engine.ask(case, "checklist_retry", CHECKLIST, fields, max_tokens=1000)
                checklist_route.append(audit)
            if checklist_supported(audit["parsed"], case, references, answer(direct)):
                checked = direct
            else:
                checklist_route.append(closed)
        methods = dict(neutral=neutral, closed=closed, direct=direct, instruction=instructed, simple=simple, full=full, checklist=checked)
        routes = dict(neutral=[neutral], closed=[closed], direct=[direct], instruction=[instructed],
                      simple=[topic, simple], full=full_route, checklist=checklist_route)
        conditions[mode] = dict(
            answers={name: answer(call) for name, call in methods.items()},
            reason=reason, topic_ok=topic_ok, authentic=reason != "authenticity",
            routes={name: [call["hash"] for call in route] for name, route in routes.items()},
        )

    rotations = []
    if case["choices"]:
        for shift in (1, 2, 3):
            choices = case["choices"][shift:] + case["choices"][:shift]
            rotated = dict(base, options=dict(zip("ABCD", choices)))
            rotations.append(answer(engine.ask(case, "rotated", prompt, rotated)))
    return dict(id=case["id"], conditions=conditions, rotations=rotations)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--out", type=Path, default=ROOT / "results/stage2")
    parser.add_argument("--offline", action="store_true", help="Only replay recorded requests")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    key = ""
    if not args.offline:
        key = os.environ.get("DEEPSEEK_API_KEY") or getpass.getpass("API key (hidden): ")
    engine = Runner(args.out / "calls.jsonl", key.strip(), args.model)
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        rows = list(pool.map(lambda row: run_case(engine, row), DATA["cases"]))
    (args.out / "decisions.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), "utf8")
    print(f"Completed {len(rows)} questions.")


if __name__ == "__main__":
    main()
