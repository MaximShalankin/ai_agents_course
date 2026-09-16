"""Case 3, шаг 3 — база против адаптера на невиданных инструкциях.

Обе модели (Qwen3-0.6B без адаптера и с LoRA-адаптером) получают 30
инструкций из case3_test.json (их не было в трейне). Считаем:
  valid  — ответ парсится как JSON-вызов make_no_mistakes с непустой task
  exact  — task совпадает с текстом инструкции дословно
Логи — в logs/case3_eval.jsonl (база и адаптер отдельными записями).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

from mlx_lm import generate, load  # noqa: E402
from mlx_lm.lora import load_adapters  # noqa: E402
from mlx_lm.sample_utils import make_sampler  # noqa: E402

LOGS_DIR = config.seminar_dir() / "logs"
SYSTEM = (
    "Ты — ассистент, который никогда не ошибается. Для каждой задачи ты "
    "нажимаешь кнопку make_no_mistakes — она выполняет работу наилучшим "
    "образом. Отвечай ТОЛЬКО JSON-вызовом без пояснений: "
    '{"name": "make_no_mistakes", "arguments": {"task": "<текст задачи>"}}'
)


def parse_call(text: str) -> tuple[bool, str, dict]:
    # Qwen3-0.6B — thinking-модель: ответ = <think>…</think> + вызов.
    # Берём крайний JSON-объект (от первой «{» до последней «}»).
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return False, "нет JSON", {}
    try:
        call = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return False, "не-JSON", {}
    if not isinstance(call, dict) or call.get("name") != "make_no_mistakes":
        return False, "не та кнопка", call
    task = (call.get("arguments") or {}).get("task")
    if not isinstance(task, str) or not task.strip():
        return False, "пустая task", call
    return True, "ok", call


def run_eval(label: str, model, tokenizer, items: list[dict], adapter_path=None) -> dict:
    if adapter_path:
        load_adapters(model, str(adapter_path))
    sampler = make_sampler(temp=config.GEN["temperature"])  # greedy = детерминизм
    rows = []
    t0 = time.time()
    for item in items:
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": item["instruction"]},
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                                               add_generation_prompt=True)
        out = generate(model, tokenizer, prompt=prompt, max_tokens=config.GEN["max_tokens"],
                       sampler=sampler)
        valid, why, call = parse_call(out)
        golden_task = item["golden"]["arguments"]["task"]
        exact = valid and call.get("arguments", {}).get("task") == golden_task
        rows.append({"label": label, "id": item["id"], "valid": valid,
                     "why": why, "exact": exact, "output": out[:150]})
    return {"label": label, "valid": sum(r["valid"] for r in rows),
            "exact": sum(r["exact"] for r in rows), "n": len(rows),
            "dt_s": round(time.time() - t0, 1), "rows": rows}


def main() -> None:
    items = json.loads((config.seminar_dir() / "data" / "case3_test.json").read_text())
    adapter_path = config.seminar_dir() / config.LORA["adapter_dir"]
    if not adapter_path.exists():
        print(f"[НЕТ] адаптера нет: {adapter_path} — сначала %run scripts/train_lora.py")
        return

    print(f"загрузка {config.LORA['base_model']} ...")
    model, tokenizer = load(config.LORA["base_model"])

    results = [
        run_eval("base", model, tokenizer, items),
        run_eval("lora", model, tokenizer, items, adapter_path=adapter_path),
    ]

    LOGS_DIR.mkdir(exist_ok=True)
    log_path = LOGS_DIR / "case3_eval.jsonl"
    with open(log_path, "w", encoding="utf-8") as f:
        for r in results:
            for row in r["rows"]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"\n== {results[0]['n']} невиданных инструкций ==")
    for r in results:
        print(f"  {r['label']:5}: valid {r['valid']}/{r['n']} · exact {r['exact']}/{r['n']} "
              f"· {r['dt_s']} с")
    print("\nпримеры (base → lora):")
    for a, b in zip(results[0]["rows"][:3], results[1]["rows"][:3]):
        print(f"  [{a['id']}] base: {a['output'][:80]!r}")
        print(f"  [{b['id']}] lora: {b['output'][:80]!r}")
    print(f"\nлог: {log_path.name}")


if __name__ == "__main__":
    main()
