"""Case 1 — три режима одного вызова инструмента.

Режимы:
  free_json  — модели НЕ передаются tools; просим её саму выдать JSON-вызов
  native     — OpenAI-совместимый tools=[...] (native tool calling)
  grammar    — constrained decoding: GBNF-грамматика запрещает невалидные токены

Один и тот же запрос прогоняется CASE1_RUNS раз в каждом режиме; первый
прогон режима стримит токены (показать механику), остальные — тихо
(замер). Итог: таблица «режим × валидность × токены» + JSONL-лог.

Демо выполняется заранее; в классе показываются лог и один живой стрим.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

LOGS_DIR = config.seminar_dir() / "logs"

# Запрос → ожидаемый инструмент. Модель может и «промахнуться» — это часть демо.
PROMPTS = [
    {"prompt": "Какая погода в Москве?", "tool": "get_weather"},
    {"prompt": "Сколько строк в файле report.txt?", "tool": "count_lines"},
]

# GBNF-грамматики под два инструмента демо: запрещают любой вызов, кроме
# правильного. В учебных целях — «рельсы», на которых ошибка невозможна.
GRAMMARS = {
    "get_weather": r'''
root   ::= "{" ws "\"name\":" ws "\"get_weather\"" ws "," ws "\"arguments\":" ws "{" ws "\"city\":" ws string ws "}" ws "}"
string ::= "\"" [^"]* "\""
ws     ::= [ \t\n]*
''',
    "count_lines": r'''
root   ::= "{" ws "\"name\":" ws "\"count_lines\"" ws "," ws "\"arguments\":" ws "{" ws "\"path\":" ws string ws "}" ws "}"
string ::= "\"" [^"]* "\""
ws     ::= [ \t\n]*
''',
}
# pydantic 

FREE_SYSTEM = (
    "Ты — агент, вызывающий инструменты. Отвечай ТОЛЬКО JSON вида "
    '{"name": "...", "arguments": {...}} без пояснений.'
)


def tool_schemas() -> list[dict]:
    """config.TOOLS → OpenAI-формат списка tools."""
    return [{"type": "function", "function": {"name": n, **rest}}
            for n, rest in config.TOOLS.items()]


def expected_arg_keys(tool: str) -> set[str]:
    return set(config.TOOLS[tool]["parameters"]["required"])


def is_valid_call(text: str, expected_tool: str) -> tuple[bool, str]:
    """Валиден ли вызов: JSON парсится, name = ожидаемый, required args на месте."""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return False, "не-JSON"
    if not isinstance(obj, dict):
        return False, "не объект"
    name = obj.get("name")
    if name != expected_tool:
        return False, f"не тот инструмент: {name!r}"
    args = obj.get("arguments", {})
    missing = expected_arg_keys(expected_tool) - set(args)
    if missing:
        return False, f"нет аргументов: {sorted(missing)}"
    return True, "ok"


def run_free(client: OpenAI, prompt: str) -> str:
    r = client.chat.completions.create(
        model=config.ENGINE["model"],
        messages=[{"role": "system", "content": FREE_SYSTEM},
                  {"role": "user", "content": prompt}],
        temperature=config.GEN["temperature"],
        max_tokens=config.GEN["max_tokens"],
    )
    return r.choices[0].message.content or ""


def run_native(client: OpenAI, prompt: str) -> str:
    r = client.chat.completions.create(
        model=config.ENGINE["model"],
        messages=[{"role": "user", "content": prompt}],
        tools=tool_schemas(),
        temperature=config.GEN["temperature"],
        max_tokens=config.GEN["max_tokens"],
        # pydantic schema <- todo:
    )
    tc = r.choices[0].message.tool_calls
    if not tc:
        return r.choices[0].message.content or ""
    return json.dumps({"name": tc[0].function.name,
                       "arguments": json.loads(tc[0].function.arguments or "{}")},
                      ensure_ascii=False)


def run_grammar(client: OpenAI, prompt: str, tool: str) -> str:
    """llama.cpp: поле grammar запрещает токены вне GBNF."""
    r = client.chat.completions.create(
        model=config.ENGINE["model"],
        messages=[{"role": "user", "content": prompt}],
        temperature=config.GEN["temperature"],
        max_tokens=config.GEN["max_tokens"],
        extra_body={"grammar": GRAMMARS[tool]},
    )
    return r.choices[0].message.content or ""


MODES = [
    ("free_json", run_free, None),
    ("native", run_native, None),
    ("grammar", run_grammar, "grammar_tool"),
]


def main() -> None:
    client = OpenAI(base_url=config.ENGINE["base_url"], api_key="local")
    LOGS_DIR.mkdir(exist_ok=True)
    log_path = LOGS_DIR / "case1.jsonl"
    out = []

    print(f"движок: {config.ENGINE['base_url']} · модель {config.ENGINE['model']} · "
          f"temp {config.GEN['temperature']} · {config.CASE1_RUNS} прогонов/режим\n")

    for prompt_idx, item in enumerate(PROMPTS):
        prompt, expected = item["prompt"], item["tool"]
        print(f"== Запрос: «{prompt}» (ожидаем {expected}) ==")

        for mode, fn, _ in MODES:
            ok = 0
            tokens = []
            dt = []
            preview = None
            for run in range(config.CASE1_RUNS):
                t0 = time.time()
                text = fn(client, prompt, expected) if mode == "grammar" else fn(client, prompt)
                dt.append(time.time() - t0)
                if run == 0:
                    # первый прогон — механика: печатаем, что сгенерировала модель
                    preview = text
                valid, why = is_valid_call(text, expected)
                ok += int(valid)
                # токены: берём из ответа, если клиент отдал usage
                rec = {"mode": mode, "prompt_idx": prompt_idx, "run": run,
                       "valid": valid, "why": why, "dt_s": round(dt[-1], 2),
                       "raw": text[:200]}
                out.append(rec)
            avg_t = sum(dt) / len(dt)
            print(f"  [{mode:9}] валидно {ok}/{config.CASE1_RUNS} · "
                  f"средн. {avg_t:.2f} с/прогон")
            print(f"      первый прогон: {preview[:120]!r}")

    with open(log_path, "w", encoding="utf-8") as f:
        for rec in out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nлог: {log_path}")
    print("\n== Итог ==")
    print("Свободный JSON: модель сама строит вызов — иногда ошибается.")
    print("Native tools:   формат гарантирован API, но имя/аргументы выбирает модель.")
    print("GBNF:           грамматика запрещает ошибку — валидность 100%, но выбор за нас.")


if __name__ == "__main__":
    main()
