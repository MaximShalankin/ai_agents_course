"""Case 2 — устройство бенчмарка: два скорера на 15 задачах BFCL V3.

Часть A (демо-крючок): две сконструированные пары «ответ модели vs эталон»,
где скореры расходятся:
  - AST pass / exec fail: вызов структурно верен, но файла нет — исполнение падает;
  - AST fail / exec pass: «moscow» vs «Москва» — структура разошлась, а
    результат исполнения совпал.

Часть B (честный замер): 15 задач стенда занятия 1 прогоняются через
llama-server (native tools), ответы пишутся в logs/case2_answers.jsonl,
скоринг — в logs/case2_scores.jsonl. Смотрим, где скореры согласны, где нет.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from openai import OpenAI

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ast_scorer  # noqa: E402
import config  # noqa: E402
import exec_scorer  # noqa: E402

LOGS_DIR = config.seminar_dir() / "logs"
TOOLCALL_JSON = config.lesson01_dir() / "seminar" / "data" / "toolcall.json"


def part_a_demo() -> None:
    print("== A. Где скореры расходятся (две пары) ==\n")

    print("1) AST pass, exec FAIL — структура верна, но вызов падает:")
    pred = [{"name": "count_lines", "args": {"path": "report.txt"}}]
    exp = [{"name": "count_lines", "args": {"path": ["report.txt"]}}]
    ok_a, why_a = ast_scorer.ast_match(pred, exp)
    ok_e, why_e = exec_scorer.exec_match(pred, exp)
    print(f"   AST:       {ok_a} ({why_a})")
    print(f"   executable: {ok_e} ({why_e})")
    print("   вывод: AST видит форму, а не мир — файла нет, вызов упал.\n")

    print("2) AST FAIL, exec pass — форма разошлась, результат совпал:")
    pred = [{"name": "get_weather", "args": {"city": "moscow"}}]
    exp = [{"name": "get_weather", "args": {"city": ["Москва"]}}]
    ok_a, why_a = ast_scorer.ast_match(pred, exp)
    ok_e, why_e = exec_scorer.exec_match(pred, exp)
    print(f"   AST:       {ok_a} ({why_a})")
    print(f"   executable: {ok_e} ({why_e})")
    print("   вывод: исполнение терпимее к форме — результат один и тот же.\n")


PY_TYPE_MAP = {"float": "number", "str": "string", "int": "integer",
               "list": "array", "dict": "object", "bool": "boolean"}


def normalize_schema_types(tools: list[dict]) -> list[dict]:
    """BFCL V3 хранит схемы с Python-типами («float», «list»), а
    llama-server строит grammar-парсер только по JSON Schema. Приводим
    типы к стандарту рекурсивно; у array без items добавляем items: string.
    """
    import copy
    out = copy.deepcopy(tools)

    def walk(node):
        if isinstance(node, dict):
            if "type" in node:
                node["type"] = PY_TYPE_MAP.get(node["type"], node["type"])
                if node["type"] == "array" and "items" not in node:
                    node["items"] = {"type": "string"}
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    for t in out:
        walk(t)
    return out


def ask_model(client: OpenAI, item: dict) -> list[dict]:
    """native-режим: модель получает tools задачи, возвращаем её вызовы."""
    r = client.chat.completions.create(
        model=config.ENGINE["model"],
        messages=item["messages"],
        tools=normalize_schema_types(item["tools"]),
        temperature=config.GEN["temperature"],
        max_tokens=config.GEN["max_tokens"],
        timeout=config.GEN["timeout_s"],
    )
    msg = r.choices[0].message
    if not msg.tool_calls:
        return []
    out = []
    for tc in msg.tool_calls:
        args = {}
        try:
            args = json.loads(tc.function.arguments or "{}")
        except json.JSONDecodeError:
            args = {"_raw": tc.function.arguments}
        out.append({"name": tc.function.name, "args": args})
    return out


def part_b_run() -> None:
    print("== B. 15 задач BFCL V3 через llama-server (native tools) ==\n")
    client = OpenAI(base_url=config.ENGINE["base_url"], api_key="local")
    data = json.loads(TOOLCALL_JSON.read_text())
    LOGS_DIR.mkdir(exist_ok=True)
    ans_path = LOGS_DIR / "case2_answers.jsonl"
    score_path = LOGS_DIR / "case2_scores.jsonl"

    rows = []
    t0 = time.time()
    with open(ans_path, "w", encoding="utf-8") as f_ans, \
         open(score_path, "w", encoding="utf-8") as f_score:
        for item in data["items"]:
            pred = ask_model(client, item)
            a_ok, a_why = ast_scorer.ast_match(pred, item["expected"])
            e_ok, e_why = exec_scorer.exec_match(pred, item["expected"])
            f_ans.write(json.dumps({
                "id": item["id"], "category": item["category"],
                "predicted": pred, "expected": item["expected"],
            }, ensure_ascii=False) + "\n")
            f_score.write(json.dumps({
                "id": item["id"], "category": item["category"],
                "ast": a_ok, "ast_why": a_why,
                "exec": e_ok, "exec_why": e_why,
            }, ensure_ascii=False) + "\n")
            rows.append((item["id"], item["category"], a_ok, e_ok, a_why, e_why))
            print(f"  {item['id']:20} ast={'V' if a_ok else 'X'}  exec={'V' if e_ok else 'X'}"
                  + (f"   [{a_why[:70]}]" if not a_ok else ""))

    n = len(rows)
    agree = sum(1 for r in rows if r[2] == r[3])
    diverged = [r for r in rows if r[2] != r[3]]
    print(f"\nсогласны: {agree}/{n} · разошлись: {len(diverged)} · "
          f"время: {time.time() - t0:.1f} с")
    for r in diverged:
        print(f"  РАСХОЖДЕНИЕ: {r[0]} ast={r[2]} exec={r[3]} — {r[4][:60]} / {r[5][:60]}")
    print(f"\nлоги: {ans_path.name}, {score_path.name}")


def main() -> None:
    part_a_demo()
    part_b_run()


if __name__ == "__main__":
    main()
