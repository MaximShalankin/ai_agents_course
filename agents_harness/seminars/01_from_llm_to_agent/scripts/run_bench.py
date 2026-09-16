"""Драйвер прогона бенчмарка. Вызывается из ноутбука через %run.

Примеры:
    %run scripts/run_bench.py --bench toolcall --engine ollama --quant q4
    %run scripts/run_bench.py --bench rag --engine ollama --quant q8
    %run scripts/run_bench.py --bench science --engine lms --quant q4

Схема данных data/{bench}.json — единая для всех бенчей:
  toolcall: {id, category, messages, tools, expected_variants}
  rag:      {id, question, options{A..D}, correct, evidence}   (2 условия)
  science:  {id, question, options{A..D}, correct}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import config  # noqa: E402

MCQ_SYSTEM = (
    "Ты аккуратный ассистент. Ответь на вопрос, выбрав один вариант. "
    "В самом конце ответа напиши строку вида 'Answer: X', где X — буква варианта."
)


def build_mcq_messages(item: dict, with_evidence: bool) -> list:
    options = "\n".join(f"{letter}. {text}" for letter, text in item["options"].items())
    user = f"Вопрос: {item['question']}\n\nВарианты:\n{options}"
    if with_evidence and item.get("evidence"):
        evidence = item["evidence"][:6000]
        user = (f"Опираясь на отрывок ниже, ответь на вопрос.\n\n"
                f"Отрывок:\n{evidence}\n\n{user}")
    return [{"role": "system", "content": MCQ_SYSTEM},
            {"role": "user", "content": user}]


def run_one(bench_name: str, item: dict, client, model: str, gen: dict,
            condition: str | None = None) -> tuple[dict, tuple[bool, str], dict]:
    """Один пример: возвращает (metrics, judge, контекст для лога)."""
    if bench_name == "toolcall":
        metrics = bench.stream_chat(client, model, item["messages"],
                                    tools=item.get("tools"), gen=gen)
        verdict = bench.judge_toolcall(metrics, item["expected"])
        return metrics, verdict, {}
    # MCQ-бенчи
    with_ev = (condition == "open")
    messages = build_mcq_messages(item, with_evidence=with_ev)
    metrics = bench.stream_chat(client, model, messages, tools=None, gen=gen)
    verdict = bench.judge_mcq(metrics, item["correct"])
    return metrics, verdict, {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True, choices=list(config.BENCHES))
    ap.add_argument("--engine", required=True, choices=list(config.ENGINES))
    ap.add_argument("--quant", default="q4", choices=["q4", "q8", "bf16"])
    ap.add_argument("--limit", type=int, default=None,
                    help="взять первые N примеров (смоук-тест)")
    args = ap.parse_args()

    engine_cfg = config.ENGINES[args.engine]
    model = engine_cfg["models"][args.quant]
    data_path = bench.DATA_DIR / f"{args.bench}.json"
    if not data_path.exists():
        sys.exit(f"нет {data_path} — сначала запусти fetch_benches.py")

    data = json.loads(data_path.read_text(encoding="utf-8"))
    items = data["items"][: args.limit] if args.limit else data["items"]

    client = bench.make_client(engine_cfg)

    # Выгружаем ДРУГИЕ варианты модели из ollama: иначе /api/ps показывает все
    # загруженные ранее, и RAM-колонка сравнения квантов теряет смысл
    if args.engine == "ollama":
        import subprocess
        for tag in set(config.ENGINES["ollama"]["models"].values()):
            if tag != model:
                subprocess.run(["ollama", "stop", tag], capture_output=True)

    # ПРОГРЕВ: первый запрос к холодному движку включает загрузку модели
    # (десятки секунд для fp16) и портит TTFT — прогоняем один микро-запрос
    # до замеров, в лог он не попадает
    try:
        bench.stream_chat(client, model,
                          [{"role": "user", "content": "ping"}], None,
                          {"temperature": 0.0, "max_tokens": 4})
    except Exception as e:  # noqa: BLE001 — прогрев не должен валить прогон
        print(f"WARNING: прогрев не удался ({type(e).__name__}: {e})")
    ram_before = bench.ram_probe(args.engine, engine_cfg)

    # RAG-бенч: 2 условия (closed = без контекста, open = с абстрактом);
    # дельта между ними = вклад retrieval — это и показываем студентам
    conditions = ["closed", "open"] if args.bench == "rag" else [None]

    logger = bench.RunLogger(args.bench, args.engine, args.quant, model, len(items))
    idx = 0
    for condition in conditions:
        for item in items:
            idx += 1
            try:
                metrics, (ok, detail), _ = run_one(
                    args.bench, item, client, model, config.GEN, condition)
            except Exception as e:  # noqa: BLE001 — ошибка одного примера не валит прогон
                metrics = dict(ttft_s=None, total_s=None, n_tokens=0, tps_gen=None,
                               text="", tool_calls=[])
                ok, detail = False, f"ошибка запроса: {type(e).__name__}: {e}"[:200]
            logger.item(idx, item["id"], ok, metrics, detail, condition)

    ram_after = bench.ram_probe(args.engine, engine_cfg)
    summary = logger.summary(extra={"ram_before": ram_before, "ram": ram_after})

    tps_str = (f"{summary['tps_med']} tok/s" if summary.get("tps_med") is not None
               else "tps n/a (tool-call одним чанком)")
    print(f"{config.BENCHES[args.bench]['label']} | {args.engine}/{args.quant} "
          f"({model})")
    print(f"score: {summary['score']} ({summary['score_pct']}%)  "
          f"TTFT med {summary['ttft_med']}s  {tps_str}  RAM {ram_after}")
    for cond, cs in summary.get("conditions", {}).items():
        print(f"  [{cond}] {cs['score']} ({cs['score_pct']}%)")
    print(logger.last_line)


if __name__ == "__main__":
    main()
