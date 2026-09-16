"""Сводка по всем прогонам: logs/*.jsonl -> таблица для ноутбука.

Каждый .jsonl — один прогон (бенч × движок × квант). Сводим в таблицу:
score% / TTFT med / tok-s med / RAM. Для RAG отдельно по условиям
closed/open: дельта = вклад retrieval в качество.

Запуск:  %run scripts/summarize.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402


def main() -> None:
    runs = []
    for p in sorted(bench.LOGS_DIR.glob("*.jsonl")):
        try:
            d = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        meta, s = d["meta"], d["summary"]
        row = {
            "run": p.stem.replace("_", " ", 3),
            "bench": meta["bench"], "engine": meta["engine"], "quant": meta["quant"],
            "model": meta["model"].split("/")[-1],
            "score": s["score_pct"], "n": meta["n_items"],
            "ttft": s.get("ttft_med"), "tps": s.get("tps_med"),
            "ram": (s.get("ram") or "").split(":")[-1].strip(),
        }
        for cond, cs in (s.get("conditions") or {}).items():
            row[f"{cond}%"] = cs["score_pct"]
        runs.append(row)

    if not runs:
        sys.exit("логов нет — сначала запусти run_bench.py")

    # у RAG-прогонов score = среднее двух условий; показываем отдельно
    print(f"{'bench':<10}{'engine':<10}{'quant':<6}{'score%':>7}{'ttft':>7}"
          f"{'tok/s':>8}  {'RAM':<14}условия")
    print("-" * 78)
    for r in runs:
        conds = " ".join(f"{k}={v}%" for k, v in r.items()
                         if k in ("closed%", "open%"))
        tps = f"{r['tps']:.0f}" if isinstance(r["tps"], (int, float)) else "-"
        ttft = f"{r['ttft']:.2f}" if isinstance(r["ttft"], (int, float)) else "-"
        print(f"{r['bench']:<10}{r['engine']:<10}{r['quant']:<6}{r['score']:>7}"
              f"{ttft:>7}{tps:>8}  {r['ram']:<14}{conds}")

    # markdown-таблица для ноутбука
    md = ["| bench | engine | quant | score % | TTFT med | tok/s | RAM | closed | open |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in runs:
        tps = f"{r['tps']:.0f}" if isinstance(r["tps"], (int, float)) else "-"
        ttft = f"{r['ttft']:.2f}" if isinstance(r["ttft"], (int, float)) else "-"
        md.append(f"| {r['bench']} | {r['engine']} | {r['quant']} | {r['score']} | "
                  f"{ttft} | {tps} | {r['ram']} | "
                  f"{r.get('closed%', '-')} | {r.get('open%', '-')} |")
    out = bench.LOGS_DIR / "summary.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n→ {out.relative_to(bench.SEMINAR_DIR)} (markdown для ноутбука)")


if __name__ == "__main__":
    main()
