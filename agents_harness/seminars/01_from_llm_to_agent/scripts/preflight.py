"""Префлайт демо: 30 секунд диагностики до запуска бенчей.

Проверяет: движки из config.ENGINES доступны, нужные модели на месте,
датасеты собраны, железо понятно. Что не готово — помечает ЧТО ДЕЛАТЬ.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench  # noqa: E402
import config  # noqa: E402


def check_engine(name: str, cfg: dict) -> None:
    root = cfg["base_url"].rsplit("/v1", 1)[0]
    try:
        with urlopen(f"{root}/v1/models", timeout=5) as r:
            models = [m.get("id") for m in json.load(r).get("data", [])]
        print(f"[OK]   {name}: {cfg['base_url']} — {len(models)} моделей")
        for q, tag in cfg["models"].items():
            mark = "OK  " if tag in models else "НЕТ "
            print(f"         [{mark}] {q}: {tag}")
    except Exception as e:  # noqa: BLE001
        print(f"[НЕТ]  {name}: {cfg['base_url']} недоступен ({type(e).__name__}) — "
              f"запусти движок (ollama serve / lms server start / llama-server)")


def main() -> None:
    print(f"host: {bench.host_info()}\n")
    print("== Движки ==")
    for name, cfg in config.ENGINES.items():
        check_engine(name, cfg)

    print("\n== Данные (15 cherry-pick на бенч) ==")
    for b, meta in config.BENCHES.items():
        p = bench.DATA_DIR / f"{b}.json"
        if p.exists():
            n = len(json.loads(p.read_text())["items"])
            print(f"[OK]   {b}: {p.name} ({n} примеров)")
        else:
            print(f"[НЕТ]  {b}: нет {p.name} — %run scripts/fetch_benches.py"
                  + (" --only science (нужен env HF_TOKEN)" if b == "science" else ""))

    print("\n== Логи ==")
    bench.LOGS_DIR.mkdir(exist_ok=True)
    logs = sorted(bench.LOGS_DIR.glob("*.log"))
    print(f"прогонов: {len(logs)}")
    for p in logs[-5:]:
        print(f"  {p.name}")


if __name__ == "__main__":
    main()
