"""Префлайт семинара занятия 2: 30 секунд диагностики до демо.

Проверяет: llama.cpp-сервер жив и модель на месте; стенд занятия 1
(toolcall.json) доступен для Case 2; mlx-lm установлен (Case 3); папки
data/logs на месте. Что не готово — помечает ЧТО ДЕЛАТЬ.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

DATA_DIR = config.seminar_dir() / "data"
LOGS_DIR = config.seminar_dir() / "logs"
L1_TOOLCALL = config.lesson01_dir() / "seminar" / "data" / "toolcall.json"


def main() -> None:
    print("== Движок (llama.cpp) ==")
    root = config.ENGINE["base_url"].rsplit("/v1", 1)[0]
    try:
        with urlopen(f"{root}/v1/models", timeout=5) as r:
            models = [m.get("id") for m in json.load(r).get("data", [])]
        print(f"[OK]   {config.ENGINE['base_url']} — {len(models)} моделей")
        tag = config.ENGINE["model"]
        mark = "OK  " if tag in models else "НЕТ "
        print(f"         [{mark}] {tag}")
    except Exception as e:  # noqa: BLE001
        print(f"[НЕТ]  {config.ENGINE['base_url']} недоступен ({type(e).__name__}) — "
              f"запусти llama-server (флаги как в семинаре зан. 1)")

    print("\n== Данные ==")
    if L1_TOOLCALL.exists():
        n = len(json.loads(L1_TOOLCALL.read_text())["items"])
        print(f"[OK]   стенд зан.1 toolcall.json ({n} примеров) — Case 2")
    else:
        print(f"[НЕТ]  нет {L1_TOOLCALL} — %run скрипта fetch_benches.py семинара зан. 1")

    case3 = DATA_DIR / "case3_train.jsonl"
    if case3.exists():
        n = sum(1 for _ in case3.open())
        print(f"[OK]   case3_train.jsonl ({n} примеров) — Case 3 датасет готов")
    else:
        print("[НЕТ]  case3_train.jsonl ещё не собран — %run scripts/make_dataset.py (этап Case 3)")

    print("\n== Case 3: mlx-lm ==")
    try:
        import mlx_lm  # noqa: F401
        print("[OK]   mlx-lm установлен — LoRA-тренировка доступна")
    except ImportError:
        print("[НЕТ]  mlx-lm не установлен — pip install mlx-lm (есть в requirements.txt)")

    print("\n== Папки ==")
    for d in (DATA_DIR, LOGS_DIR):
        d.mkdir(exist_ok=True)
        print(f"[OK]   {d.relative_to(config.seminar_dir())}")

    print("\n== Параметры демо ==")
    print(f"модель Case 1/2: {config.ENGINE['model']} · temp {config.GEN['temperature']}")
    print(f"модель Case 3:   {config.LORA['base_model']} · rank {config.LORA['rank']} · "
          f"iters {config.LORA['iters']} · датасет ≤ {config.CASE3_DATASET_N} примеров")


if __name__ == "__main__":
    main()
