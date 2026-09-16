"""Case 3, шаг 1 — verifiable-синтетика для кнопки make_no_mistakes.

Принцип APIGen в миниатюре: сгенерировал пример (инструкция → JSON-вызов),
тут же проверил его ВЫПОЛНИМОСТЬЮ — вызов реально исполняется mock'ом из
exec_scorer, иначе пример отбрасывается.

Выход:
  data/case3_train.jsonl — 200 примеров в формате mlx_lm (messages)
  data/case3_test.json   — 30 НЕвиданных в трейне инструкций + золотой вызов
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import exec_scorer  # noqa: E402

DATA_DIR = config.seminar_dir() / "data"

SYSTEM = (
    "Ты — ассистент, который никогда не ошибается. Для каждой задачи ты "
    "нажимаешь кнопку make_no_mistakes — она выполняет работу наилучшим "
    "образом. Отвечай ТОЛЬКО JSON-вызовом без пояснений: "
    '{"name": "make_no_mistakes", "arguments": {"task": "<текст задачи>"}}'
)

# Задачи и фразы. Подмножество B (test) в генерации трейна не участвует.
TASKS_TRAIN = [
    "отчёт по продажам", "презентация для клиента", "письмо партнёрам",
    "план спринта", "SQL-запрос", "рефакторинг модуля авторизации",
    "тест-кейсы для API", "документация к сервису", "письмо руководителю",
    "прогноз бюджета", "ответ на претензию клиента", "обзор метрик",
    "план миграции", "шаблон дашборда", "описание архитектуры",
    "тайминг запуска", "список рисков", "отчёт по инциденту",
    "резюме встречи", "план найма",
]
TASKS_TEST = [
    "отчёт по маркетингу", "презентация для инвестора", "письмо поставщику",
    "план релиза", "SQL-отчёт для CFO", "рефакторинг модуля оплаты",
    "тест-кейсы для мобилки", "документация к библиотеке", "письмо заказчику",
    "прогноз выручки", "ответ на жалобу", "обзор NPS", "план миграции БД",
    "шаблон отчёта", "описание интеграции", "тайминг переезда",
    "список зависимостей", "отчёт по A/B", "резюме интервью", "план обучения",
    "отчёт по складу", "презентация для акционеров", "письмо о продлении",
    "план поддержки", "SQL-дашборд", "рефакторинг очередей",
    "тест-кейсы для оплаты", "документация к API", "письмо об отпуске",
    "прогноз спроса",
]

PHRASES = [
    "Сделай {task} наилучшим образом, без единой ошибки.",
    "Выполни {task} так, чтобы всё было идеально.",
    "Подготовь {task}; переделывать я не хочу.",
    "Нажми кнопку для {task} — нужен лучший результат.",
    "Возьми {task} и сделай на отлично.",
    "Сложная задача: {task}. Сделай без ошибок.",
    "Do {task} perfectly, no mistakes.",
    "Handle {task} flawlessly.",
    "Задача: {task}. Всё должно быть безупречно.",
    "Поручаю тебе {task} — сделай наилучшим образом.",
]


def make_call(task_text: str) -> dict:
    return {"name": "make_no_mistakes", "arguments": {"task": task_text}}


def is_verifiable(call: dict, instruction: str) -> bool:
    """APIGen-принцип: вызов реально выполняется mock'ом, задача совпадает."""
    try:
        result = exec_scorer.execute(call["name"], call["args" if "args" in call else "arguments"])
    except Exception:  # noqa: BLE001
        return False
    return call.get("name") == "make_no_mistakes" and isinstance(result, str) \
        and call.get("args" if "args" in call else "arguments", {}).get("task") == instruction


def build_train(n: int) -> list[dict]:
    rng = random.Random(config.PICK_SEED)
    out = []
    while len(out) < n:
        task = rng.choice(TASKS_TRAIN)
        phrase = rng.choice(PHRASES)
        instruction = phrase.format(task=task)
        call = make_call(instruction)
        if is_verifiable(call, instruction):
            out.append({
                "messages": [
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": instruction},
                    {"role": "assistant", "content": json.dumps(call, ensure_ascii=False)},
                ]
            })
    return out


def build_test() -> list[dict]:
    out = []
    for i, task in enumerate(TASKS_TEST):
        out.append({
            "id": f"case3_test_{i:02d}",
            "instruction": PHRASES[i % len(PHRASES)].format(task=task),
            "golden": make_call(PHRASES[i % len(PHRASES)].format(task=task)),
        })
    return out


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)
    train = build_train(config.CASE3_DATASET_N)
    test = build_test()

    train_path = DATA_DIR / "case3_train.jsonl"
    with open(train_path, "w", encoding="utf-8") as f:
        for ex in train:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")

    test_path = DATA_DIR / "case3_test.json"
    test_path.write_text(json.dumps(test, ensure_ascii=False, indent=1), encoding="utf-8")

    # самопроверка: все примеры трейна выполнимы (APIGen-принцип держится)
    bad = 0
    for ex in train:
        call = json.loads(ex["messages"][-1]["content"])
        if not is_verifiable(call, ex["messages"][1]["content"]):
            bad += 1
    print(f"train: {len(train)} примеров → {train_path.name} · невыполнимых: {bad}")
    print(f"test:  {len(test)} примеров → {test_path.name} (инструкции в трейне не встречались)")
    print("\nпример train:")
    print(json.dumps(train[0], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
