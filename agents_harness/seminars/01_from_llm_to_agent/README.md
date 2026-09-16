# Семинар 1 — От LLM к агенту: демо-бенчмарк локальной ≤7B

Одна модель **Qwen/Qwen3-4B-Instruct-2507** в матрице:

```
3 бенча × 15 cherry-pick примеров
  × кванты Q4_K_M / Q8_0 / BF16   (на Ollama — влияние квантизации)
  × движки Ollama / LM Studio     (на одном кванте — экосистема запуска)
+ метрики инференса: TTFT, tok/s, RAM
```

| Бенч | Трек | Источник | Судья (детерминированный) |
|---|---|---|---|
| `toolcall` | tool use | BFCL V3: simple/multiple/parallel × 5 | имя функции + аргументы в списках допустимых значений |
| `rag` | retrieval | LitQA2 (futurehouse/lab-bench) | буква MCQ; 2 условия: closed / open (с key-passage) |
| `science` | наука | GPQA Diamond (гейтед: нужен `HF_TOKEN`) | буква MCQ |

**Честная оговорка:** 15 примеров = ±25 п.п. шума. Демо показывает трубку и
направление; статистику делают ДЗ-1 (полный прогон) и занятие 8 (eval).
Выборка — random с seed 42, без подгонки под успехи модели.

## Пререквизиты

- `ollama serve` с тегами `qwen3:4b-instruct-2507-{q4_K_M,q8_0,fp16}`
  и/или LM Studio сервер (:1234, `lmstudio-community/Qwen3-4B-Instruct-2507-GGUF`).
- Python-окружение: `openai`, `psutil`, `pandas`, `pyarrow`, `huggingface_hub`.
- Ядро ноутбука: `agents-venv`.

## Как работать

Главный сценарий — `lesson1_demo.ipynb`: markdown + ячейки `%run` поверх
скриптов из `scripts/`. Данные `data/` уже в репозитории — демо работает
офлайн; пересобрать их можно скриптом `fetch_benches.py`.

```python
%run scripts/preflight.py                     # проверить движки/модели/данные
%run scripts/run_bench.py --bench rag --engine ollama --quant q4
%run scripts/summarize.py                     # сводная таблица по прогонам
```

## Структура

```
01_from_llm_to_agent/
├── README.md           # этот файл
├── lesson1_demo.ipynb  # сценарий демо
├── scripts/
│   ├── config.py       # единственное место параметров (движки/модели, temp 0)
│   ├── fetch_benches.py# скачать датасеты → cherry-pick 15 (seed 42) → data/
│   ├── bench.py        # клиент (OpenAI-compat), метрики, судьи, логи
│   ├── run_bench.py    # драйвер: --bench --engine --quant [--limit N]
│   ├── preflight.py    # диагностика: движки/модели/данные
│   └── summarize.py    # logs/*.jsonl → сводная таблица
├── data/               # 15-пики: rag.json, toolcall.json
└── img/                # картинки из статей, на которые ссылается ноутбук
```

Свои прогоны складывай в `logs/` (создаётся автоматически) — в репозиторий
они не попадают.
