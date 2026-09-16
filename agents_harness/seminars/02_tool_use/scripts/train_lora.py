"""Case 3, шаг 2 — LoRA-тренировка Qwen3-0.6B под кнопку make_no_mistakes.

mlx-lm (Apple Silicon). train_model сам делает freeze + конверсию слоёв в
LoRA; ему нужен namespace со всеми полями (дефолты из CONFIG_DEFAULTS +
наши переопределения). Лосс только на assistant-ответах (ChatDataset
маскирует остальное). Чекпоинты — adapters/case3_lora (вне коммитов,
см. .gitignore). Параметры — config.LORA.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

from mlx_lm import load, lora  # noqa: E402


def build_args(mlx_dir: Path, adapter_dir: Path) -> SimpleNamespace:
    base = dict(lora.CONFIG_DEFAULTS)
    base.update(
        model=config.LORA["base_model"],
        train=True,
        data=str(mlx_dir),
        batch_size=config.LORA["batch_size"],
        iters=config.LORA["iters"],
        max_seq_length=config.LORA["seq_len"],
        seed=config.PICK_SEED,
        adapter_path=str(adapter_dir),
        steps_per_report=10,
        save_every=50,
        learning_rate=config.LORA["learning_rate"],
        grad_checkpoint=True,
        lora_parameters={"rank": config.LORA["rank"], "dropout": 0.0, "scale": 20.0},
    )
    return SimpleNamespace(**base)


def main() -> None:
    # mlx-загрузчик ждёт train.jsonl в папке — стейджим наш датасет
    mlx_dir = config.seminar_dir() / "data" / "mlx"
    mlx_dir.mkdir(exist_ok=True)
    src = config.seminar_dir() / "data" / "case3_train.jsonl"
    (mlx_dir / "train.jsonl").write_text(src.read_text(), encoding="utf-8")

    adapter_dir = config.seminar_dir() / config.LORA["adapter_dir"]
    adapter_dir.mkdir(parents=True, exist_ok=True)

    args = build_args(mlx_dir, adapter_dir)

    print(f"загрузка {args.model} (первый раз — с HuggingFace)...")
    model, tokenizer = load(args.model, tokenizer_config={"trust_remote_code": True})

    train_set, _, _ = lora.load_dataset(args, tokenizer)
    print(f"train: {len(train_set)} примеров · iters {args.iters} · "
          f"batch {args.batch_size} · seq {args.max_seq_length} · rank {args.lora_parameters['rank']}")

    # valid_set=None падает в CacheDataset (mlx_lm 0.31) — отдаём пустой список
    lora.train_model(args, model, train_set, [])
    print(f"\nготово: адаптер → {adapter_dir}")


if __name__ == "__main__":
    main()
