"""Общая библиотека демо-бенчмарка: клиент, метрики, судьи, логирование.

Один и тот же клиент работает с любым движком из config.ENGINES — все они
говорят OpenAI-совместимым протоколом. Метрики снимаем на клиенте по стриму,
поэтому они сравнимы между движками (а не из внутренних счётчиков движка).
"""

from __future__ import annotations

import json
import re
import statistics
import subprocess
import time
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen

from openai import OpenAI

SEMINAR_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = SEMINAR_DIR / "data"
LOGS_DIR = SEMINAR_DIR / "logs"


# ---------------------------------------------------------------------------
# Клиент и замер одного запроса
# ---------------------------------------------------------------------------

def make_client(engine_cfg: dict) -> OpenAI:
    return OpenAI(base_url=engine_cfg["base_url"], api_key="bench", timeout=180.0)


def stream_chat(client: OpenAI, model: str, messages: list, tools: list | None,
                gen: dict) -> dict:
    """Один стриминговый запрос. Возвращает метрики + собранный ответ.

    Метрики по чанкам стрима:
      ttft_s   — время до первого содержательного чанка (токен или tool-call)
      total_s  — полная latency
      n_chunks — число чанков (приближение числа токенов; точное число
                 берём из usage, если движок его прислал)
    """
    kwargs = dict(model=model, messages=messages, stream=True,
                  temperature=gen["temperature"], max_tokens=gen["max_tokens"])
    if tools:
        kwargs["tools"] = tools
        kwargs["tool_choice"] = "auto"
    # без этого движки не присылают финальный usage (точное число токенов)
    kwargs["stream_options"] = {"include_usage": True}

    t0 = time.perf_counter()
    ttft = None
    n_chunks = 0
    text_parts: list[str] = []
    tool_calls: list[dict] = []  # [{id, name, args_str}]
    usage = None

    try:
        stream = client.chat.completions.create(**kwargs)
    except Exception:  # noqa: BLE001 — сервер без stream_options (старые сборки)
        kwargs.pop("stream_options", None)
        stream = client.chat.completions.create(**kwargs)
    for chunk in stream:
        if not chunk.choices:
            # финальный чанк с usage (include_usage) может быть без choices
            usage = getattr(chunk, "usage", None) or usage
            continue
        choice = chunk.choices[0]
        delta = choice.delta
        piece = getattr(delta, "content", None)
        tcs = getattr(delta, "tool_calls", None)
        has_payload = (piece and piece.strip()) or tcs
        if has_payload:
            if ttft is None:
                ttft = time.perf_counter() - t0
            n_chunks += 1
        if piece:
            text_parts.append(piece)
        if tcs:
            for tc in tcs:
                idx = tc.index or 0
                while len(tool_calls) <= idx:
                    tool_calls.append({"id": "", "name": "", "args": ""})
                if tc.id:
                    tool_calls[idx]["id"] = tc.id
                if tc.function and tc.function.name:
                    tool_calls[idx]["name"] += tc.function.name
                if tc.function and tc.function.arguments:
                    tool_calls[idx]["args"] += tc.function.arguments
        usage = getattr(chunk, "usage", None) or usage

    total = time.perf_counter() - t0
    gen_time = max(total - (ttft or 0.0), 1e-6)
    usage_tokens = usage.completion_tokens if (usage and usage.completion_tokens) else None
    n_tokens = usage_tokens or n_chunks
    # ollama отдаёт tool-call одним всплеском (не стримит по токенам) — фаза
    # генерации на клиенте ≈ 0 и tok/s получается бессмысленным. Для ответов
    # только с tool_calls честно ставим tps = None; скорость смотрим по total_s
    if tool_calls and not text_parts:
        tps = None
    else:
        tps = round((n_tokens - 1) / gen_time, 1) if n_tokens > 1 else None

    return {
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "total_s": round(total, 3),
        "n_tokens": n_tokens,
        "tps_gen": round(tps, 1) if isinstance(tps, (int, float)) else tps,
        "text": "".join(text_parts),
        "tool_calls": tool_calls,
    }


# ---------------------------------------------------------------------------
# Судьи (детерминированные; LLM-as-judge — тема занятия 8, сюда не входит)
# ---------------------------------------------------------------------------

def _scalar_eq(a, b) -> bool:
    """Скалярное равенство с допуском для чисел; bool строго отдельным типом."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) < 1e-6
    return a == b


_OMITTED = object()  # маркер «аргумент не передан»


def _call_matches(got: dict, spec: dict) -> tuple[bool, str]:
    """Один вызов против одного эталона BFCL: {name, args: {arg: [допустимые]}}.

    Правила (упрощённый BFCL): имя точно; каждый аргумент эталона должен быть
    передан со значением из списка допустимых ИЛИ пропущен (если в списке есть
    "" — «значение по умолчанию»); лишних аргументов быть не должно.
    """
    if got["name"] != spec["name"]:
        return False, f"имя {got['name']} != {spec['name']}"
    for arg, acceptable in spec.get("args", {}).items():
        v = got["args"].get(arg, _OMITTED)
        if v is _OMITTED:
            if not any(a == "" for a in acceptable):
                return False, f"{arg}: обязательный аргумент пропущен"
        else:
            if not any(_scalar_eq(v, a) for a in acceptable):
                return False, f"{arg}: {v!r} не в допустимых {acceptable}"
    extra = set(got["args"]) - set(spec.get("args", {}))
    if extra:
        return False, f"лишние аргументы: {sorted(extra)}"
    return True, ""


def judge_toolcall(result: dict, expected_specs: list) -> tuple[bool, str]:
    """Сверка вызовов инструментов с эталоном BFCL.

    expected_specs: список требуемых вызовов [{"name":..., "args": {арг:
    [допустимые значения]}}, ...]. Число вызовов модели должно совпасть;
    вызовы сопоставляем эталонам перестановкой (имена могут повторяться,
    как два spotify.play в parallel-категории).
    """
    from itertools import permutations

    got = []
    for tc in result["tool_calls"]:
        try:
            args = json.loads(tc["args"]) if tc["args"].strip() else {}
        except json.JSONDecodeError:
            return False, f"args не JSON: {tc['args'][:80]}"
        got.append({"name": tc["name"], "args": args})
    if not got:
        return False, "tool_calls пусты (модель ответила текстом)"
    if len(got) != len(expected_specs):
        return False, (f"число вызовов {len(got)} != {len(expected_specs)}: "
                       + "; ".join(g["name"] for g in got))

    for perm in permutations(range(len(expected_specs))):
        reasons = []
        for g, spec_idx in zip(got, perm):
            ok, why = _call_matches(g, expected_specs[spec_idx])
            if not ok:
                reasons.append(why)
        if not reasons:
            return True, ""
    got_repr = "; ".join(f"{g['name']}({json.dumps(g['args'], ensure_ascii=False)[:60]})"
                         for g in got)
    return False, f"получено [{got_repr}]: " + "; ".join(reasons[:3])


_ANSWER_RE = re.compile(r"answer\s*[:\-]?\s*\**\s*([A-F])\b", re.IGNORECASE)
_FALLBACK_RE = re.compile(r"\b([A-F])\b")


def judge_mcq(result: dict, correct: str) -> tuple[bool, str]:
    """MCQ: ждём 'Answer: X' в ответе (промпт это требует); fallback — буква в конце."""
    text = result["text"] or ""
    m = _ANSWER_RE.search(text)
    letter = m.group(1).upper() if m else None
    if letter is None:
        m2 = _FALLBACK_RE.search(text.strip()[-40:]) if text.strip() else None
        letter = m2.group(1) if m2 else None
    if letter is None:
        return False, f"буква не найдена в ответе: {text[-80:]!r}"
    return (letter == correct, "") if letter == correct else (
        False, f"ответ {letter}, эталон {correct}")


# ---------------------------------------------------------------------------
# RAM-проба движка
# ---------------------------------------------------------------------------

def ram_probe(engine: str, engine_cfg: dict) -> str:
    """Память занятая движком/моделью. Способ зависит от движка (см. config)."""
    kind = engine_cfg.get("ram_probe", "")
    try:
        if kind == "ollama_ps":
            root = engine_cfg["base_url"].rsplit("/v1", 1)[0]
            with urlopen(f"{root}/api/ps", timeout=5) as r:
                ps = json.load(r)
            if not ps.get("models"):
                return "модель не загружена"
            parts = [f"{m['name']}: {m.get('size_vram', 0) / 1e9:.1f} GB vram"
                     for m in ps["models"]]
            return ", ".join(parts)
        if kind.startswith("psutil:"):
            token = kind.split(":", 1)[1]
            import psutil
            total = 0.0
            for p in psutil.process_iter(["memory_info", "name", "cmdline"]):
                mi = p.info.get("memory_info")
                name = (p.info.get("name") or "").lower()
                cmd = " ".join(p.info.get("cmdline") or []).lower()
                if mi and (token in name or token in cmd):
                    total += mi.rss
            return f"{total / 1e9:.1f} GB RSS" if total else f"процесс {token} не найден"
    except Exception as e:  # noqa: BLE001 — проба не должна ронять бенчмарк
        return f"проба не удалась: {e}"
    return "?"


def host_info() -> str:
    import platform
    try:
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:  # noqa: BLE001
        chip = ""
    return f"{platform.system()} {platform.machine()} {chip}".strip()


# ---------------------------------------------------------------------------
# Лог прогона: человекочитаемый .log + машинный .jsonl
# ---------------------------------------------------------------------------

class RunLogger:
    def __init__(self, bench: str, engine: str, quant: str, model: str, n_items: int):
        LOGS_DIR.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.tag = f"{stamp}_{bench}_{engine}_{quant}"
        self.log_path = LOGS_DIR / f"{self.tag}.log"
        self.jsonl_path = LOGS_DIR / f"{self.tag}.jsonl"
        self._meta = dict(bench=bench, engine=engine, quant=quant, model=model,
                          n_items=n_items, started=datetime.now().isoformat(timespec="seconds"),
                          host=host_info())
        self._rows: list[dict] = []
        with self.log_path.open("w", encoding="utf-8") as f:
            f.write(f"[{self._meta['started']}] bench={bench} engine={engine} "
                    f"quant={quant} model={model} items={n_items}\n")
            f.write(f"host: {self._meta['host']}\n\n")

    def item(self, idx: int, item_id: str, ok: bool, metrics: dict, detail: str,
             condition: str | None = None) -> None:
        row = dict(id=item_id, ok=ok, condition=condition, detail=detail, **{
            k: metrics.get(k) for k in ("ttft_s", "total_s", "n_tokens", "tps_gen")})
        self._rows.append(row)
        mark = "ok  " if ok else "FAIL"
        cond = f"[{condition}] " if condition else ""
        tps = metrics.get("tps_gen")
        tps_str = f"{tps:.1f} tok/s" if isinstance(tps, (int, float)) else "tps -"
        total = metrics.get("total_s")
        total_str = f"{total:.1f}s" if isinstance(total, (int, float)) else "total -"
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(f"#{idx:02d} {mark} {cond}{item_id}  "
                    f"{total_str}  "
                    f"TTFT {metrics.get('ttft_s') or '-'}s  "
                    f"{tps_str}"
                    + (f"  <- {detail}" if detail else "") + "\n")

    def summary(self, extra: dict | None = None) -> dict:
        def med(key, rows):
            vals = [r[key] for r in rows if r.get(key) is not None]
            return round(statistics.median(vals), 3) if vals else None

        total = len(self._rows)
        n_ok = sum(1 for r in self._rows if r["ok"])
        s = dict(score=f"{n_ok}/{total}", score_pct=round(100 * n_ok / total, 1) if total else 0.0,
                 ttft_med=med("ttft_s", self._rows), tps_med=med("tps_gen", self._rows),
                 total_med=med("total_s", self._rows))
        # по условиям (для RAG-бенча: closed/open)
        by_cond = {}
        for cond in sorted({r["condition"] for r in self._rows if r["condition"]}):
            rows = [r for r in self._rows if r["condition"] == cond]
            by_cond[cond] = dict(
                score=f"{sum(1 for r in rows if r['ok'])}/{len(rows)}",
                score_pct=round(100 * sum(1 for r in rows if r['ok']) / len(rows), 1),
                ttft_med=med("ttft_s", rows), tps_med=med("tps_gen", rows))
        if by_cond:
            s["conditions"] = by_cond
        if extra:
            s.update(extra)

        with self.log_path.open("a", encoding="utf-8") as f:
            f.write("\n" + "-" * 60 + "\n")
            f.write(f"score {s['score']} ({s['score_pct']}%) | "
                    f"TTFT med {s['ttft_med']}s | {s['tps_med']} tok/s med | "
                    f"RAM: {extra.get('ram', '?') if extra else '?'}\n")
            for cond, cs in by_cond.items():
                f.write(f"  [{cond}] {cs['score']} ({cs['score_pct']}%) | "
                        f"TTFT med {cs['ttft_med']}s | {cs['tps_med']} tok/s\n")
        with self.jsonl_path.open("w", encoding="utf-8") as f:
            json.dump(dict(meta=self._meta, summary=s, rows=self._rows), f,
                      ensure_ascii=False, indent=1)
        return s

    @property
    def last_line(self) -> str:
        return f"→ {self.log_path.relative_to(SEMINAR_DIR)}"
