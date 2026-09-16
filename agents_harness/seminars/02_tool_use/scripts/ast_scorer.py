"""AST-скоринг: структурная эквивалентность вызовов (BFCL-подход в миниатюре).

Сравнивает список вызовов модели с эталоном задачи toolcall.json:
- имя функции совпадает;
- значения аргументов равны type-aware (числа как числа, строки точно,
  списки без учёта порядка);
- пустая строка "" в списке допустимых — аргумент можно опустить;
- лишние аргументы и лишние вызовы — несоответствие.

Учебная упрощённость заявлена прямо: BFCL строит AST вызова и сравнивает
дерево; мы сравниваем нормализованную структуру name+args. Для демо этого
достаточно, в notes семинара оговорено.
"""

from __future__ import annotations


def _num(x) -> float:
    return float(x)


def value_match(pred, acceptable: list) -> bool:
    """Значение pred входит в список допустимых (type-aware)."""
    if pred == "" and "" in acceptable:
        # модель ЯВНО передала пустую строку — это легальный вариант
        return True
    for a in acceptable:
        if a == "":
            # пустая строка = аргумент можно опустить
            continue
        if _equals(pred, a):
            return True
    return False


def _equals(pred, ref) -> bool:
    # числа: сравниваем численно ("3" == 3 проходит — это часть истории про
    # executable: структура строже, исполнение терпимее)
    if isinstance(pred, (int, float)) and isinstance(ref, (int, float)):
        return _num(pred) == _num(ref)
    if isinstance(pred, str) and isinstance(ref, str):
        return pred == ref
    if isinstance(pred, list) and isinstance(ref, list):
        if len(pred) != len(ref):
            return False
        return all(any(_equals(p, r) for r in ref) for p in pred)
    if isinstance(pred, bool) or isinstance(ref, bool):
        return isinstance(pred, bool) and isinstance(ref, bool) and pred == ref
    return False


def ast_match(predicted_calls: list[dict], expected: list[dict]) -> tuple[bool, str]:
    """Все эталонные вызовы покрыты предсказанными, и наоборот."""
    used = [False] * len(predicted_calls)
    reasons = []

    for exp in expected:
        found = False
        for idx, pred in enumerate(predicted_calls):
            if used[idx] or pred.get("name") != exp["name"]:
                continue
            args = pred.get("args") or {}
            mism = []
            for key, acceptable in exp["args"].items():
                if key not in args:
                    # отсутствует — проходит только если "" в допустимых
                    if "" not in acceptable:
                        mism.append(f"{key}: отсутствует")
                elif not value_match(args[key], acceptable):
                    mism.append(f"{key}={args[key]!r} ∉ {acceptable!r}")
            extra = set(args) - set(exp["args"])
            if extra:
                mism.append(f"лишние: {sorted(extra)}")
            if mism:
                continue
            used[idx] = True
            found = True
            break
        if not found:
            reasons.append(f"нет вызова {exp['name']} с верными аргументами")
            if predicted_calls:
                reasons.append(f"  (модель: {predicted_calls})")

    unused = [p for p, u in zip(predicted_calls, used) if not u]
    if unused:
        reasons.append(f"лишние вызовы: {unused}")

    if reasons:
        return False, " | ".join(reasons)
    return True, "ok"
