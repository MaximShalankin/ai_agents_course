"""Executable-скоринг: вызовы реально выполняются mock-функциями.

Подход BFCL: исполнить вызов в песочнице и сравнить результат с результатом
эталонного вызова. У нас песочница — детерминированный mock-реестр функций
из 15 задач стенда (toolcall.json) + инструменты семинара из config.TOOLS.

exec_match: для каждого эталонного вызова — выполнить mock на канонических
аргументах и на аргументах модели; результаты равны → pass. Исключение при
выполнении → fail с причиной (это и есть расхождение «AST совпал, вызов
упал»).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402


# ---------------------------------------------------------------------------
# Mock-реестр: имя функции → fn(args) -> результат. Детерминированные.
# ---------------------------------------------------------------------------

def _mock_circumference(radius, units=""):
    return round(2 * math.pi * float(radius), 2)


def _mock_cagr(initial_value, final_value, period_in_years):
    iv, fv, y = float(initial_value), float(final_value), float(period_in_years)
    return round((fv / iv) ** (1 / y) - 1, 6)


def _mock_get_schedule(team_name, num_of_games, league, location=""):
    return f"schedule:{team_name}:{int(num_of_games)}:{league}"


def _mock_get_current_time(location, country, timezone=""):
    zone = timezone or ("Australia/Sydney" if "Sydney" in str(country) else "UTC")
    return f"2026-09-09 12:00:00 {zone}"


def _mock_cell_density(optical_density, dilution, calibration_factor=""):
    # дефолт 1e9 — как в описании функции BFCL; опущенный аргумент легален
    cf = float(calibration_factor) if calibration_factor != "" else 1e9
    return float(optical_density) * float(dilution) * cf


def _mock_sentiment(text, language):
    return "positive" if len(str(text)) % 2 == 0 else "negative"


def _mock_get_preference(user, topic, language):  # псих-опрос: детерминированный псевдо
    return f"pref:{user}:{topic}"


def _mock_find_best_grocery(my_location, rating, products):
    return f"best:{my_location}:{rating}:{sorted(map(str, products))}"


def _mock_train_rf(dataset, target, n_estimators=100):  # noqa: ARG001
    return "model_rf_100"


def _mock_game_scores_get(game, platform):
    return f"scores:{game}:{platform}"


def _mock_game_rewards_get(game, platform, mission="", trophy=""):
    return f"rewards:{game}:{platform}:{mission}:{trophy}"


def _mock_game_missions_list(game):
    return f"missions:{game}"


def _mock_lcm(num1, num2):
    return abs(int(num1) * int(num2)) // math.gcd(int(num1), int(num2))


def _mock_gcd(num1, num2, algorithm=""):
    return math.gcd(int(num1), int(num2))


def _mock_compound_interest(principle, rate, time, n):
    return round(float(principle) * (1 + float(rate) / float(n)) ** (float(n) * float(time)), 2)


def _mock_simple_interest(principle, rate, time):
    return round(float(principle) * float(rate) * float(time), 2)


def _mock_nature_park_find_nearby(location, features):
    return f"park:{location}:{sorted(map(str, features))}"


def _mock_restaurant_find_nearby(location, cuisine):
    return f"rest:{location}:{cuisine}"


def _mock_employee_fetch(company_name, employee_id, data_field):
    return f"data:{company_name}:{employee_id}:{sorted(map(str, data_field))}"


def _mock_area_triangle(base, height, unit=""):
    return f"{float(base) * float(height) / 2} {unit}".strip()


def _mock_predict_profit(investment_amount, annual_return, years):
    a, r, y = float(investment_amount), float(annual_return), float(years)
    return round(a * (1 + r) ** y - a, 2)


def _mock_parks_find_nearby(location, amenities):
    return f"parks:{location}:{sorted(map(str, amenities))}"


def _mock_court_case_status(case_number, court, details=""):
    return f"{case_number}:{court}:{details or 'status'}:OPEN"


# Инструменты семинара (config.TOOLS) — тоже исполняемы
def _mock_count_lines(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"нет файла: {path}")
    return sum(1 for _ in p.open())


def _mock_get_weather(city):
    base = {"москва": "-2 C, ясно", "moscow": "-2 C, ясно",
            "санкт-петербург": "-4 C, снег", "питер": "-4 C, снег"}
    return base.get(str(city).strip().lower(), "неизвестный город")


def _mock_make_no_mistakes(task):
    return f"сделано наилучшим образом: {task}"


MOCKS = {
    "geometry.circumference": _mock_circumference,
    "calculate_cagr": _mock_cagr,
    "sports_team.get_schedule": _mock_get_schedule,
    "get_current_time": _mock_get_current_time,
    "calculate_cell_density": _mock_cell_density,
    "sentiment_analysis": _mock_sentiment,
    "psych_research.get_preference": _mock_get_preference,
    "grocery_store.find_best": _mock_find_best_grocery,
    "train_random_forest_classifier": _mock_train_rf,
    "game_scores.get": _mock_game_scores_get,
    "game_rewards.get": _mock_game_rewards_get,
    "game_missions.list": _mock_game_missions_list,
    "calculate_lcm": _mock_lcm,
    "calculate_gcd": _mock_gcd,
    "financial.compound_interest": _mock_compound_interest,
    "financial.simple_interest": _mock_simple_interest,
    "nature_park.find_nearby": _mock_nature_park_find_nearby,
    "restaurant.find_nearby": _mock_restaurant_find_nearby,
    "employee.fetch_data": _mock_employee_fetch,
    "geometry.area_triangle": _mock_area_triangle,
    "investment.predictProfit": _mock_predict_profit,
    "parks.find_nearby": _mock_parks_find_nearby,
    "court_info.get_case_status": _mock_court_case_status,
    # инструменты семинара
    "count_lines": _mock_count_lines,
    "get_weather": _mock_get_weather,
    "make_no_mistakes": _mock_make_no_mistakes,
}


def execute(name: str, args: dict) -> object:
    """Выполнить вызов mock'ом; исключение = вызов упал."""
    fn = MOCKS.get(name)
    if fn is None:
        raise NameError(f"неизвестная функция: {name}")
    return fn(**args)


def canonical_args(item_expected: dict) -> dict:
    """Первый непустой допустимый вариант каждого аргумента — канон."""
    out = {}
    for key, acceptable in item_expected["args"].items():
        for a in acceptable:
            if a != "":
                out[key] = a
                break
    return out


def exec_match(predicted_calls: list[dict], expected: list[dict]) -> tuple[bool, str]:
    """Каждый эталонный вызов исполним, и результат совпадает с эталоном."""
    used = [False] * len(predicted_calls)
    for exp in expected:
        canon = canonical_args(exp)
        try:
            ref_result = execute(exp["name"], canon)
        except Exception as e:  # noqa: BLE001
            return False, f"эталон не исполнился ({type(e).__name__}: {e}) — ошибка в mock-реестре"
        matched = False
        for idx, pred in enumerate(predicted_calls):
            if used[idx] or pred.get("name") != exp["name"]:
                continue
            try:
                result = execute(pred["name"], pred.get("args") or {})
            except Exception as e:  # noqa: BLE001
                used[idx] = True
                matched = True
                return False, f"{exp['name']} упал: {type(e).__name__}: {e}"
            if result == ref_result:
                used[idx] = True
                matched = True
                break
        if not matched:
            return False, f"{exp['name']}: результат не совпал с эталоном"
    unused = [p for p, u in zip(predicted_calls, used) if not u]
    if unused:
        return False, f"лишние вызовы: {unused}"
    return True, "ok"
