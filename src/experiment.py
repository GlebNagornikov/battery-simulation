"""Runs shared by the desktop UI and CLI. All timestamps are UTC."""

from dataclasses import replace
from math import fsum

import pandas as pd

from src.battery import HOURS, plan, rolling_steps
from src.data import STEP, read_load
from src.features import FeatureBuilder, HORIZON, SPLITS, TARGET_COLUMNS
from src.forecast import load_model, mean_absolute_errors, mlp_forecast, weekly_forecast
from src.labels import BEFORE, AFTER
from src.storage import Conditions, JournalStep

METHODS = {"weekly": "Недельный", "mlp": "MLP"}
BASE = "Без батареи"
FIRST, STOP = SPLITS["validation"]
LAST = STOP - HORIZON
WEEKLY_VERSION = "weekly-utc-7d-v1"


def context(builder, c):
    """History for plotting, or 15 subsequent facts for scoring the last forecasts."""
    if c.mode == "recommendation":
        times = pd.date_range(end=c.start_utc - STEP, periods=8, freq=STEP)
        data = builder.measurements(times)
        values = data.load_kw.where(data.usable_at <= c.start_utc)
    else:
        times = pd.date_range(c.end_utc, periods=len(TARGET_COLUMNS) - 1, freq=STEP)
        values = builder.measurements(times).load_kw
    return tuple(None if pd.isna(x) else float(x) for x in values)


def calculate(card, start, end, soc, limit, *, method=None):
    """None requests the paired simulation. Otherwise issue a single recommendation."""
    if method is not None and method not in METHODS:
        raise ValueError("Неизвестный метод прогноза.")
    if end <= start:
        raise ValueError("Конец периода должен быть позже начала.")
    last = start if method else end - STEP
    if start < FIRST or last > LAST:
        raise ValueError("Дата недоступна. Выберите момент с 01.09.2024 00:00 до 31.10.2024 20:00 UTC. "
                         "Для последнего прогноза нужны все четыре часа валидации.")
    versions = {"weekly": WEEKLY_VERSION}
    if method != "weekly":
        model, report = load_model()
        versions["mlp"] = report["model_sha256"]
    if method:
        versions = {method: versions[method]}
    c = Conditions(card, start, end, "recommendation" if method else "archive", versions, limit, soc)
    times = pd.date_range(start, last, freq=STEP)
    load = read_load()
    builder = FeatureBuilder(load.loc[load.timestamp < STOP])
    predictions = {}
    available = pd.Series(True, index=times)
    issues = []
    for key in versions:
        window = (weekly_forecast(builder, times) if key == "weekly"
                  else mlp_forecast(builder, times, model))
        ready = window.ready
        if not ready.all():
            t = ready[~ready].index[0]
            pending = "pending_publication" in window.issues.loc[t].values
            message = "измерение ещё не опубликовано" if pending else "нет обязательного измерения"
            issues.append(f"{METHODS[key]}, {t:%d.%m %H:%M} UTC, {message}. "
                          f"Доступно {ready.sum()} из {len(times)} прогнозов.")
        available &= ready
        predictions[key] = window.values.to_numpy().tolist()
    if not method:
        actual = builder.measurements(times).load_kw
        if actual.isna().any():
            issues.append(f"Нет измерения за {actual[actual.isna()].index[0]:%d.%m %H:%M} UTC.")
            available &= actual.notna()
    if issues:
        if available.any():
            runs = available.groupby((~available).cumsum())
            longest = runs.get_group(runs.sum().idxmax())
            span = longest[longest].index
            issues.append(f"Можно выбрать период с {span[0]:%d.%m %H:%M} до {span[-1]+STEP:%d.%m %H:%M} UTC.")
        else:
            issues.append("Выберите другое время.")
        raise ValueError(" ".join(issues))

    return simulate(c, builder, times, predictions, method)


def simulate(c, builder, times, predictions, method=None):
    """One complete, uninterrupted run. Forecasts are fixed before execution."""
    b = c.card.battery
    initial = b.initial_energy(c.initial_soc_percent)
    limit = c.limit_kw
    if method:
        rows = [JournalStep(c.start_utc, method, plan(b, initial, predictions[method][0], limit))]
    else:
        actual = builder.measurements(times).load_kw
        streams = {k: rolling_steps(b, initial, limit, values, actual) for k, values in predictions.items()}
        rows = [JournalStep(t, k, *next(stream)) for t in times for k, stream in streams.items()]
    return replace(c, context_kw=context(builder, c)), rows


def archive_tables(c: Conditions, rows: list[JournalStep]):
    """Rebuild metrics from the journal, including full horizons beyond the last command."""
    groups = {k: [r for r in rows if r.method == k] for k in METHODS if k in c.versions}
    reference = next(iter(groups.values()))
    times = pd.DatetimeIndex([r.origin_utc for r in reference])
    measured = [r.execution.actual_load_kw for r in reference]
    tail = c.context_kw or (None,) * (len(TARGET_COLUMNS) - 1)
    facts = measured + list(tail)
    targets = pd.DataFrame({name: facts[i:i + len(times)] for i, name in enumerate(TARGET_COLUMNS)},
                           index=times, dtype=float)
    complete = targets.notna().all(axis=1)
    peak = max(0., max(measured))
    summary, journal = [], []
    errors = pd.DataFrame({"Начало интервала через, мин": [i * 15 for i in range(len(TARGET_COLUMNS))]})
    power = pd.DataFrame({BASE: measured}, index=times)
    energy = pd.DataFrame(index=times.insert(len(times), c.end_utc))
    for key, group in groups.items():
        label = METHODS[key]
        predicted = pd.DataFrame([[item.forecast_kw for item in r.schedule.steps] for r in group],
                                 index=times, columns=TARGET_COLUMNS)
        score = mean_absolute_errors(predicted, targets) if complete.any() else None
        errors[f"{label}, кВт"] = list(score["mae_by_horizon_kw"].values()) if score else float("nan")
        results = [r.execution for r in group]
        steps = [x.step for x in results]
        power[label] = [x.grid_kw for x in results]
        energy[label] = [steps[0].before_kwh] + [s.after_kwh for s in steps]
        maximum = max(0., power[label].max())
        change = peak - maximum
        summary.append({
            "Режим": label, "Пик, кВт": maximum, "Снижение, кВт": change,
            "Снижение, %": 100 * change / peak if peak else None,
            "MAE, кВт": score["mae_kw"] if score else None,
            "Начало, %": c.initial_soc_percent, "Конец, %": steps[-1].soc_percent,
            "Начало, кВт·ч": steps[0].before_kwh, "Конец, кВт·ч": steps[-1].after_kwh,
            "Заряд из сети, кВт·ч": HOURS * fsum(s.charge_kw for s in steps),
            "Отдано, кВт·ч": HOURS * fsum(s.discharge_kw for s in steps),
            "Потери, кВт·ч": fsum(s.loss_kwh for s in steps),
            "Обратный поток, кВт·ч": fsum(x.export_kwh for x in results),
            "Прогнозов": len(group), "Оценено": int(complete.sum()), "Пропущено при оценке": int((~complete).sum()),
        })
        for row in group:
            item, x = row.schedule.steps[0], row.execution
            s = x.step
            journal.append({
                "Начало, UTC": row.origin_utc.strftime("%Y-%m-%d %H:%M"), "Метод прогноза": label,
                "Нагрузка, кВт": x.actual_load_kw, "Прогноз, кВт": item.forecast_kw,
                "Команда": s.action, "Заряд, кВт": s.charge_kw, "Разряд, кВт": s.discharge_kw,
                "Мощность сети в симуляции, кВт": x.grid_kw, BEFORE: s.before_kwh, AFTER: s.after_kwh,
                "Заряд в конце, %": s.soc_percent, "Потери, кВт·ч": s.loss_kwh,
                "Превышение целевого предела импорта, кВт": x.above_limit_kw, "Обратный поток, кВт·ч": x.export_kwh,
                "Причина": item.reason,
            })
    summary.insert(0, {"Режим": BASE, "Пик, кВт": peak,
                       "Обратный поток, кВт·ч": HOURS * fsum(max(0., -p) for p in measured)})
    return (pd.DataFrame(summary), pd.DataFrame(journal).sort_values("Начало, UTC", kind="stable"),
            errors, power, energy)


def export_csv(frame):
    return frame.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
