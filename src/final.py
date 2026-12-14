"""Locked OS Edam holdout. Keep discontinuous battery trajectories separate."""
import csv
import hashlib
import json
import shutil
import sys
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd
from threadpoolctl import threadpool_limits

from src.data import DATA_REMOTE_PATH, DATA_REPO, PROJECT_DIR, STEP, read_load, read_scenario
from src.experiment import BASE, METHODS, WEEKLY_VERSION, archive_tables, export_csv, simulate
from src.features import FeatureBuilder, LOAD_LAGS, SPLITS, TARGET_COLUMNS, TARGET_OFFSETS, split_origins
from src.forecast import MODEL_DIR, _machine, load_model, mean_absolute_errors, mlp_forecast, weekly_forecast
from src.storage import Conditions, default_card, replay

ROOT = PROJECT_DIR / "artifacts" / "final"
LOCK = PROJECT_DIR / "config" / "final.json"
TIME = "Начало, UTC"
SEG = "Сценарий"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checked_model(folder):
    cfg = json.loads(LOCK.read_text(encoding="utf-8"))
    if digest(folder / "mlp.joblib") != cfg["model_sha256"]:
        raise ValueError("Модель отличается от зафиксированной для ПО-08.")
    model, report = load_model(folder)
    winner = min(report["candidates"], key=lambda x: x["mae_kw"])
    splits = {k: {"start": a.isoformat(), "end_exclusive": b.isoformat()} for k, (a, b) in SPLITS.items()}
    if (any(cfg[k] != report[k] for k in ("revision", "series", "selected_width", "splits_utc", "data_sha256"))
            or cfg["splits_utc"] != splits or cfg["scenario"] != read_scenario()
            or cfg["weekly"] != WEEKLY_VERSION or winner["width"] != cfg["selected_width"]
            or model.network.random_state != cfg["seed"]
            or json.loads(json.dumps(model.network.get_params())) != winner["parameters"]):
        raise ValueError("Настройки ПО-08 не совпадают с зафиксированными условиями.")
    return cfg, model, report


def segments(mask):
    """Maximal runs of eligible origins on an unbroken quarter-hour grid."""
    if not mask.any() or not mask.index.equals(pd.date_range(mask.index[0], mask.index[-1], freq=STEP)):
        raise ValueError("Нужна полная сетка времени хотя бы с одним доступным прогнозом.")
    groups = mask[mask].groupby((~mask).cumsum())
    return [group.index for _, group in groups]


def reason(window):
    reasons = pd.Series("", index=window.issues.index)
    for t, row in window.issues.loc[~window.ready].iterrows():
        reasons.at[t] = ", ".join(f"{k}={v}" for k, v in row.items() if v)
    return reasons


def write_plans(writer, rows, targets, name):
    for row in rows:
        facts = targets.loc[row.origin_utc].to_numpy()
        for i, p in enumerate(row.schedule.steps):
            step = p.step
            writer.writerow([name, row.origin_utc.isoformat(), row.method, i+1,
                             (row.origin_utc + TARGET_OFFSETS[i]).isoformat(), p.forecast_kw,
                             facts[i], abs(p.forecast_kw - facts[i]), step.action, step.charge_kw,
                             step.discharge_kw, step.before_kwh, step.after_kwh, step.loss_kwh,
                             p.future_need_kwh, p.expected_grid_kw, p.uncovered_kw, p.reason])


def simulate_runs(out, builder, windows, targets, spans, cfg):
    config = cfg["scenario"]
    tables = {k: [] for k in ("summary", "journal", "horizons", "power", "energy")}
    primary = max(range(len(spans)), key=lambda i: len(spans[i])) + 1
    with (out / "plans.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow("segment,origin_utc,method,horizon,target_utc,forecast_kw,actual_kw,abs_error_kw,"
                        "action,charge_kw,discharge_kw,before_kwh,after_kwh,loss_kwh,future_need_kwh,"
                        "expected_grid_kw,uncovered_kw,reason".split(","))
        for num, times in enumerate(spans, 1):
            c = Conditions(default_card(), times[0], times[-1]+STEP, "archive",
                           {"weekly": WEEKLY_VERSION, "mlp": cfg["model_sha256"]},
                           config["grid_import_target_kw"], config["battery"]["soc_initial_percent"])
            inputs = {k: w.values.loc[times].to_numpy().tolist() for k, w in windows.items()}
            c, rows = simulate(c, builder, times, inputs)
            if any(a != b for a, b in zip(rows, replay(c, rows), strict=True)):
                raise ValueError("Ошибка повторного расчёта журнала.")
            write_plans(writer, rows, targets, num)
            summary, journal, errors, power, energy = archive_tables(c, rows)
            summary.insert(1, "Начало, UTC", times[0])
            summary.insert(2, "Конец без включения, UTC", c.end_utc)
            summary.insert(3, "Интервалов", len(times))
            summary.insert(4, "Время пика, UTC", power.idxmax().tolist())
            summary.loc[0, ["Снижение, кВт", "Снижение, %"]] = 0.
            for key, frame in zip(tables, (summary, journal, errors, power, energy), strict=True):
                frame.insert(0, SEG, num)
                tables[key].append(frame)
    return {k: pd.concat(v) for k, v in tables.items()}, primary


def evaluate(out, model_dir):
    cfg, model, report = checked_model(model_dir)
    builder = FeatureBuilder(read_load())
    t = split_origins("test")
    windows = {"weekly": weekly_forecast(builder, t), "mlp": mlp_forecast(builder, t, model)}
    targets = builder.targets(t)
    coverage = pd.DataFrame({k: w.ready for k, w in windows.items()})
    for k, w in windows.items():
        coverage[k+"_issues"] = reason(w)
    coverage["targets_complete"] = targets.notna().all(axis=1)
    coverage["common"] = coverage[["weekly", "mlp", "targets_complete"]].all(axis=1)
    spans = segments(coverage.common)
    coverage["segment"] = 0
    for i, times in enumerate(spans, 1):
        coverage.loc[times, "segment"] = i
    tables, primary = simulate_runs(out, builder, windows, targets, spans, cfg)
    tables["coverage"] = coverage.rename_axis("origin_utc").reset_index()
    common = t[coverage.common]
    scores = {}
    per_origin = pd.DataFrame(index=common)
    for key, w in windows.items():
        pred, actual = w.values.loc[common], targets.loc[common]
        scores[key] = mean_absolute_errors(pred, actual)
        per_origin[key] = (pred - actual).abs().mean(axis=1)
        scores[key]["available"] = int(w.ready.sum())
    tables["origin_mae"] = per_origin.rename_axis("origin_utc").reset_index()
    all_errors = pd.DataFrame({SEG: "Все", "Начало интервала через, мин": report["target_start_minutes"],
                               **{f"{label}, кВт": list(scores[k]["mae_by_horizon_kw"].values())
                                  for k, label in METHODS.items()}})
    tables["horizons"] = pd.concat([tables["horizons"], all_errors])
    power = tables["power"]
    # Document one real decision without fitting or changing the control policy.
    origin = power.loc[power[SEG] == primary, BASE].idxmax()
    at = pd.DatetimeIndex([origin])
    features = builder.features(at).values.iloc[0]
    lags = builder.measurements(pd.DatetimeIndex([origin - lag for lag in LOAD_LAGS.values()]))
    dump(out / "example.json", {
        "origin_utc": origin.isoformat(), "segment": primary, "features": features.to_dict(),
        "lags": {k: {"start": t.isoformat(), "usable_at": r.usable_at.isoformat(), "kw": r.load_kw}
                 for k, (t, r) in zip(LOAD_LAGS, lags.iterrows(), strict=True)},
        "forecast_kw": {key: win.values.loc[origin].tolist() for key, win in windows.items()},
        "target_kw": targets.loc[origin].tolist(),
    })
    daily = power.groupby([SEG, power.index.date])
    peaks = daily[[BASE, *METHODS.values()]].max().clip(lower=0)
    peaks["Интервалов"] = daily.size()
    peaks["Разность MLP и недельного, кВт"] = peaks.MLP - peaks["Недельный"]
    tables["daily"] = peaks.rename_axis([SEG, "Дата UTC"]).reset_index()
    for k, df in tables.items():
        frame = df.rename_axis(TIME).reset_index() if k in ("power", "energy") else df
        (out / f"{k}.csv").write_bytes(export_csv(frame))
    result = {"origins": len(t), "common": len(common), "coverage_percent": 100*len(common)/len(t),
              "pairs_per_method": len(common)*len(TARGET_COLUMNS), "scores": scores, "primary": primary,
              "weekly_better_origins": int((per_origin.weekly < per_origin.mlp).sum()),
              "segments": [{"start": s[0].isoformat(), "end_exclusive": (s[-1]+STEP).isoformat(),
                            "count": len(s)} for s in spans]}
    dump(out / "scores.json", result)
    return tables, result

def figures(out, tables, result, scenario):
    import altair as alt
    from src.reporting import COLORS

    def save(chart, name, title, note):
        chart = chart.properties(title=alt.TitleParams(title, anchor="start", subtitle=note))
        chart.configure_axis(labelFont="Arial", labelFontSize=13, titleFont="Arial", titleFontSize=14,
                             titlePadding=12, gridColor="#e2e9ed").configure_legend(
            orient="top", labelFont="Arial", labelFontSize=14, symbolStrokeWidth=3
        ).configure_title(font="Arial", fontSize=20, subtitleFont="Arial", subtitleFontSize=14,
                          subtitlePadding=7, offset=15).configure_view(stroke=None).save(out/name, scale_factor=2)

    def lines(data, x, units, height, *, step=False, dots=False):
        labels = list(data)
        long = data.rename_axis("x").reset_index().melt("x", var_name="mode")
        return alt.Chart(long).mark_line(
            strokeWidth=2.6, interpolate="step-after" if step else "linear", point=dots
        ).encode(x=x, y=alt.Y("value:Q", title=units, scale=alt.Scale(zero=False, padding=14)),
                 color=alt.Color("mode:N", title=None, scale=alt.Scale(
                     domain=labels, range=[COLORS[k] for k in labels])),
                 strokeDash=alt.StrokeDash("mode:N", title=None, scale=alt.Scale(
                     domain=labels, range=[[7, 4] if k == "Недельный" else [1, 0] for k in labels]))
                 ).properties(width=780, height=height)

    errors = pd.DataFrame({name: list(result["scores"][k]["mae_by_horizon_kw"].values())
                           for k, name in METHODS.items()}, index=range(1, 17))
    x = alt.X("x:Q", title="Номер 15-минутного интервала прогноза", scale=alt.Scale(domain=[1, 16]),
              axis=alt.Axis(values=list(range(1, 17))))
    save(lines(errors, x, "Средняя абсолютная ошибка, кВт", 300, dots=True), "mae.png",
         "OS Edam   |   Ошибка по горизонту прогноза",
         f"На каждом шаге сопоставлены одни и те же {result['common']} моментов выдачи прогноза.")

    primary = result["primary"]
    p, e = [tables[k].loc[lambda d: d[SEG] == primary].drop(columns=SEG) for k in ("power", "energy")]
    daily = tables["daily"]
    days = daily[(daily[SEG] == primary) & (daily["Интервалов"] == 96)]
    day = p[BASE].idxmax().normalize()
    loss = pd.Timestamp(days.loc[days.iloc[:, -1].idxmax(), "Дата UTC"], tz="UTC")
    for start, name in [(day, "peak-day"), (loss, "counterexample")]:
        stop = start + pd.Timedelta(days=1)
        power, energy = p.loc[start:stop-STEP].copy(), e.loc[start:stop].copy()
        power.loc[stop] = power.iloc[-1]
        for frame in (power, energy):
            frame.index = (frame.index - start) / pd.Timedelta(hours=1)
        axis = alt.Axis(values=list(range(0, 25, 2)))
        mode = alt.Scale(domain=[0, 24])
        top = lines(power, alt.X("x:Q", axis=axis, title=None, scale=mode), "Мощность сети, кВт", 255, step=True)
        bottom = lines(energy, alt.X("x:Q", axis=axis, title="Время, ч (UTC)", scale=mode), "Запас, кВт·ч", 165)
        limit = scenario["grid_import_target_kw"]
        rule = alt.Chart(pd.DataFrame({"target": [limit]})).mark_rule(
            color="#ae333d", strokeDash=[4, 4]).encode(y="target:Q")
        save(alt.vconcat(top + rule, bottom, spacing=15).resolve_scale(color="independent", strokeDash="independent"),
             name+".png", f"OS Edam   |   {start:%d.%m.%Y}   •   Сценарий {primary}",
             f"Красный пунктир показывает целевой предел импорта {limit} кВт. Заряд перенесён с предыдущих суток.")

    bars = pd.DataFrame({"date": pd.to_datetime(days["Дата UTC"]), "diff": days.iloc[:, -1]})
    chart = alt.Chart(bars).mark_bar().encode(
        x=alt.X("date:T", title="Полные сутки основного сценария, UTC", axis=alt.Axis(format="%d.%m")),
        y=alt.Y("diff:Q", title="Пик MLP минус недельный пик, кВт"),
        color=alt.condition("datum.diff > 0", alt.value(COLORS["Недельный"]), alt.value(COLORS["MLP"]))
    ).properties(width=780, height=285)
    save(chart, "daily.png", "OS Edam   |   Разность суточных максимумов",
         "Выше нуля пик меньше у недельного метода, ниже нуля у MLP. Ноль означает равные пики.")


def run(args):
    if args.verify and not (ROOT / "protocol.json").exists():
        raise ValueError("Нет исходного протокола. Сначала выполните python cli.py final.")
    start = datetime.now(UTC)
    clock = perf_counter()
    ROOT.mkdir(exist_ok=True, parents=True)
    model_dir = ROOT / "model" if (ROOT / "model").exists() else MODEL_DIR
    with TemporaryDirectory(dir=ROOT) as tmp, threadpool_limits(limits=1, user_api="blas"):
        out = Path(tmp)
        tables, result = evaluate(out, model_dir)
        cfg = json.loads(LOCK.read_text(encoding="utf-8"))
        figures(out, tables, result, cfg["scenario"])
        (out / "model").mkdir()
        for filename in ("manifest.json", "mlp.joblib"):
            shutil.copyfile(model_dir / filename, out / "model" / filename)
        shutil.copyfile(LOCK, out / LOCK.name)
        hashes = {p.relative_to(out).as_posix(): digest(p) for p in sorted(out.rglob("*")) if p.is_file()}
        protocol = {"command": r".\.venv\Scripts\python.exe cli.py final" + (" --verify" if args.verify else ""),
                    "start_utc": start.isoformat(), "elapsed_seconds": perf_counter()-clock,
                    "machine": _machine(), "versions": {"Python": sys.version.split()[0], **{k: version(k)
                    for k in ("scikit-learn", "pandas", "numpy", "scipy", "joblib", "vl-convert-python", "pyarrow",
                              "altair", "streamlit", "threadpoolctl")}},
                    "config": cfg, "data": DATA_REPO, "file": DATA_REMOTE_PATH, "credit": "Liander 2025",
                    "results": result, "sha256": hashes,
                    "source_sha256": {p.relative_to(PROJECT_DIR).as_posix(): digest(p)
                                      for p in [PROJECT_DIR / "cli.py", PROJECT_DIR / "app.py", *sorted((PROJECT_DIR / "src").glob("*.py"))]}}
        if args.verify:
            original = json.loads((ROOT / "protocol.json").read_text(encoding="utf-8"))
            mismatched = [k for k, v in hashes.items() if original["sha256"].get(k) != v
                          or not (ROOT / k).is_file() or digest(ROOT / k) != v]
            if mismatched or set(hashes) != set(original["sha256"]):
                raise ValueError(f"Повтор отличается от исходного опыта. Проверьте состав файлов и {mismatched}.")
            protocol["identical"] = True
            protocol["original_protocol_sha256"] = digest(ROOT / "protocol.json")
            dump(ROOT / "repeat.json", protocol)
            print(f"Побайтно совпали все файлы расчёта ({len(hashes)}).")
        else:
            for key in hashes:
                dest = ROOT / key
                dest.parent.mkdir(exist_ok=True)
                (out / key).replace(dest)
            dump(ROOT / "protocol.json", protocol)
            (ROOT / "repeat.json").unlink(missing_ok=True)
        print(tables["summary"][["Сценарий", "Режим", "Пик, кВт", "Снижение, кВт", "Конец, %"]].to_string(index=False))
        print(f"Общих прогнозов {result['common']} из {result['origins']}. Каталог {ROOT}")
    return 0
