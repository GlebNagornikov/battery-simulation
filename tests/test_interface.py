"""Exercise the real app and planner offline, without writing to the user's database."""

from datetime import date
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import experiment, storage
from src.data import STEP
from src.experiment import LAST, archive_tables, calculate, export_csv
from src.features import HORIZON, TARGET_COLUMNS
from src.reporting import curves, explain, forecast_series, plan_table

T = pd.Timestamp("2024-09-27T16:30Z")


class FixedForecast:
    def predict_kw(self, features):
        return pd.DataFrame([[1200., 1300.] + [1200.] * 14] * len(features),
                            index=features.index, columns=TARGET_COLUMNS)


@pytest.fixture
def scenario(monkeypatch, tmp_path):
    times = pd.date_range("2024-08-24", "2024-11-01", freq=STEP, tz="UTC")
    data = pd.DataFrame({"timestamp": times, "usable_at": times + STEP, "load_kw": 1000.})
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(experiment, "read_load", lambda: data)
    monkeypatch.setattr(experiment, "load_model", lambda: (FixedForecast(), {"model_sha256": "stub"}))
    return storage.Storage(storage.DB_PATH), data


def start_page():
    return AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()


def test_charge_changes_advice_but_not_forecast(scenario):
    db, _ = scenario
    card = db.get_card(1)
    c, rows = calculate(card, T, T + HORIZON, 10, 1250, method="mlp")
    row = rows[0]
    high = calculate(card, T, T + HORIZON, 50, 1250, method="mlp")[1][0]
    low_plan = plan_table(row)
    assert low_plan["Прогноз, кВт"].equals(plan_table(high)["Прогноз, кВт"])
    assert low_plan.iloc[0]["Действие"] == "Заряд"
    assert "1 300,00 кВт в интервале 16:45" in explain(row, card.battery)
    assert "«Ожидание»" in explain(high, card.battery)
    assert "не хватает доступной энергии" in explain(row, card.battery)
    assert c.context_kw == (1000.,) * 8
    series = forecast_series(row, c.context_kw)
    assert len(series) == 24
    assert "utc" in curves(series, limit=c.limit_kw).to_json()
    assert db.get_run(db.save_run(c, rows)) == (c, rows)


@pytest.mark.parametrize("limit,fragment", [(1500, "Превышений нет"), (900, "не хватает мощности разряда")])
def test_explanations(scenario, limit, fragment):
    db, _ = scenario
    card = db.get_card(1)
    _, rows = calculate(card, T, T + HORIZON, 90, limit, method="mlp")
    assert fragment in explain(rows[0], card.battery)


def test_metrics_reopen_and_export(scenario):
    db, data = scenario
    c, rows = calculate(db.get_card(1), T, T + STEP * 3, 10, 1250)
    run_id = db.save_run(c, rows)
    data["load_kw"] = -999.
    c, rows = storage.Storage(db.path).get_run(run_id)
    assert list(storage.replay(c, rows)) == rows
    summary, journal, errors, power, energy = archive_tables(c, rows)
    assert len(journal) == 6 and len(power) == 3 and len(energy) == 4
    assert summary["Пик, кВт"].tolist() == [1000, 1000, 1050]
    assert summary.iloc[2]["Снижение, %"] == -5
    assert summary.iloc[2]["Снижение, кВт"] == -50
    assert summary.iloc[2]["MAE, кВт"] == 206.25
    assert summary.iloc[1]["MAE, кВт"] == 0
    assert errors.iloc[1]["MLP, кВт"] == 300
    assert energy.iloc[0].tolist() == [100., 100.]
    assert energy.iloc[-1]["MLP"] == pytest.approx(100 + 12.5 / .922)
    for frame in [summary, journal, errors, plan_table(rows[0])]:
        decoded = pd.read_csv(BytesIO(export_csv(frame)), sep=";", decimal=",", encoding="utf-8-sig")
        pd.testing.assert_frame_equal(decoded, frame.reset_index(drop=True), check_dtype=False)


def test_missing_target_only_affects_scoring(scenario):
    db, data = scenario
    data.loc[data.timestamp == T + HORIZON, "load_kw"] = np.nan
    c, rows = calculate(db.get_card(1), T, T + 2 * STEP, 50, 1250)
    summary = archive_tables(c, rows)[0]
    assert summary["Оценено"].tolist()[1:] == [1, 1]
    assert summary["Пропущено при оценке"].tolist()[1:] == [1, 1]


def test_reverse_flow_and_zero_peak(scenario):
    db, data = scenario
    data.loc[data.timestamp == T, "load_kw"] = -100.
    c, rows = calculate(db.get_card(1), T, T + STEP, 50, 1250)
    summary = archive_tables(c, rows)[0]
    assert (summary["Пик, кВт"] == 0).all()
    assert summary["Снижение, %"].isna().all()
    assert summary["Обратный поток, кВт·ч"].tolist() == [25.] * 3


def test_pending_publication_and_unavailable_actual(scenario):
    db, data = scenario
    data.loc[data.timestamp == T - STEP, "usable_at"] = T + STEP
    with pytest.raises(ValueError, match="не опубликовано"):
        calculate(db.get_card(1), T, T + STEP, 50, 1250)
    calculate(db.get_card(1), T, T + HORIZON, 50, 1250, method="weekly")
    data.loc[data.timestamp == T - STEP, "usable_at"] = T
    data.loc[data.timestamp == T, "load_kw"] = np.nan
    calculate(db.get_card(1), T, T + HORIZON, 50, 1250, method="mlp")
    with pytest.raises(ValueError, match="Нет измерения"):
        calculate(db.get_card(1), T, T + STEP, 50, 1250)


def test_gap_suggests_continuous_period(scenario):
    db, data = scenario
    data.loc[data.timestamp == T + STEP * 6, "load_kw"] = np.nan
    with pytest.raises(ValueError, match="с 27.09 16:30 до 27.09 18:00 UTC"):
        calculate(db.get_card(1), T, T + HORIZON, 50, 1250)
    assert not db.list_runs()


def test_last_valid_origin(scenario):
    db, _ = scenario
    calculate(db.get_card(1), LAST, LAST + STEP, 50, 1250)
    with pytest.raises(ValueError, match="недоступна"):
        calculate(db.get_card(1), LAST, LAST + 2 * STEP, 50, 1250)


def test_app_missing_model_date_and_invalid_soc(scenario, monkeypatch):
    db, _ = scenario
    app = start_page()
    app.date_input[0].set_value(date(2024, 11, 1))
    app.button[0].click().run()
    assert "недоступна" in app.error[0].value
    app.date_input[0].set_value(T.date())
    app.number_input[0].set_value(95.)
    app.button[0].click().run()
    assert "вне заданных границ" in app.error[0].value
    app.number_input[0].set_value(50.)
    monkeypatch.setattr(experiment, "load_model", lambda: experiment_missing_model(db.path.parent))
    app.button[0].click().run()
    assert "Нет модели" in app.error[0].value
    assert not db.list_runs()
    app.selectbox[0].set_value("weekly")
    app.button[0].click().run()
    assert not app.exception and not app.error and len(db.list_runs()) == 1


def experiment_missing_model(folder):
    from src.forecast import load_model
    return load_model(folder)


def test_app_archive_filter_and_reopen(scenario):
    db, _ = scenario
    app = start_page()
    app.segmented_control[0].set_value("Архивное сравнение").run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert len(app.dataframe[2].value) == 32
    app.radio[0].set_value("MLP").run()
    assert len(app.dataframe[2].value) == 16
    app = start_page()
    app.segmented_control[0].set_value("История").run()
    app.button[0].click().run()
    assert "совпали" in app.success[0].value
    assert not app.exception and len(db.list_runs()) == 1


def test_app_registry_create_edit_and_validate(scenario):
    db, _ = scenario
    app = start_page()
    app.segmented_control[0].set_value("Накопители").run()
    app.radio[0].set_value("Создать карточку").run()
    app.text_input[0].set_value("Вторая")
    app.number_input[0].set_value(1200.)
    app.button[0].click().run()
    assert db.get_card(2).battery.capacity_kwh == 1200.
    app.radio[0].set_value("Изменить выбранную").run()
    app.number_input[0].set_value(-1.)
    app.button[0].click().run()
    assert app.error and db.get_card(2).battery.capacity_kwh == 1200.
    app.number_input[0].set_value(900.)
    app.button[0].click().run()
    assert db.get_card(2).battery.capacity_kwh == 900.
    assert db.get_card(1).battery.capacity_kwh == 1000.
