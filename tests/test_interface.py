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
    assert len(next(d.value for d in app.dataframe if "Команда" in d.value)) == 32
    app.radio[0].set_value("MLP").run()
    assert len(next(d.value for d in app.dataframe if "Команда" in d.value)) == 16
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


def test_delete_selected_only_and_rollback(scenario):
    db, _ = scenario
    card = db.get_card(1)
    for soc in (50, 10, 80):
        db.save_run(*calculate(card, T, T + 2 * STEP, soc, 1250))
    old = {i: c.request_id for i, c in db.list_runs()}
    saved = db.get_run(2)
    with pytest.raises(ValueError, match="История изменилась"):
        db.delete_runs({1: old[1], 2: "different-request"})
    assert len(db.list_runs()) == 3 and len(db.get_run(1)[1]) == 4
    db.delete_runs({1: old[1], 3: old[3]})
    assert db.list_runs() == [(2, saved[0])]
    assert db.get_run(2) == saved and db.get_card(1) == card
    with db._connection() as conn:
        assert conn.execute("SELECT DISTINCT run_id FROM steps").fetchall()[0][0] == 2
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()


def test_history_selection_and_confirmation(scenario):
    db, _ = scenario
    for soc in (50, 10):
        db.save_run(*calculate(db.get_card(1), T, T + HORIZON, soc, 1250, method="weekly"))
    app = start_page()
    app.segmented_control[0].set_value("История").run()
    assert "Прогноз и план" in app.multiselect[0].options[0]
    token = db.get_run(1)[0].request_id
    app.multiselect[0].set_value([token]).run()
    assert not app.exception
    assert next(b for b in app.button if b.label == "Удалить из истории").disabled
    assert len(db.list_runs()) == 2
    next(b for b in app.checkbox if "Подтверждаю" in b.label).check().run()
    next(b for b in app.button if b.label == "Удалить из истории").click().run()
    assert not app.exception and [i for i, c in db.list_runs()] == [2]


def test_example_and_legend_do_not_save_extra_runs(scenario):
    db, _ = scenario
    app = start_page()
    app.segmented_control[0].set_value("Архивное сравнение").run()
    app.toggle[0].set_value(True).run()
    assert app.date_input[0].value == date(2024, 10, 23)
    assert app.number_input[1].value == 900.
    app.button[0].click().run()
    assert not app.exception and not app.error
    c = db.list_runs()[0][1]
    assert c.start_utc == pd.Timestamp("2024-10-23T14:30Z") and c.end_utc == c.start_utc + HORIZON
    for box in app.checkbox:
        box.uncheck()
    app.run()
    assert not app.exception and len(db.list_runs()) == 1
    assert any("Включите хотя бы одну" in item.value for item in app.info)
    from src.labels import HINTS, BEFORE, AFTER
    for frame in app.dataframe:
        keys = list(frame.value.columns)
        assert all(HINTS[key] for key in keys)
        if BEFORE in keys:
            assert keys.index(BEFORE) + 1 == keys.index(AFTER)


def test_launcher_reuses_or_starts_server(monkeypatch):
    from src import launch
    from streamlit.web import cli
    calls = []
    monkeypatch.setattr(launch, "available", lambda port: False)
    monkeypatch.setattr(launch, "running", lambda url: True)
    monkeypatch.setattr(launch.webbrowser, "open", lambda url: calls.append(url) or True)
    assert launch.main() == 0 and calls == ["http://127.0.0.1:8502"]
    monkeypatch.setattr(launch, "running", lambda url: False)
    monkeypatch.setattr(launch, "available", lambda port: True)
    monkeypatch.setattr(cli, "main", lambda args, standalone_mode: calls.append(args))
    launch.main()
    assert calls[1][0] == "run" and Path(calls[1][1]).is_file()
    assert "--server.showEmailPrompt=false" in calls[1]
    assert "--server.headless=false" in calls[1] and "--server.port=8502" in calls[1]
    monkeypatch.setattr(launch, "available", lambda port: port == 8503)
    launch.main()
    assert "--server.port=8503" in calls[2]

def test_explanations_only_at_intended_controls(scenario):
    from src.labels import REPLAY, ROLLING, SITE, SITE_HELP

    app = start_page()
    for archive in (False, True):
        if archive:
            app.segmented_control[0].set_value("Архивное сравнение").run()
        app.button[0].click().run()
        assert not app.exception and not app.error
        for item in app.caption:
            assert item.value not in (REPLAY, ROLLING, SITE_HELP)
            assert "Время окончания задаёт правую границу" not in item.value
            assert "Для примера с разными пиками выберите" not in item.value
        conditions = next(e for e in app.expander if e.label == "Сохранённые условия и проверка расчёта")
        assert not any(SITE in t.value for t in conditions.text)
        assert conditions.button[0].proto.help == REPLAY
        plan = next(m for m in app.markdown if m.value == "**План на 16 интервалов**")
        assert plan.proto.help == ("" if archive else ROLLING)
        if archive:
            link = next(m for m in app.markdown if "Как связан журнал с планами?" in m.value)
            assert link.proto.help == ROLLING
    app.segmented_control[0].set_value("Накопители").run()
    assert not app.exception
    assert all(item.value != SITE_HELP for item in app.caption)
    assert next(field for field in app.text_input if field.label == SITE).proto.help == SITE_HELP


def test_modes_and_grid_target(scenario):
    from src.labels import MODE_HELP

    app = start_page()
    switch = app.segmented_control[0]
    assert switch.proto.help == MODE_HELP
    assert "один прогноз" in MODE_HELP and "первую команду к измеренной нагрузке" in MODE_HELP
    for mode in ("Прогноз и план", "Архивное сравнение"):
        app.segmented_control[0].set_value(mode).run()
        assert app.number_input[1].label == "Целевой предел импорта, кВт"
        app.button[0].click().run()
        assert not app.exception and not app.error
        assert any("Целевой предел импорта 1250" in box.label for box in app.checkbox)
        assert any("Целевой предел импорта 1250" in c.value for c in app.caption)
        assert "Превышение целевого предела импорта, кВт" in app.dataframe[-1].value


def test_delete_card_confirm_selection_and_empty_registry(scenario):
    db, _ = scenario
    card = db.get_card(1)
    second = db.create_card("Вторая", card.location, card.battery)
    run_id = db.save_run(*calculate(card, T, T + 2 * STEP, 50, 1250))
    saved = db.get_run(run_id)
    app = start_page()
    app.segmented_control[0].set_value("Накопители").run()
    assert app.button[-1].disabled and len(db.list_cards()) == 2
    app.checkbox[0].check().run()
    app.sidebar.selectbox[0].set_value(second).run()
    assert app.button[-1].disabled and not app.checkbox[0].value
    app.checkbox[0].check().run()
    app.button[-1].click().run()
    assert not app.exception and db.list_cards() == [card]
    assert app.sidebar.selectbox[0].value == 1 and app.button[-1].disabled
    app.checkbox[0].check().run()
    app.button[-1].click().run()
    assert not app.exception and not app.sidebar.selectbox
    assert storage.Storage(db.path).list_cards() == []
    for page in ("Прогноз и план", "Архивное сравнение"):
        app.segmented_control[0].set_value(page).run()
        assert not app.exception and not app.date_input and "создайте карточку" in app.info[0].value
    app.segmented_control[0].set_value("История").run()
    assert not app.exception and db.get_run(run_id) == saved
    next(b for b in app.button if "сверить" in b.label).click().run()
    assert any("совпали" in message.value for message in app.success)
    app.segmented_control[0].set_value("Накопители").run()
    app.text_input[0].set_value("Новая")
    app.button[0].click().run()
    assert not app.exception and [c.name for c in db.list_cards()] == ["Новая"]
    assert app.sidebar.selectbox[0].value == db.list_cards()[0].id


def test_old_registry_and_journal_after_card_removal(scenario):
    from dataclasses import replace

    db, _ = scenario
    card = db.get_card(1)
    run_id = db.save_run(*calculate(card, T, T + HORIZON, 50, 900, method="weekly"))
    saved = db.get_run(run_id)
    with db._connection() as conn:
        conn.execute("ALTER TABLE batteries DROP COLUMN is_deleted")
        conn.execute("UPDATE steps SET plan_json=replace(plan_json, 'выше целевого предела импорта.', 'выше предела.')")
    db = storage.Storage(db.path)
    assert db.list_cards() == [card] and db.get_run(run_id) == saved
    changed = replace(card, name="Другая")
    db.update_card(changed)
    with pytest.raises(ValueError, match="изменилась"):
        db.delete_card(card)
    assert db.list_cards() == [changed]
    db.delete_card(changed)
    with pytest.raises(ValueError, match="не найдена"):
        db.get_card(card.id)
    with pytest.raises(ValueError, match="не найдена"):
        db.update_card(card)
    with pytest.raises(ValueError, match="удалена"):
        db.save_run(*calculate(card, T, T + HORIZON, 50, 1250, method="weekly"))
    assert db.get_run(run_id) == saved
    assert list(storage.replay(*saved)) == saved[1]
    with db._connection() as conn:
        assert not conn.execute("PRAGMA foreign_key_check").fetchall()
