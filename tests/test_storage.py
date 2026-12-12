import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.battery import execute_first, plan
from src.data import PROJECT_DIR, STEP, read_scenario
from src.features import HORIZON
from src.storage import Conditions, JournalStep, Storage, replay

START = pd.Timestamp("2024-09-27T16:30Z")


@pytest.fixture
def store(tmp_path):
    return Storage(tmp_path / "проверка" / "battery.sqlite3")


@pytest.fixture
def archive(store):
    card = store.get_card(1)
    c = Conditions(card, START, START + 3 * STEP, "archive", {"mlp": "test-v1", "weekly": "7d"}, 1250, 50)
    energy = dict.fromkeys(c.versions, 500)
    rows = []
    for i, actual in enumerate((1330, 50, -100)):
        for method, peak in (("mlp", 1350), ("weekly", 1550)):
            p = plan(card.battery, energy[method], [peak] + [600] * 15, c.limit_kw)
            result = execute_first(p, actual)
            rows.append(JournalStep(START + i * STEP, method, p, result))
            energy[method] = result.step.after_kwh
    return c, rows


def test_cards_and_independent_snapshot_after_restart(store, archive):
    c, rows = archive
    card = c.card
    assert card.name == read_scenario()["battery"]["name"]
    assert card.battery.capacity_kwh == 1000
    other = store.create_card("  Второй 'А'  ", "Узел 2", card.battery)
    assert store.get_card(other).name == "Второй 'А'"
    run_id = store.save_run(c, rows)
    updated = replace(card, name="Изменён", battery=replace(card.battery, capacity_kwh=1200))
    store.update_card(updated)
    reopened = Storage(store.path)
    assert reopened.list_cards() == [updated, store.get_card(other)]
    assert reopened.list_runs() == [(run_id, c)]
    assert reopened.get_run(run_id) == reopened.get_run(run_id) == (c, rows)
    snapshot, journal = reopened.get_run(run_id)
    assert list(replay(snapshot, journal)) == rows
    assert list(replay(replace(snapshot, card=updated), journal)) != rows
    assert rows[3].execution.export_kwh == 50
    assert rows[1].schedule.steps[0].uncovered_kw == 50
    subprocess.run([sys.executable, "-c", """
import sys
from src.storage import Storage
db = Storage(sys.argv[1])
assert db.get_card(1).battery.capacity_kwh == 1200
c, rows = db.get_run(1)
assert c.card.battery.capacity_kwh == 1000
assert len(rows) == 6 and all(len(r.schedule.steps) == 16 for r in rows)
assert rows[0].execution.grid_kw == 1230
assert rows[-1].execution.export_kwh == 87.5
""", str(store.path)], cwd=PROJECT_DIR, check=True)


def test_retry_vs_new_calculation(store, archive):
    c, rows = archive
    first = store.save_run(c, iter(rows))
    assert Storage(store.path).save_run(c, rows) == first
    with pytest.raises(ValueError, match="другой результат"):
        store.save_run(replace(c, initial_soc_percent=60), rows)
    with pytest.raises(ValueError, match="другой результат"):
        store.save_run(c, rows[:-1])
    assert store.save_run(replace(c, request_id="new"), rows) != first
    assert len(store.list_runs()) == 2


def test_numpy_card_roundtrip(store):
    battery = replace(store.get_card(1).battery, capacity_kwh=np.int64(1200))
    key = store.create_card("Тест", "Узел", battery)
    card = store.get_card(key)
    assert card.battery.capacity_kwh == 1200
    store.update_card(replace(card, battery=replace(battery, max_charge_kw=np.int32(300))))
    assert store.get_card(key).battery.max_charge_kw == 300


def test_abort_on_fourth_insert_rolls_back_only_new_run(store, archive):
    c, rows = archive
    previous = store.save_run(c, rows)
    with closing(sqlite3.connect(store.path)) as db:
        db.execute("""
            CREATE TRIGGER stop_mid_write BEFORE INSERT ON steps
            WHEN (SELECT count(*) FROM steps WHERE run_id=NEW.run_id)=3
            BEGIN SELECT RAISE(ABORT, 'fourth insert'); END
        """)
        retry = replace(c, request_id="interrupted")
        with pytest.raises(sqlite3.IntegrityError, match="fourth insert"):
            store.save_run(retry, rows)
        assert db.execute("SELECT count(*) FROM runs").fetchone() == (1,)
        assert db.execute("SELECT DISTINCT run_id FROM steps").fetchall() == [(previous,)]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
        assert db.execute("PRAGMA integrity_check").fetchone() == ("ok",)
        db.execute("DROP TRIGGER stop_mid_write")
    assert Storage(store.path).get_run(previous) == (c, rows)
    assert store.get_run(store.save_run(retry, rows)) == (retry, rows)


def test_recommendation_has_no_measured_values(store):
    card = store.get_card(1)
    c = Conditions(card, START, START + HORIZON, "recommendation", {"mlp": "v1"}, 1250, 10)
    p = plan(card.battery, 100, [1200] * 15 + [1500], c.limit_kw)
    row = JournalStep(START, "mlp", p)
    assert p.steps[0].step.charge_kw == 50
    with pytest.raises(ValueError, match="фактического"):
        store.save_run(c, [replace(row, execution=execute_first(p, 1120))])
    assert store.get_run(store.save_run(c, [row])) == (c, [row])
    with closing(sqlite3.connect(store.path)) as db:
        assert db.execute("SELECT actual_load_kw,grid_kw,charge_kw FROM steps").fetchone() == (None, None, 50)


def test_refuse_broken_journals(store, archive):
    c, rows = archive
    different = replace(rows[1], execution=execute_first(rows[1].schedule, 1500))
    wrong_grid = replace(rows[0], execution=replace(rows[0].execution, grid_kw=0))
    reset = replace(rows[0], origin_utc=START + STEP)
    for invalid in ([], rows[:-1], rows + rows, [rows[0]] * 2, [rows[1], rows[2]],
                    [rows[0], different], [wrong_grid], rows[:2] + [reset],
                    [replace(rows[0], execution=None)], [replace(rows[0], method="unknown")]):
        with pytest.raises(ValueError):
            store.save_run(c, invalid)
    assert store.list_runs() == []


@pytest.mark.parametrize("field,value", [
    ("capacity_kwh", 0), ("max_charge_kw", -1), ("max_discharge_kw", 0),
    ("soc_min_percent", -1), ("soc_max_percent", 101), ("soc_min_percent", 90),
    ("soc_max_percent", 5), ("charge_efficiency", 0), ("discharge_efficiency", 1.01),
    ("charge_efficiency", float("nan")), ("capacity_kwh", float("inf")), ("capacity_kwh", True),
])
def test_invalid_card_parameters(store, field, value):
    old = store.get_card(1)
    with pytest.raises(ValueError):
        store.update_card(replace(old, battery=replace(old.battery, **{field: value})))
    assert store.get_card(1) == old


def test_invalid_card_text_and_unknown_ids(store):
    card = store.get_card(1)
    with pytest.raises(ValueError):
        store.create_card("  ", "Линия", card.battery)
    with pytest.raises(ValueError):
        store.update_card(replace(card, location=""))
    for operation in (store.get_card, store.get_run):
        with pytest.raises(ValueError):
            operation(777)
    with pytest.raises(ValueError):
        store.update_card(replace(card, id=777))
    assert store.list_cards() == [card]


@pytest.mark.parametrize("change", [
    {"initial_soc_percent": 9.99}, {"initial_soc_percent": 90.01}, {"initial_soc_percent": float("nan")},
    {"limit_kw": -1}, {"limit_kw": float("inf")}, {"versions": {}}, {"versions": {"weekly": ""}},
    {"start_utc": START.tz_localize(None)}, {"start_utc": START + pd.Timedelta(minutes=1)},
    {"end_utc": START}, {"mode": "recommendation"},
])
def test_invalid_conditions(store, archive, change):
    c, _ = archive
    with pytest.raises(ValueError):
        replace(c, **change)
    assert not store.list_runs()


def test_sql_constraints_and_missing_card(store, archive):
    c, rows = archive
    with closing(sqlite3.connect(store.path)) as db:
        for field, bad in (("max_charge_kw", -1), ("soc_min_percent", 99), ("discharge_efficiency", 0)):
            with pytest.raises(sqlite3.IntegrityError), db:
                db.execute(f"UPDATE batteries SET {field}=?", (bad,))
    with pytest.raises(sqlite3.IntegrityError):
        store.save_run(replace(c, card=replace(c.card, id=777)), rows)
    assert not store.list_runs()
