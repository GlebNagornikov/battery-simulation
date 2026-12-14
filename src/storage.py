"""Local card registry and all-or-nothing journals for OS Edam."""

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass, field
from itertools import tee
from pathlib import Path
from uuid import uuid4

import pandas as pd

from src.battery import Battery, Execution, Plan, PlannedStep, Step, _check_numbers, execute_first, plan
from src.data import DATA_SHA256, PROJECT_DIR, SERIES, STEP, read_scenario
from src.features import HORIZON

DB_PATH = PROJECT_DIR / "data" / "battery.sqlite3"


def _text(value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Заполните текстовые поля.")
    return value.strip()


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), default=float)


def _card_values(name: str, location: str, battery: Battery) -> dict:
    # sqlite3 otherwise binds NumPy integer scalars as binary buffers.
    params = {key: float(value) for key, value in asdict(battery).items()}
    return dict(name=_text(name), location=_text(location), **params)


def _utc(value) -> pd.Timestamp:
    time = pd.Timestamp(value)
    if pd.isna(time) or time.tz is None:
        raise ValueError("Нужно время с часовым поясом на сетке 15 минут.")
    time = time.tz_convert("UTC")
    if time != time.floor(STEP):
        raise ValueError("Нужно время с часовым поясом на сетке 15 минут.")
    return time


@dataclass(frozen=True)
class Card:
    id: int
    name: str
    location: str
    battery: Battery


def default_card() -> Card:
    params = read_scenario()["battery"].copy()
    params.pop("soc_initial_percent")
    return Card(0, params.pop("name"), SERIES, Battery(**params))


@dataclass(frozen=True)
class Conditions:
    card: Card
    start_utc: pd.Timestamp
    end_utc: pd.Timestamp  # Exclusive. Four hours for a recommendation.
    mode: str
    versions: dict[str, str]
    limit_kw: float
    initial_soc_percent: float
    series: str = SERIES
    data_sha256: str = DATA_SHA256
    request_id: str = field(default_factory=lambda: uuid4().hex)
    # Published history before a recommendation, or scoring tail after a simulation.
    context_kw: tuple[float | None, ...] = ()

    def __post_init__(self):
        self.card.battery.initial_energy(self.initial_soc_percent)
        _check_numbers(self.limit_kw)
        if self.limit_kw < 0:
            raise ValueError("Целевой предел импорта не может быть отрицательным.")
        start, end = _utc(self.start_utc), _utc(self.end_utc)
        if self.mode not in ("recommendation", "archive") or end <= start:
            raise ValueError("Неверный режим или период.")
        if self.mode == "recommendation" and end - start != HORIZON:
            raise ValueError("Рекомендация требует прогноза на четыре часа.")
        if self.context_kw:
            if len(self.context_kw) != (8 if self.mode == "recommendation" else HORIZON // STEP - 1):
                raise ValueError("Неверное число дополнительных измерений.")
            _check_numbers(*(v for v in self.context_kw if v is not None))
        if not self.versions or not self.versions.keys() <= {"weekly", "mlp"}:
            raise ValueError("Укажите методы прогноза и их версии.")
        for value in (self.series, self.data_sha256, self.request_id, *self.versions.values()):
            _text(value)


@dataclass(frozen=True)
class JournalStep:
    origin_utc: pd.Timestamp
    method: str
    schedule: Plan
    execution: Execution | None = None


def replay(c: Conditions, rows: Iterable[JournalStep]) -> Iterator[JournalStep]:
    """Recompute from the snapshot, stored forecasts and measurements only."""
    battery = c.card.battery
    energy = dict.fromkeys(c.versions, battery.initial_energy(c.initial_soc_percent))
    stop = _utc(c.end_utc) if c.mode == "archive" else _utc(c.start_utc) + STEP
    expected = _utc(c.start_utc)
    pending = set(c.versions)
    actual = None
    for row in rows:
        if expected >= stop or _utc(row.origin_utc) != expected or row.method not in pending:
            raise ValueError("Пропуск, дубликат или нарушение порядка шагов.")
        forecast = [r.forecast_kw for r in row.schedule.steps]
        schedule = plan(battery, energy[row.method], forecast, c.limit_kw)
        result = None
        if c.mode == "archive":
            if row.execution is None:
                raise ValueError("Нет фактического измерения.")
            result = execute_first(schedule, row.execution.actual_load_kw)
            if actual is not None and actual != result.actual_load_kw:
                raise ValueError("Измерения обоих методов должны совпадать.")
            actual = result.actual_load_kw
            energy[row.method] = result.step.after_kwh
        elif row.execution is not None:
            raise ValueError("В рекомендации нет фактического исполнения.")
        yield JournalStep(expected, row.method, schedule, result)
        pending.remove(row.method)
        if not pending:
            expected += STEP
            pending = set(c.versions)
            actual = None
    if expected != stop:
        raise ValueError("Журнал не покрывает заданный период для всех методов.")


def _encode_steps(c: Conditions, rows: Iterable[JournalStep]):
    original, inputs = tee(rows)
    for row, checked in zip(original, replay(c, inputs), strict=True):
        if row != checked:
            raise ValueError("План или исполнение не соответствует условиям и предыдущему шагу.")
        first = row.schedule.steps[0]
        s, result = first.step, row.execution
        measurements = (None,) * 4
        if result:
            measurements = (float(result.actual_load_kw), float(result.grid_kw),
                            float(result.export_kwh), float(result.above_limit_kw))
        yield (checked.origin_utc.isoformat(), row.method, _json([asdict(r) for r in row.schedule.steps]),
               float(first.forecast_kw), float(s.charge_kw), float(s.discharge_kw),
               float(s.after_kwh), float(s.loss_kwh), *measurements)


def _decode_step(row, limit_kw):
    planned = []
    for item in json.loads(row["plan_json"]):
        step = Step(**item.pop("step"))
        # Older logs used shorter labels. Keep the stored snapshot intact.
        item["reason"] = item["reason"].replace("выше предела.", "выше целевого предела импорта.").replace(
            "до предела.", "до целевого предела импорта.")
        planned.append(PlannedStep(**item, step=step))
    schedule = Plan(limit_kw, tuple(planned))
    result = None
    if row["actual_load_kw"] is not None:
        result = Execution(planned[0].step, row["actual_load_kw"], row["grid_kw"],
                           row["export_kwh"], row["above_limit_kw"])
    return JournalStep(pd.Timestamp(row["origin_utc"]), row["method"], schedule, result)


def _read_conditions(row):
    snapshot = json.loads(row["snapshot_json"])
    context = tuple(snapshot.pop("context_kw", ()))
    battery = Battery(**snapshot.pop("battery"))
    return Conditions(Card(**snapshot, battery=battery), pd.Timestamp(row["start_utc"]),
                      pd.Timestamp(row["end_utc"]), row["mode"], json.loads(row["versions_json"]),
                      row["limit_kw"], row["initial_soc_percent"], row["series"],
                      row["data_sha256"], row["request_id"], context)


def _card(row):
    params = dict(row)
    params.pop("is_deleted")
    return Card(params.pop("id"), params.pop("name"), params.pop("location"), Battery(**params))


class Storage:
    def __init__(self, path: Path = DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connection() as db:
            db.executescript(Path(__file__).with_name("schema.sql").read_text(encoding="utf-8"))
            db.execute("BEGIN IMMEDIATE")
            if "is_deleted" not in {r["name"] for r in db.execute("PRAGMA table_info(batteries)")}:
                db.execute("ALTER TABLE batteries ADD COLUMN is_deleted INTEGER NOT NULL DEFAULT 0 "
                           "CHECK (is_deleted IN (0,1))")
            # Count retired cards too, so deleting the last one does not recreate the demo.
            if not db.execute("SELECT 1 FROM batteries LIMIT 1").fetchone():
                card = default_card()
                self._insert_card(db, card.name, card.location, card.battery)

    @contextmanager
    def _connection(self):
        with closing(sqlite3.connect(self.path)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            with db:  # Commit only on successful exit, otherwise roll back.
                yield db

    @staticmethod
    def _insert_card(db, name, location, battery):
        values = _card_values(name, location, battery)
        return db.execute("""
            INSERT INTO batteries (name,location,capacity_kwh,max_charge_kw,max_discharge_kw,
                soc_min_percent,soc_max_percent,charge_efficiency,discharge_efficiency)
            VALUES (:name,:location,:capacity_kwh,:max_charge_kw,:max_discharge_kw,
                :soc_min_percent,:soc_max_percent,:charge_efficiency,:discharge_efficiency)
        """, values).lastrowid

    def create_card(self, name: str, location: str, battery: Battery) -> int:
        with self._connection() as db:
            return self._insert_card(db, name, location, battery)

    def list_cards(self) -> list[Card]:
        with self._connection() as db:
            return [_card(row) for row in db.execute("SELECT * FROM batteries WHERE is_deleted=0 ORDER BY id")]

    def get_card(self, card_id: int) -> Card:
        with self._connection() as db:
            row = db.execute("SELECT * FROM batteries WHERE id=? AND is_deleted=0", (card_id,)).fetchone()
            if row is None:
                raise ValueError("Карточка не найдена.")
            return _card(row)

    def update_card(self, card: Card) -> None:
        values = dict(id=card.id, **_card_values(card.name, card.location, card.battery))
        with self._connection() as db:
            changed = db.execute("""
                UPDATE batteries SET name=:name, location=:location, capacity_kwh=:capacity_kwh,
                    max_charge_kw=:max_charge_kw, max_discharge_kw=:max_discharge_kw,
                    soc_min_percent=:soc_min_percent, soc_max_percent=:soc_max_percent,
                    charge_efficiency=:charge_efficiency, discharge_efficiency=:discharge_efficiency
                WHERE id=:id AND is_deleted=0
            """, values)
            if not changed.rowcount:
                raise ValueError("Карточка не найдена.")

    def delete_card(self, card: Card) -> None:
        """Retire only the confirmed version, preserving the foreign key for saved runs."""
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT * FROM batteries WHERE id=? AND is_deleted=0", (card.id,)).fetchone()
            if row is None or _card(row) != card:
                raise ValueError("Карточка изменилась или уже удалена. Обновите реестр.")
            db.execute("UPDATE batteries SET is_deleted=1 WHERE id=?", (card.id,))

    def list_runs(self) -> list[tuple[int, Conditions]]:
        with self._connection() as db:
            return [(r["id"], _read_conditions(r)) for r in db.execute("SELECT * FROM runs ORDER BY id DESC")]

    def get_run(self, run_id: int) -> tuple[Conditions, list[JournalStep]]:
        with self._connection() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            if row is None:
                raise ValueError("Расчёт не найден.")
            c = _read_conditions(row)
            steps = db.execute("SELECT * FROM steps WHERE run_id=? ORDER BY origin_utc, method", (run_id,))
            return c, [_decode_step(r, c.limit_kw) for r in steps]

    def delete_runs(self, selected: dict[int, str]) -> None:
        """Delete only confirmed snapshots, including their steps, or roll back the whole selection."""
        if not selected:
            raise ValueError("Выберите хотя бы один расчёт.")
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            for run_id, request_id in selected.items():
                row = db.execute("SELECT request_id FROM runs WHERE id=?", (run_id,)).fetchone()
                if row is None or row["request_id"] != request_id:
                    raise ValueError("История изменилась. Заново выберите расчёты для удаления.")
                db.execute("DELETE FROM steps WHERE run_id=?", (run_id,))
                db.execute("DELETE FROM runs WHERE id=?", (run_id,))

    def save_run(self, conditions: Conditions, rows: Iterable[JournalStep]) -> int:
        """Reuse the request ID for retries. A new calculation gets a new ID."""
        c = conditions
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT * FROM runs WHERE request_id=?", (c.request_id,)).fetchone()
            if previous:
                old, saved = self.get_run(previous["id"])
                if old != c or saved != sorted(rows, key=lambda r: (r.origin_utc, r.method)):
                    raise ValueError("Для этого запроса уже сохранён другой результат.")
                return previous["id"]
            if db.execute("SELECT 1 FROM batteries WHERE id=? AND is_deleted=1", (c.card.id,)).fetchone():
                raise ValueError("Карточка удалена. Выберите другую батарею.")
            run_id = db.execute("""
                INSERT INTO runs (request_id,battery_id,snapshot_json,series,data_sha256,start_utc,
                    end_utc,mode,versions_json,limit_kw,initial_soc_percent)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)
            """, (c.request_id, c.card.id, _json(dict(asdict(c.card), context_kw=c.context_kw)), c.series, c.data_sha256,
                  _utc(c.start_utc).isoformat(), _utc(c.end_utc).isoformat(), c.mode, _json(c.versions),
                  float(c.limit_kw), float(c.initial_soc_percent))).lastrowid
            db.executemany("""
                INSERT INTO steps (run_id,origin_utc,method,plan_json,forecast_kw,charge_kw,discharge_kw,
                    after_kwh,loss_kwh,actual_load_kw,grid_kw,export_kwh,above_limit_kw)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, ((run_id, *values) for values in _encode_steps(c, rows)))
            return run_id
