from dataclasses import replace
from math import fsum
from random import Random

import pytest

from src.battery import Battery, battery_step, execute_first, plan, rolling_steps
from src.data import read_scenario
from src.reporting import battery_example


CELL = Battery(100, 30, 30, 10, 90, 0.9, 0.9)


def window(*values):
    return [*values, *([200] * (16 - len(values)))]


def test_discharge_and_soc_without_loss():
    b = replace(CELL, capacity_kwh=200, discharge_efficiency=1, charge_efficiency=1)
    step = battery_step(b, b.initial_energy(50), discharge_kw=20)
    assert step.grid_kw(240) == 220
    assert step.after_kwh == 95
    assert step.soc_percent == 47.5
    assert step.loss_kwh == 0


def test_separate_efficiencies():
    b = replace(CELL, charge_efficiency=0.8)
    up = battery_step(b, 50, charge_kw=20)
    down = battery_step(b, 50, discharge_kw=20)
    assert up.after_kwh == 54 and up.loss_kwh == 1
    assert up.grid_kw(200) == 220
    assert down.after_kwh == pytest.approx(50 - 5 / 0.9)
    assert down.loss_kwh == pytest.approx(5 / 0.9 - 5)


def test_bounds_and_partial_steps():
    assert battery_step(CELL, 90, charge_kw=30).charge_kw == 0
    assert battery_step(CELL, 10, discharge_kw=30).discharge_kw == 0
    up = battery_step(CELL, 89, charge_kw=30)
    assert up.charge_kw == pytest.approx(4 / 0.9)
    assert up.after_kwh == 90
    empty = plan(CELL, 10, window(240), 220).steps[0]
    assert empty.step.action == "Ожидание" and empty.uncovered_kw == 20
    assert "недостаток энергии" in empty.reason
    full = plan(CELL, 90, [180] + [260] * 15, 220).steps[0]
    assert full.step.action == "Ожидание" and "верхняя" in full.reason


def test_power_limits_and_uncovered_peak():
    b = replace(CELL, max_charge_kw=12)
    assert battery_step(b, 50, charge_kw=40).charge_kw == 12
    assert battery_step(b, 50, discharge_kw=40).discharge_kw == 30
    result = plan(b, 10, window(140, 265), 220)
    first, second = result.steps[:2]
    assert first.step.charge_kw == 12
    assert first.future_need_kwh == pytest.approx(30 * 0.25 / 0.9)
    assert second.step.discharge_kw == pytest.approx(12 * 0.9**2)
    assert second.step.after_kwh == 10
    assert result.max_uncovered_kw == pytest.approx(45 - 12 * 0.9**2)
    assert "мощности" in second.reason and "энергии" in second.reason


def test_insufficient_energy_prioritizes_current_peak():
    first, second = plan(CELL, 12, window(240, 240), 220).steps[:2]
    assert first.step.discharge_kw == pytest.approx(7.2)
    assert first.uncovered_kw == pytest.approx(12.8)
    assert second.step.discharge_kw == 0 and second.uncovered_kw == 20


def test_idle_without_peak_and_with_sufficient_reserve():
    idle = plan(CELL, 10, window(-50, 220), 220)
    assert len(idle.steps) == 16 and idle.max_uncovered_kw == 0
    assert all(row.step.action == "Ожидание" and row.step.after_kwh == 10 for row in idle.steps)
    assert plan(CELL, 50, window(150, 240), 220).steps[0].step.action == "Ожидание"
    assert plan(CELL, 10, window(220, 240), 220).steps[0].step.action == "Ожидание"


def test_last_interval_peak_charge_only_deficit_and_headroom():
    result = plan(CELL, 10, [210] + [180] * 14 + [240], 220)
    assert result.steps[0].step.charge_kw == 10
    assert result.steps[1].step.charge_kw == pytest.approx(20 / 0.9**2 - 10)
    assert all(row.step.charge_kw == 0 for row in result.steps[2:])
    assert result.steps[-1].step.after_kwh == 10
    assert result.max_uncovered_kw == 0
    assert plan(CELL, 10, [210] + [180] * 14 + [240], 240).steps[0].step.charge_kw == 0


def test_wrong_forecast_cannot_revise_action_and_export_is_accounted_for():
    schedule = plan(CELL, 50, window(240), 220)
    high = execute_first(schedule, 290)
    low = execute_first(schedule, 5)
    assert high.step == low.step == schedule.steps[0].step
    assert high.grid_kw == 270 and high.above_limit_kw == 50
    assert low.grid_kw == -15 and low.export_kwh == 3.75
    assert low.above_limit_kw == schedule.max_uncovered_kw == 0
    charging = execute_first(plan(CELL, 10, window(200, 240), 220), 230)
    assert charging.grid_kw == 250 and charging.above_limit_kw == 30


def test_replan_discards_remaining_commands_and_does_not_read_ahead():
    events = []

    def forecasts():
        events.append("first")
        yield window(200, 240)
        events.append("second")
        yield window(180)

    def measurements():
        events.append("now")
        yield 190
        events.append("later")
        yield 300

    runs = rolling_steps(CELL, 10, 220, forecasts(), measurements())
    original, first = next(runs)
    assert events == ["first", "now"]
    assert original.steps[1].step.discharge_kw > 0
    assert first.step.after_kwh == 14.5
    _, second = next(runs)
    assert events == ["first", "now", "second", "later"]
    assert second.step.action == "Ожидание"
    assert second.step.before_kwh == second.step.after_kwh == 14.5


def test_example_matches_hand_calculation():
    rows = battery_example()
    assert rows.charge_kw.iloc[:4].tolist() == pytest.approx([20, 20, 10, 50 / 0.81 - 50])
    assert rows.discharge_kw.iloc[4:6].tolist() == [20, 30]
    assert rows.grid_kw.max() == 235 and rows.uncovered_kw.max() == 15
    assert rows.after_kwh.iloc[-1] == 10
    assert rows.loss_kwh.sum() == pytest.approx(12.5 / 0.81 - 12.5)


def test_long_balance_and_exclusive_actions():
    config = read_scenario()
    assert config["allow_export"]
    params = config["battery"].copy()
    params.pop("name")
    soc = params.pop("soc_initial_percent")
    b = Battery(**params)
    energy = initial = b.initial_energy(soc)
    rng = Random(42)
    n = 10_000
    forecasts = ([rng.uniform(-500, 1800) for _ in range(16)] for _ in range(n))
    actual = (rng.uniform(-500, 1800) for _ in range(n))
    transfers, losses, actions = [], [], set()
    for schedule, result in rolling_steps(b, initial, config["grid_import_target_kw"], forecasts, actual):
        s = result.step
        assert s.before_kwh == energy
        assert b.min_kwh <= s.after_kwh <= b.max_kwh
        assert 0 <= s.charge_kw <= b.max_charge_kw
        assert 0 <= s.discharge_kw <= b.max_discharge_kw
        assert s.charge_kw * s.discharge_kw == 0 and s.loss_kwh >= 0
        assert result.grid_kw == result.actual_load_kw + s.charge_kw - s.discharge_kw
        assert s.after_kwh == pytest.approx(
            energy + (s.charge_kw * b.charge_efficiency - s.discharge_kw / b.discharge_efficiency) / 4,
            rel=0, abs=1e-9,
        )
        assert all(row.step.charge_kw * row.step.discharge_kw == 0 for row in schedule.steps)
        energy = s.after_kwh
        transfers.append((result.grid_kw - result.actual_load_kw) / 4)
        losses.append(s.loss_kwh)
        actions.add(s.action)
    assert len(losses) == n and actions == {"Заряд", "Разряд", "Ожидание"}
    residual = initial + fsum(transfers) - fsum(losses) - energy
    print(f"Balance residual for {n} steps: {residual:.12g} kWh")
    assert abs(residual) < 1e-8


@pytest.mark.parametrize("params", [
    {"charge_kw": 5, "discharge_kw": 1}, {"discharge_kw": -1}, {"charge_kw": float("nan")},
])
def test_reject_bad_commands(params):
    with pytest.raises(ValueError):
        battery_step(CELL, 20, **params)


@pytest.mark.parametrize("bad", [[200] * 15, [200] * 17, window(float("nan")), window(float("inf"))])
def test_reject_incomplete_or_invalid_forecast(bad):
    with pytest.raises(ValueError):
        plan(CELL, 20, bad, 220)


def test_invalid_state_and_inconsistent_series():
    for value in (9, 91, float("nan")):
        with pytest.raises(ValueError):
            CELL.initial_energy(value)
        with pytest.raises(ValueError):
            battery_step(CELL, value)
    for change in (dict(capacity_kwh=0), dict(soc_max_percent=10), dict(max_charge_kw=-1),
                   dict(discharge_efficiency=0), dict(charge_efficiency=1.1)):
        with pytest.raises(ValueError):
            replace(CELL, **change)
    with pytest.raises(ValueError):
        list(rolling_steps(CELL, 10, 220, [window()], []))
    with pytest.raises(ValueError):
        list(rolling_steps(CELL, 10, 220, [], [250]))
