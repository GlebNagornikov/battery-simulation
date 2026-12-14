"""Quarter-hour battery model. Power is measured on the grid side."""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import fsum, isfinite
from numbers import Real

from src.data import STEP
from src.features import TARGET_OFFSETS


HOURS = STEP.total_seconds() / 3600
N_STEPS = len(TARGET_OFFSETS)
EPS = 1e-10  # Suppress round-off at the energy and power boundaries.


def _check_numbers(*values: float) -> None:
    if any(isinstance(v, bool) or not isinstance(v, Real) or not isfinite(v) for v in values):
        raise ValueError("Нужны конечные числовые значения без пропусков.")


@dataclass(frozen=True)
class Battery:
    capacity_kwh: float
    max_charge_kw: float
    max_discharge_kw: float
    soc_min_percent: float
    soc_max_percent: float
    charge_efficiency: float
    discharge_efficiency: float

    def __post_init__(self):
        _check_numbers(*vars(self).values())
        if min(self.capacity_kwh, self.max_charge_kw, self.max_discharge_kw) <= 0:
            raise ValueError("Ёмкость и пределы мощности должны быть положительными.")
        if not 0 <= self.soc_min_percent < self.soc_max_percent <= 100:
            raise ValueError("Нужны упорядоченные границы заряда от 0 до 100 %.")
        if not (0 < self.charge_efficiency <= 1 and 0 < self.discharge_efficiency <= 1):
            raise ValueError("КПД должен быть больше нуля и не больше единицы.")

    @property
    def min_kwh(self) -> float:
        return self.capacity_kwh * self.soc_min_percent / 100

    @property
    def max_kwh(self) -> float:
        return self.capacity_kwh * self.soc_max_percent / 100

    def initial_energy(self, soc_percent: float) -> float:
        _check_numbers(soc_percent)
        if not self.soc_min_percent <= soc_percent <= self.soc_max_percent:
            raise ValueError("Начальный заряд вне заданных границ.")
        return self.capacity_kwh * soc_percent / 100


@dataclass(frozen=True)
class Step:
    before_kwh: float
    charge_kw: float
    discharge_kw: float
    after_kwh: float
    soc_percent: float
    loss_kwh: float

    @property
    def action(self) -> str:
        if self.charge_kw:
            return "Заряд"
        return "Разряд" if self.discharge_kw else "Ожидание"

    def grid_kw(self, load_kw: float) -> float:
        _check_numbers(load_kw)
        return load_kw + self.charge_kw - self.discharge_kw


def battery_step(
    battery: Battery, energy_kwh: float, *, charge_kw: float = 0, discharge_kw: float = 0,
) -> Step:
    """Limit a request independently of any forecast, preserving the direction of flow."""
    _check_numbers(energy_kwh, charge_kw, discharge_kw)
    if not battery.min_kwh <= energy_kwh <= battery.max_kwh:
        raise ValueError("Запас энергии вне заданных границ.")
    if min(charge_kw, discharge_kw) < 0 or (charge_kw and discharge_kw):
        raise ValueError("Мощности неотрицательны. Одновременный заряд и разряд запрещён.")
    eta_c, eta_d = battery.charge_efficiency, battery.discharge_efficiency
    charge = min(charge_kw, battery.max_charge_kw, (battery.max_kwh - energy_kwh) / (HOURS * eta_c))
    discharge = min(discharge_kw, battery.max_discharge_kw, (energy_kwh - battery.min_kwh) * eta_d / HOURS)
    stored = charge * HOURS * eta_c
    drawn = discharge * HOURS / eta_d
    after = energy_kwh + stored - drawn
    if discharge and after <= battery.min_kwh + EPS:
        after = battery.min_kwh
    if charge and after >= battery.max_kwh - EPS:
        after = battery.max_kwh
    loss = (charge * HOURS - stored) + (drawn - discharge * HOURS)
    return Step(energy_kwh, charge, discharge, after, 100 * after / battery.capacity_kwh, loss)


@dataclass(frozen=True)
class PlannedStep:
    forecast_kw: float
    future_need_kwh: float  # Internal withdrawal for peaks strictly after this interval.
    step: Step
    expected_grid_kw: float
    uncovered_kw: float
    reason: str


@dataclass(frozen=True)
class Plan:
    limit_kw: float
    steps: tuple[PlannedStep, ...]

    @property
    def max_uncovered_kw(self) -> float:
        return max(row.uncovered_kw for row in self.steps)


def plan(battery: Battery, energy_kwh: float, forecast_kw: Iterable[float], limit_kw: float) -> Plan:
    """Plan from 16 predictions in kW without any measured targets."""
    forecast = tuple(forecast_kw)
    if len(forecast) != N_STEPS:
        raise ValueError(f"Нужно {N_STEPS} прогнозных значений.")
    _check_numbers(energy_kwh, limit_kw, *forecast)
    if limit_kw < 0:
        raise ValueError("Целевой предел импорта не может быть отрицательным.")
    excess = [max(0.0, p - limit_kw) for p in forecast]
    needs = [min(p, battery.max_discharge_kw) * HOURS / battery.discharge_efficiency for p in excess]
    rows = []
    for i, power in enumerate(forecast):
        future = fsum(needs[i + 1:])
        deficit = future - (energy_kwh - battery.min_kwh)
        if excess[i] > 0:
            step = battery_step(battery, energy_kwh, discharge_kw=excess[i])
            limits = []
            if excess[i] > battery.max_discharge_kw + EPS:
                limits.append("предел мощности разряда")
            if step.discharge_kw + EPS < min(excess[i], battery.max_discharge_kw):
                limits.append("недостаток энергии сверх минимума")
            reason = "Прогноз выше целевого предела импорта. " + (
                "Ограничения включают " + " и ".join(limits) + "." if limits else "Запаса и мощности достаточно."
            )
        elif power < limit_kw and deficit > EPS:
            request = min(limit_kw - power, deficit / (HOURS * battery.charge_efficiency))
            step = battery_step(battery, energy_kwh, charge_kw=request)
            reason = ("Для будущих пиков нужно пополнить запас." if step.charge_kw
                      else "Достигнута верхняя граница запаса.")
        else:
            step = battery_step(battery, energy_kwh)
            if not future:
                reason = "До конца прогноза нет превышений."
            elif deficit <= EPS:
                reason = "Запаса достаточно для будущих разрядов."
            else:
                reason = "Для заряда нет свободной мощности до целевого предела импорта."
        grid = step.grid_kw(power)
        uncovered = grid - limit_kw if grid > limit_kw + EPS else 0.0
        rows.append(PlannedStep(power, future, step, grid, uncovered, reason))
        energy_kwh = step.after_kwh
    return Plan(limit_kw, tuple(rows))


@dataclass(frozen=True)
class Execution:
    step: Step
    actual_load_kw: float
    grid_kw: float
    export_kwh: float
    above_limit_kw: float


def execute_first(schedule: Plan, actual_load_kw: float) -> Execution:
    """Evaluate the frozen first action. Reverse flow is allowed and counted separately."""
    step = schedule.steps[0].step
    grid = step.grid_kw(actual_load_kw)
    return Execution(step, actual_load_kw, grid, max(0.0, -grid) * HOURS, max(0.0, grid - schedule.limit_kw))


def rolling_steps(
    battery: Battery, energy_kwh: float, limit_kw: float,
    forecasts: Iterable[Iterable[float]], actual_kw: Iterable[float],
) -> Iterator[tuple[Plan, Execution]]:
    """One new forecast per consecutive quarter hour, with no state resets."""
    measurements = iter(actual_kw)
    for forecast in forecasts:
        schedule = plan(battery, energy_kwh, forecast, limit_kw)
        try:
            actual = next(measurements)
        except StopIteration:
            raise ValueError("Для шага нет измерения нагрузки.") from None
        result = execute_first(schedule, actual)
        energy_kwh = result.step.after_kwh
        yield schedule, result
    missing = object()
    if next(measurements, missing) is not missing:
        raise ValueError("Для измерения нет прогноза.")
