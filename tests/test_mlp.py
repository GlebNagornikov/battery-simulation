import json

import numpy as np
import pandas as pd
import pytest

from src import features
from src.battery import Battery, execute_first, plan
from src.data import STEP, prepare_load
from src.features import TARGET_COLUMNS, TRAIN_END, WEEK, FeatureBuilder
from src.forecast import (
    ATOL_KW, FEATURE_ORDER, SEED, WIDTHS, load_model, mlp_forecast, save_model, train_mlp, weekly_forecast,
)


@pytest.fixture(scope="module")
def sample():
    # Weekly recurrence is perfect in validation. The best MLP must still be saved.
    times = pd.date_range("2024-08-22", "2024-09-01 12:00", freq=STEP, tz="UTC")
    i = np.arange(len(times))
    loads = 500 + 0.1 * i + 100 * np.sin(i / 15)
    val = times >= TRAIN_END
    loads[val] = loads[times.get_indexer(times[val] - WEEK)]
    return prepare_load(pd.DataFrame({
        "timestamp": times, "load": loads * 1000, "available_at": times,
    }))


@pytest.fixture(scope="module")
def fitted(sample):
    return train_mlp(sample)


def test_train_only_scaling_and_fair_selection(sample, fitted):
    model, report = fitted
    builder = FeatureBuilder(sample)
    train_x, train_y = builder.examples("train")
    val_x, val_y = builder.examples("validation")
    for scaler, train in ((model.inputs, train_x), (model.targets, train_y)):
        np.testing.assert_allclose(scaler.mean_, train.mean())
        np.testing.assert_allclose(scaler.scale_, train.std(ddof=0))
        assert scaler.n_samples_seen_ == len(train)
    assert tuple(report["feature_order"]) == FEATURE_ORDER
    assert report["target_unit"] == "kW"
    assert report["target_start_minutes"] == list(range(0, 240, 15))
    assert report["weekly"]["mae_kw"] == 0
    assert [row["width"] for row in report["candidates"]] == list(WIDTHS)
    for row in [report["weekly"], *report["candidates"]]:
        assert row["scored_pairs"] == val_y.size
        assert list(row["mae_by_horizon_kw"]) == list(TARGET_COLUMNS)
    winner = min(report["candidates"], key=lambda r: r["mae_kw"])
    assert model.network.hidden_layer_sizes == (winner["width"],)
    assert model.network.random_state == SEED
    assert winner["mae_kw"] > 0
    errors = (model.predict_kw(val_x) - val_y).abs()
    assert errors.to_numpy().mean() == pytest.approx(winner["mae_kw"])
    assert errors.mean().to_dict() == pytest.approx(winner["mae_by_horizon_kw"])
    with pytest.raises(ValueError, match="порядок"):
        model.predict_kw(val_x.iloc[:, ::-1])


def test_future_unchanged_and_late_measurement_skips_only_affected_forecast(sample, fitted):
    model, _ = fitted
    origins = pd.DatetimeIndex([TRAIN_END, TRAIN_END + 9 * STEP])
    expected = mlp_forecast(FeatureBuilder(sample), origins, model)
    changed = sample.copy()
    changed.loc[changed["timestamp"] >= TRAIN_END, "load_kw"] += 9000
    first = mlp_forecast(FeatureBuilder(changed), origins[:1], model)
    np.testing.assert_allclose(first.values, expected.values.iloc[:1], atol=ATOL_KW, rtol=0)
    changed.loc[changed["timestamp"] == TRAIN_END - STEP, "usable_at"] = TRAIN_END + STEP
    late = mlp_forecast(FeatureBuilder(changed), origins, model)
    assert late.ready.tolist() == [False, True]
    assert late.issues.iloc[0, 0] == "pending_publication"
    assert late.values.iloc[0].isna().all()
    assert late.values.iloc[1].notna().all()


def test_weekly_missing_source_does_not_block_mlp(sample, fitted):
    model, _ = fitted
    changed = sample.copy()
    changed.loc[changed["timestamp"] == TRAIN_END - WEEK + STEP, "load_kw"] = np.nan
    builder = FeatureBuilder(changed)
    origins = pd.DatetimeIndex([TRAIN_END])
    assert mlp_forecast(builder, origins, model).ready.all()
    _, report = train_mlp(changed)
    val_x, _ = builder.examples("validation")
    assert report["weekly"]["scored_origins"] == len(val_x) - 1
    assert all(c["scored_origins"] == len(val_x) - 1 for c in report["candidates"])


def test_same_planner_ignores_future_measurements_for_both_methods(sample, fitted, monkeypatch):
    model, _ = fitted
    origins = pd.DatetimeIndex([TRAIN_END])
    battery = Battery(100, 30, 30, 10, 90, 0.9, 0.9)

    def forbid_targets(*args):
        pytest.fail("Планирование запросило будущие измерения")

    monkeypatch.setattr(FeatureBuilder, "targets", forbid_targets)

    def decisions(data):
        builder = FeatureBuilder(data)
        forecasts = weekly_forecast(builder, origins), mlp_forecast(builder, origins, model)
        return [plan(battery, 50, f.values.iloc[0], 300) for f in forecasts]

    before = decisions(sample)
    changed = sample.copy()
    changed.loc[changed.timestamp >= TRAIN_END, "load_kw"] += 9000
    assert decisions(changed) == decisions(sample.loc[sample.timestamp < TRAIN_END]) == before
    for schedule in before:
        original = execute_first(schedule, 500)
        high = execute_first(schedule, 9500)
        assert original.step.discharge_kw == high.step.discharge_kw == 30
        assert high.grid_kw - original.grid_kw == 9000


def test_reload_and_detect_bad_files(tmp_path, fitted, sample):
    model, report = fitted
    with pytest.raises(ValueError, match="Нет модели"):
        load_model(tmp_path)
    save_model(model, report.copy(), tmp_path)
    restored, metadata = load_model(tmp_path)
    example = metadata["reference"]
    origins = pd.DatetimeIndex([example["origin_utc"]])
    actual = mlp_forecast(FeatureBuilder(sample), origins, restored)
    np.testing.assert_allclose(actual.values.iloc[0], example["forecast_kw"], atol=ATOL_KW, rtol=0)
    path = tmp_path / "mlp.joblib"
    path.write_bytes(path.read_bytes()[:50])
    with pytest.raises(ValueError, match="сумма"):
        load_model(tmp_path)
    metadata["versions"]["scikit-learn"] = "0.0"
    (tmp_path / "manifest.json").write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="Несовместимая версия"):
        load_model(tmp_path)


def test_training_ignores_test_period(monkeypatch, sample, fitted):
    original = features.split_origins

    def guard(split):
        assert split in {"train", "validation"}
        return original(split)

    monkeypatch.setattr(features, "split_origins", guard)
    extra = sample.iloc[:10].copy()
    extra["timestamp"] = pd.date_range(features.VALIDATION_END, periods=len(extra), freq=STEP)
    extra["load_kw"] = 1e6
    _, rerun = train_mlp(pd.concat([sample, extra], ignore_index=True))
    assert rerun["selected_width"] == fitted[1]["selected_width"]
    np.testing.assert_allclose(
        rerun["reference"]["forecast_kw"], fitted[1]["reference"]["forecast_kw"], atol=ATOL_KW, rtol=0,
    )
