import numpy as np
import pandas as pd
import pytest

from src.data import STEP, prepare_load, read_scenario
from src.features import HORIZON, LOAD_LAGS, SPLITS, TARGET_COLUMNS, WEEK, FeatureBuilder, split_origins
from src.forecast import mean_absolute_errors, weekly_forecast


ORIGIN = pd.Timestamp("2024-09-01T00:00:00Z")
ORIGINS = pd.DatetimeIndex([ORIGIN], name="origin_utc")


@pytest.fixture
def raw_load():
    times = pd.date_range("2024-08-24", "2024-09-01 06:30", freq=STEP, tz="UTC")
    return pd.DataFrame({
        "timestamp": times,
        "load": (np.arange(len(times), dtype=float) - 25) * 1000,
        "available_at": times,
    })


def test_empty_history_before_first_measurement_is_warmup(raw_load):
    builder = FeatureBuilder(prepare_load(raw_load).iloc[:0])
    for inputs in (builder.features(ORIGINS), weekly_forecast(builder, ORIGINS)):
        assert not inputs.ready.iloc[0]
        assert inputs.issues.iloc[0].eq("warmup").all()


def test_lags_targets_and_weekly_values_use_exact_interval_starts(raw_load):
    builder = FeatureBuilder(prepare_load(raw_load))
    historical_kw = raw_load.set_index("timestamp")["load"] / 1000
    target_times = pd.date_range(ORIGIN, periods=16, freq=STEP)

    features = builder.features(ORIGINS.tz_convert("Europe/Amsterdam"))
    assert features.ready.loc[ORIGIN]
    assert features.values.columns.tolist() == [*LOAD_LAGS, "hour_utc", "weekday_utc"]
    assert features.values.loc[ORIGIN].tolist() == [
        *historical_kw.loc[ORIGIN - pd.TimedeltaIndex(list(LOAD_LAGS.values()))], 0.0, 6,
    ]
    assert builder.targets(ORIGINS).loc[ORIGIN].tolist() == historical_kw.loc[target_times].tolist()
    assert weekly_forecast(builder, ORIGINS).values.loc[ORIGIN].tolist() == historical_kw.loc[target_times - WEEK].tolist()
    assert builder.features(ORIGINS + STEP).values["hour_utc"].iloc[0] == 0.25


def test_future_values_and_late_publication_cannot_leak_into_inputs(raw_load):
    original = FeatureBuilder(prepare_load(raw_load))
    modified = raw_load.copy()
    modified.loc[modified["timestamp"] >= ORIGIN, "load"] += 10_000_000
    changed_future = FeatureBuilder(prepare_load(modified))

    pd.testing.assert_frame_equal(original.features(ORIGINS).values, changed_future.features(ORIGINS).values)
    pd.testing.assert_frame_equal(weekly_forecast(original, ORIGINS).values, weekly_forecast(changed_future, ORIGINS).values)
    np.testing.assert_array_equal(changed_future.targets(ORIGINS) - original.targets(ORIGINS), np.full((1, 16), 10_000))

    shared_source = modified["timestamp"] == ORIGIN - WEEK
    modified.loc[shared_source, "available_at"] = ORIGIN
    exactly_on_time = FeatureBuilder(prepare_load(modified))
    assert exactly_on_time.features(ORIGINS).ready.loc[ORIGIN]
    assert weekly_forecast(exactly_on_time, ORIGINS).ready.loc[ORIGIN]

    modified.loc[shared_source, "available_at"] = ORIGIN + pd.Timedelta(seconds=1)
    late = FeatureBuilder(prepare_load(modified))
    inputs = late.features(ORIGINS)
    weekly = weekly_forecast(late, ORIGINS)
    assert not inputs.ready.loc[ORIGIN]
    assert inputs.issues.loc[ORIGIN, "load_lag_168h_kw"] == "pending_publication"
    pd.testing.assert_frame_equal(
        inputs.values.drop(columns="load_lag_168h_kw"),
        original.features(ORIGINS).values.drop(columns="load_lag_168h_kw"),
    )
    assert pd.isna(inputs.values.loc[ORIGIN, "load_lag_168h_kw"])
    assert not weekly.ready.loc[ORIGIN]
    assert weekly.issues.loc[ORIGIN, "h01"] == "pending_publication"
    assert weekly.issues.loc[ORIGIN, list(TARGET_COLUMNS[1:])].eq("").all()
    assert weekly.values.loc[ORIGIN].isna().all()


@pytest.mark.parametrize("issue", ["missing_timestamp", "missing_load"])
def test_missing_history_blocks_only_the_forecast_that_needs_it(raw_load, issue):
    source = raw_load["timestamp"] == ORIGIN - WEEK + STEP
    if issue == "missing_timestamp":
        raw_load = raw_load.loc[~source]
    else:
        raw_load.loc[source, "load"] = np.nan
    builder = FeatureBuilder(prepare_load(raw_load))

    assert builder.features(ORIGINS).ready.loc[ORIGIN]
    weekly = weekly_forecast(builder, ORIGINS)
    assert not weekly.ready.loc[ORIGIN]
    assert weekly.issues.loc[ORIGIN, "h02"] == issue
    assert weekly.values.loc[ORIGIN].isna().all()


def test_warmup_and_missing_targets_are_handled_separately(raw_load):
    begin = raw_load["timestamp"].iloc[0]
    origins = pd.DatetimeIndex([begin + WEEK - STEP, begin + WEEK])
    raw_load.loc[raw_load["timestamp"] == ORIGIN + STEP, "load"] = np.nan
    builder = FeatureBuilder(prepare_load(raw_load))

    inputs = builder.features(origins)
    assert inputs.ready.tolist() == [False, True]
    assert inputs.issues.iloc[0]["load_lag_168h_kw"] == "warmup"
    assert weekly_forecast(builder, origins).ready.tolist() == [False, True]
    assert builder.features(ORIGINS).ready.loc[ORIGIN]
    assert weekly_forecast(builder, ORIGINS).ready.loc[ORIGIN]
    assert pd.isna(builder.targets(ORIGINS).loc[ORIGIN, "h02"])
    after_gap = builder.features(ORIGINS + 2 * STEP)
    assert after_gap.issues.iloc[0]["load_lag_015m_kw"] == "missing_load"
    features, targets = builder.examples("validation")
    assert features.index.equals(targets.index)
    assert features.index.tolist() == [ORIGIN + 10 * STEP, ORIGIN + 11 * STEP]


def test_splits_keep_all_targets_inside_each_period():
    scenario = read_scenario()
    assert SPLITS["train"] == (
        pd.Timestamp(scenario["calibration_start_utc"]), pd.Timestamp(scenario["calibration_end_exclusive_utc"]),
    )
    assert SPLITS["validation"] == (ORIGIN, pd.Timestamp("2024-11-01T00:00:00Z"))
    assert SPLITS["test"] == (SPLITS["validation"][1], pd.Timestamp("2025-01-01T00:00:00Z"))
    for split, (start, end) in SPLITS.items():
        origins = split_origins(split)
        assert origins[0] == start
        assert origins[-1] + HORIZON == end


def test_mae_uses_complete_origins_and_counts_forecast_horizon_pairs():
    predicted = pd.DataFrame({"h01": [4.0, 9.0], "h02": [5.0, 50.0]})
    actual = pd.DataFrame({"h01": [1.0, np.nan], "h02": [4.0, 5.0]})
    assert mean_absolute_errors(predicted, actual) == {
        "scored_origins": 1,
        "scored_pairs": 2,
        "mae_kw": 2.0,
        "mae_by_horizon_kw": {"h01": 3.0, "h02": 1.0},
    }
