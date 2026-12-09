import pandas as pd

from src.features import TARGET_COLUMNS, TARGET_OFFSETS, WEEK, FeatureBuilder, InputWindows


def weekly_forecast(builder: FeatureBuilder, origins: pd.DatetimeIndex) -> InputWindows:
    """Take each target's value at the same UTC time seven days earlier, as known at t."""
    inputs = builder.available_inputs(origins, TARGET_OFFSETS - WEEK, TARGET_COLUMNS)
    return InputWindows(inputs.values.where(inputs.ready, axis=0), inputs.issues)


def mean_absolute_errors(predicted: pd.DataFrame, actual: pd.DataFrame) -> dict:
    if not predicted.index.equals(actual.index) or not predicted.columns.equals(actual.columns):
        raise ValueError("Для оценки прогноз и факт должны иметь одинаковые моменты и горизонты.")
    errors = (predicted - actual).abs().dropna()
    if errors.empty:
        raise ValueError("Для оценки нет ни одной полной пары прогноз/факт.")
    return {
        "scored_origins": len(errors),
        "scored_pairs": errors.size,
        "mae_kw": float(errors.to_numpy().mean()),
        "mae_by_horizon_kw": errors.mean().to_dict(),
    }
