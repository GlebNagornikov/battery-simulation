import hashlib
import io

import pandas as pd
import pytest

from src import data


@pytest.fixture
def raw_load():
    times = pd.date_range("2024-01-01", periods=3, freq=data.STEP, tz="UTC")
    return pd.DataFrame({
        "timestamp": times,
        "load": [790_000.0, -300_000.0, float("nan")],
        "available_at": [times[0], times[1] + pd.Timedelta(minutes=25), times[2]],
    })


def test_prepare_load_preserves_sign_and_respects_completion_and_publication(raw_load):
    load = data.prepare_load(raw_load)

    assert load["load_kw"].iloc[:2].tolist() == [790.0, -300.0]
    assert pd.isna(load["load_kw"].iloc[2])
    pd.testing.assert_series_equal(load["available_at"], raw_load["available_at"])
    assert load["usable_at"].iloc[0] == pd.Timestamp("2024-01-01T00:15:00Z")
    assert load["usable_at"].iloc[1] == pd.Timestamp("2024-01-01T00:40:00Z")
    assert load["usable_at"].le(pd.Timestamp("2024-01-01T00:30:00Z")).tolist() == [True, False, False]


@pytest.mark.parametrize(
    ("column", "transform", "message"),
    [
        ("timestamp", lambda values: values.dt.tz_localize(None), "UTC"),
        ("available_at", lambda values: values.dt.tz_convert("Europe/Amsterdam"), "UTC"),
        ("timestamp", lambda values: values + pd.Timedelta(minutes=1), "15-минутной"),
        ("timestamp", lambda values: values.iloc[0], "без дублей"),
        ("available_at", lambda values: values - data.STEP, "раньше timestamp"),
        ("load", lambda values: float("inf"), "float64"),
    ],
)
def test_prepare_load_rejects_invalid_schema_or_time(raw_load, column, transform, message):
    raw_load[column] = transform(raw_load[column])
    with pytest.raises(ValueError, match=message):
        data.prepare_load(raw_load)


def test_fetch_and_read_use_pinned_url_and_reuse_verified_file(raw_load, tmp_path, monkeypatch):
    buffer = io.BytesIO()
    raw_load.to_parquet(buffer, index=False)
    payload = buffer.getvalue()
    monkeypatch.setattr(data, "DATA_SHA256", hashlib.sha256(payload).hexdigest())
    requested = []

    def open_fixture(url, *, timeout):
        requested.append(url)
        return io.BytesIO(payload)

    monkeypatch.setattr(data, "urlopen", open_fixture)
    destination = tmp_path / "raw" / "OS Edam.parquet"
    assert data.fetch_load_file(destination) == destination
    assert data.fetch_load_file(destination) == destination
    assert requested == [
        f"{data.DATA_REPO}/resolve/{data.DATA_REVISION}/load_measurements/mv_feeder/OS%20Edam.parquet?download=true"
    ]
    assert data.read_load(destination)["load_kw"].iloc[0] == 790.0


def test_fetch_checks_digest_before_replacing_cached_file(tmp_path, monkeypatch):
    original = b"verified fixture"
    monkeypatch.setattr(data, "DATA_SHA256", hashlib.sha256(original).hexdigest())
    valid_source = tmp_path / "valid.parquet"
    valid_source.write_bytes(original)
    destination = data.fetch_load_file(tmp_path / "raw" / "data.parquet", from_file=valid_source)
    damaged_source = tmp_path / "damaged.parquet"
    damaged_source.write_bytes(b"partial download")

    with pytest.raises(ValueError, match="SHA-256"):
        data.fetch_load_file(destination, from_file=damaged_source)

    assert destination.read_bytes() == original
    assert list(destination.parent.iterdir()) == [destination]
