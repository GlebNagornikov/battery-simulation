from pathlib import Path

import pandas as pd
from pandas.testing import assert_frame_equal
from streamlit.testing.v1 import AppTest


def test_start_page_renders(tmp_path, monkeypatch):
    from src import storage
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "smoke.sqlite3")
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    page = AppTest.from_file(str(app_path), default_timeout=30).run()

    assert len(page.exception) == 0
    assert page.title[0].value == "Управление накопителем"
    assert page.button[0].label == "Рассчитать и сохранить"
    assert not storage.Storage(storage.DB_PATH).list_runs()


def test_parquet_round_trip(tmp_path):
    file_path = tmp_path / "load.parquet"
    expected = pd.DataFrame({"load": [1000, 2000]})

    expected.to_parquet(file_path, engine="pyarrow", index=False)
    result = pd.read_parquet(file_path, engine="pyarrow")

    assert_frame_equal(result, expected)
