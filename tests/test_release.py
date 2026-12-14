"""Exercise the shipped data and model offline, using a new, disposable registry."""
import io
import socket
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from src import storage

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "BUILD.json").exists(), reason="Требуется распакованный выпуск")
def test_offline_release(tmp_path, monkeypatch):
    external = []

    def local_only(method):
        def checked(sock, address):
            if address[0] not in ("127.0.0.1", "::1", "localhost"):
                external.append(address)
                raise AssertionError("Попытка внешнего соединения")
            return method(sock, address)
        return checked

    for name in ("connect", "connect_ex"):
        monkeypatch.setattr(socket.socket, name, local_only(getattr(socket.socket, name)))
    monkeypatch.setattr(storage, "DB_PATH", tmp_path / "release.sqlite3")
    exports = {}
    download = st.download_button

    def capture(label, data, file_name, **kwargs):
        exports[file_name] = data
        return download(label, data, file_name, **kwargs)

    monkeypatch.setattr(st, "download_button", capture)

    def open_app():
        return AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()

    app = open_app()
    app.segmented_control[0].set_value("Накопители").run()
    app.radio[0].set_value("Создать карточку").run()
    app.text_input[0].set_value("Защита")
    app.button[0].click().run()
    assert app.sidebar.selectbox[0].value == 2
    app.segmented_control[0].set_value("Прогноз и план").run()
    for soc, expected in [(50., "«Ожидание»"), (10., "7,74 кВт")]:
        app.number_input[0].set_value(soc)
        app.button[0].click().run()
        assert not app.exception and not app.error
        message = " ".join(x.value for x in [*app.info, *app.warning])
        assert "1 323,51 кВт" in message and "18:00" in message and expected in message
        assert len(app.dataframe[-1].value) == 16
    assert round(app.dataframe[-1].value.iloc[0]["Мощность батареи, кВт"], 2) == 7.74
    app.segmented_control[0].set_value("Архивное сравнение").run()
    app.toggle[0].set_value(True).run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert len(app.get("vega_lite_chart")) >= 2
    summary = next(d.value for d in app.dataframe if "Пик, кВт" in d.value)
    assert summary["Пик, кВт"].round(2).tolist() == [1096.67, 1020., 953.51]
    journal = next(d.value for d in app.dataframe if "Команда" in d.value)
    assert len(journal) == 32
    for kind, frame in [("summary", summary), ("journal", journal)]:
        data = exports[f"run-3-{kind}.csv"]
        assert data.startswith(b"\xef\xbb\xbf")
        parsed = pd.read_csv(io.BytesIO(data), sep=";", decimal=",")
        pd.testing.assert_frame_equal(parsed.fillna(""), frame.reset_index(drop=True).fillna(""),
                                      check_dtype=False, atol=1e-9, rtol=0)
    app.radio[0].set_value("MLP").run()
    assert len(pd.read_csv(io.BytesIO(exports["run-3-journal.csv"]), sep=";")) == 16
    app = open_app()
    app.segmented_control[0].set_value("История").run()
    next(b for b in app.button if "сверить" in b.label).click().run()
    assert any("совпали" in m.value for m in app.success)
    db = storage.Storage(storage.DB_PATH)
    assert len(db.list_runs()) == 3 and db.get_run(3)[0].card.name == "Защита"
    app.segmented_control[0].set_value("Итоговый тест").run()
    assert not app.exception and not app.error
    assert any("1 723,33 кВт" in m.value for m in app.markdown)
    assert not external
