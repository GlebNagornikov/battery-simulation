"""Fast contract tests plus independent checks of the real report when installed."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src import final
from src.data import STEP
from src.final import ROOT, SEG, TIME
from src.final_ui import mae_chart
from src.labels import BEFORE, AFTER


def test_segments_and_missing_starts():
    t = pd.date_range("2024-11-01", periods=8, freq=STEP, tz="UTC")
    spans = final.segments(pd.Series([False, True, True, False, False, True, False, True], index=t))
    assert [list(s) for s in spans] == [list(t[1:3]), [t[5]], [t[7]]]
    with pytest.raises(ValueError):
        final.segments(pd.Series(False, index=t))
    with pytest.raises(ValueError):
        final.segments(pd.Series(True, index=t.delete(3)))


def test_reject_changed_weights_before_loading(tmp_path):
    (tmp_path / "mlp.joblib").write_bytes(b"different")
    with pytest.raises(ValueError, match="зафиксированной"):
        final.checked_model(tmp_path)


def page():
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1]/"app.py"), default_timeout=30)
    app.query_params["report"] = "final"
    return app.run()


def test_missing_report_is_explained(monkeypatch, tmp_path):
    monkeypatch.setattr("src.final_ui.ROOT", tmp_path)
    app = page()
    assert not app.exception and "cli.py final" in app.info[0].value


installed = pytest.mark.skipif(not (ROOT / "protocol.json").exists(), reason="Локальный отчёт не установлен")


def read(key):
    return pd.read_csv(ROOT / (key+".csv"), sep=";", decimal=",")


@installed
def test_report_ui():
    app = page()
    assert not app.exception and not app.error
    assert "1 723,33 кВт" in " ".join(m.value for m in app.markdown)
    for mode in ("Проигрыш MLP", "Ошибки прогноза", "Все итоги"):
        app.radio[0].set_value(mode).run()
        assert not app.exception and not app.error
        if mode == "Проигрыш MLP":
            assert len(app.dataframe[0].value) == 192
        if mode == "Все итоги":
            assert len(app.dataframe[0].value) == 6


@installed
def test_final_columns_have_contextual_help():
    app = page()
    for mode in ("День максимума", "Проигрыш MLP", "Все итоги"):
        app.radio[0].set_value(mode).run()
        table = app.dataframe[0]
        config = json.loads(table.proto.columns)
        assert all(config[k]["help"].strip() for k in table.value)
        if mode == "Все итоги":
            assert "отрезка" in config[TIME]["help"]
            assert "максимум" in config["Время пика, UTC"]["help"]
        else:
            assert "15-минутного интервала" in config[TIME]["help"]


@installed
def test_error_view_uses_all_origins_and_interactive_lines():
    app = page()
    app.radio[0].set_value("Ошибки прогноза").run()
    text = " ".join(m.value for m in app.markdown)
    for phrase in ("01.11.2024 00:00", "02.11.2024 20:30", "03.11.2024 01:00", "31.12.2024 20:15",
                   "178 прогнозов", "5 645 прогнозов", "181,83 кВт", "119,00 кВт", "225–240 минут"):
        assert phrase in text
    assert len(app.get("vega_lite_chart")) == 1 and not app.get("imgs")
    app.checkbox[0].uncheck().run()
    assert len(app.get("vega_lite_chart")) == 1
    app.checkbox[1].uncheck().run()
    assert not app.get("vega_lite_chart") and not app.exception
    app.checkbox[0].check().run()
    assert len(app.get("vega_lite_chart")) == 1


@installed
def test_chart_points_match_full_period_scores():
    chart = mae_chart(read("horizons"), ["Недельный", "MLP"]).to_dict()
    assert chart["height"] == 265
    points = chart["data"]["values"]
    assert [p["step"] for p in points] == list(range(1, 17))
    assert points[0]["window"] == "0–15 мин" and points[-1]["window"] == "225–240 мин"
    scores = json.loads((ROOT / "scores.json").read_text(encoding="utf-8"))["scores"]
    for key, name in final.METHODS.items():
        expected = scores[key]["mae_by_horizon_kw"]
        np.testing.assert_allclose([p[name] for p in points], list(expected.values()))


@installed
def test_validate_export_from_intervals():
    meta = json.loads((ROOT / "protocol.json").read_text(encoding="utf8"))
    for key, value in meta["sha256"].items():
        assert final.digest(ROOT/key) == value
    c, s, j, p, h = map(read, ("coverage", "summary", "journal", "power", "horizons"))
    assert len(c) == 5841 and c.common.sum() == 5823 and len(j) == 2*5823
    assert (c.common == (c.weekly & c.mlp & c.targets_complete)).all()
    assert pd.to_datetime(c.loc[c.common, "origin_utc"]).tolist() == pd.to_datetime(p[TIME]).tolist()
    plans = pd.read_csv(ROOT/"plans.csv", usecols=["segment", "origin_utc", "method", "horizon", "target_utc",
                        "actual_kw", "forecast_kw", "abs_error_kw", "charge_kw", "discharge_kw"])
    assert len(plans) == len(j)*16
    assert not plans.duplicated(["origin_utc", "method", "horizon"]).any()
    assert ((pd.to_datetime(plans.target_utc) - pd.to_datetime(plans.origin_utc)) == (plans.horizon-1)*STEP).all()
    assert plans.groupby("target_utc").actual_kw.nunique().max() == 1
    close = np.testing.assert_allclose
    close(plans.abs_error_kw, abs(plans.actual_kw-plans.forecast_kw), atol=1e-9, rtol=0)
    for key, label in final.METHODS.items():
        q = plans[plans.method == key]
        assert len(q) == 93168
        close(q.abs_error_kw.mean(), meta["results"]["scores"][key]["mae_kw"])
        close(q.groupby("horizon").abs_error_kw.mean(), h[h[SEG]=="Все"][label+", кВт"])
        for num in (1, 2):
            step = j[(j[SEG]==num) & (j["Метод прогноза"]==label)]
            grid = p[p[SEG]==num]
            row = s[(s[SEG]==num) & (s["Режим"]==label)].iloc[0]
            a = q[q.segment==num]
            first = a[a.horizon==1]
            assert pd.to_datetime(step[TIME], utc=True).tolist() == pd.to_datetime(grid[TIME]).tolist()
            assert pd.to_datetime(first.origin_utc).tolist() == pd.to_datetime(grid[TIME]).tolist()
            assert (pd.to_datetime(grid[TIME]).diff().dropna()==STEP).all()
            close(grid["Без батареи"], first.actual_kw)
            close(step["Нагрузка, кВт"], first.actual_kw)
            close(step["Прогноз, кВт"], first.forecast_kw)
            pc, pd_out = step["Заряд, кВт"].to_numpy(), step["Разряд, кВт"].to_numpy()
            close(pc, first.charge_kw)
            close(pd_out, first.discharge_kw)
            assert np.all(pc*pd_out == 0) and max(pc.max(), pd_out.max()) <= 250
            close(grid[label], grid["Без батареи"] + pc - pd_out, atol=1e-9)
            close(grid[label], step["Мощность сети в симуляции, кВт"], atol=1e-9)
            close(step[BEFORE], np.r_[500., step[AFTER].to_numpy()[:-1]])
            close(step[AFTER], step[BEFORE] + .25*(.922*pc - pd_out/.922))
            assert step[AFTER].between(100,900).all()
            close(row["Конец, %"], step[AFTER].iloc[-1]/10)
            close(row["Конец, кВт·ч"], step[AFTER].iloc[-1])
            close(row["Заряд из сети, кВт·ч"], pc.sum()*.25)
            close(row["Отдано, кВт·ч"], pd_out.sum()*.25)
            close(row["Потери, кВт·ч"], 500 + .25*(pc.sum()-pd_out.sum()) - step[AFTER].iloc[-1])
            close(row["MAE, кВт"], a.abs_error_kw.mean())
            before, after = grid["Без батареи"].max(), grid[label].max()
            close(row["Пик, кВт"], after)
            close(row["Снижение, кВт"], before-after)
            close(row["Снижение, %"], 100*(before-after)/before)
            close(row["Обратный поток, кВт·ч"], -grid[label].clip(upper=0).sum()*.25)
