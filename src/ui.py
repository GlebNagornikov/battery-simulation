"""Shared display controls. No writes to the calculation journal."""

import pandas as pd
import streamlit as st

from src.data import STEP
from src.labels import HINTS
from src.reporting import curves, number

COLORS = {
    "Измерения до прогноза": "gray", "Прогноз нагрузки": "blue", "Сеть с батареей по плану": "green",
    "Без батареи": "gray", "Недельный": "orange", "MLP": "green",
}


def grid(frame, height="auto", *, hints=HINTS):
    counts = {"Прогнозов", "Оценено", "Пропущено при оценке", "№", "Начало интервала через, мин",
              "Сценарий", "Интервалов"}
    config = {}
    for k in frame:
        if pd.api.types.is_numeric_dtype(frame[k]):
            fmt = "%.0f" if k in counts else "%.3f" if k.startswith("КПД") else "%.2f"
            config[k] = st.column_config.NumberColumn(help=hints[k], format=fmt)
        else:
            config[k] = st.column_config.Column(help=hints[k])
    st.caption("Наведите курсор на заголовок столбца, чтобы увидеть пояснение. "
               "Если таблица не помещается, прокрутите её вправо.")
    st.dataframe(frame, hide_index=True, column_config=config, height=height, placeholder="·")
    with st.expander("Что означают столбцы этой таблицы?"):
        for name in frame.columns:
            st.markdown(f"**{name}**. {hints[name]}")


def line_selection(names, key, limit=None):
    st.caption("Снимите отметку, чтобы скрыть линию. Если линии совпали, оставьте одну из них.")
    selected = []
    with st.container(horizontal=True):
        for name in names:
            label = f":{COLORS[name]}[●] {name}"
            if st.checkbox(label, value=True, key=f"{key}-{name}"):
                selected.append(name)
        show_limit = limit is not None and st.checkbox(
            f":red[┄] Целевой предел импорта {limit:g} кВт", value=True, key=f"{key}-limit")
    if not selected:
        st.info("Включите хотя бы одну линию данных над графиком.")
    return selected, show_limit


def chart_controls(frame, key, limit=None):
    selected, show_limit = line_selection(frame, key, limit)
    if selected:
        st.altair_chart(curves(frame[selected], limit=limit, show_limit=show_limit),
                        theme=None, width="stretch", key=key)


def explain_graph(row, history):
    t = row.origin_utc
    first = row.schedule.steps[0].forecast_kw
    if history and history[-1] is not None:
        st.write(f"Последнее измерение за {t - STEP:%H:%M}–{t:%H:%M} составило **{number(history[-1])} кВт**. "
                 f"Первый прогноз на {t:%H:%M}–{t + STEP:%H:%M} равен **{number(first)} кВт**.")
    if row.method == "weekly":
        st.caption(f"Серая линия даёт контекст за два часа до расчёта. Недельный метод берёт нагрузку "
                   f"за те же интервалы семью сутками ранее, начиная с {t - pd.Timedelta(days=7):%d.%m %H:%M} UTC. "
                   "Поэтому первое прогнозное значение может сильно отличаться от последнего измерения.")
    else:
        st.caption("Серая линия показывает последние два часа измерений. Нейросеть MLP также использует "
                   "значения за сутки и неделю до расчёта, час и день недели.")
    st.caption("Синяя линия показывает прогноз нагрузки без батареи. Зелёная показывает, сколько мощности "
               "предположительно потребуется от сети с батареей. К прогнозу прибавляется мощность заряда "
               "и вычитается мощность разряда. Фактические измерения за будущие четыре часа здесь не показаны.")
    overlap = sum(p.step.action == "Ожидание" for p in row.schedule.steps)
    if overlap == len(row.schedule.steps):
        st.info("Синяя и зелёная линии совпадают на всём прогнозе. Батарея ожидает все 16 интервалов. "
                "Отключите зелёную линию, чтобы увидеть синюю.")
    elif overlap:
        st.caption(f"В {overlap} из 16 интервалов батарея ожидает, поэтому синяя и зелёная линии там совпадают.")


def archive_note(power, journal):
    equal = (power.max(axis=1) - power.min(axis=1)).abs().lt(1e-9)
    if equal.all():
        st.info("Все кривые мощности совпадают на всём отрезке. Оба метода каждый раз выбирали ожидание. "
                "Прогнозы при этом могли различаться.")
    else:
        st.caption(f"Мощности всех режимов совпадают в {int(equal.sum())} из {len(power)} интервалов.")
    if len(power.columns) == 3:
        first = journal.iloc[:2].set_index("Метод прогноза")
        t = power.index[0]
        st.write(f"В {t:%H:%M} недельный прогноз составил **{number(first.loc['Недельный', 'Прогноз, кВт'])} кВт**, "
                 f"прогноз MLP составил **{number(first.loc['MLP', 'Прогноз, кВт'])} кВт**. "
                 f"Команды на первые 15 минут соответственно «{first.loc['Недельный', 'Команда']}» "
                 f"и «{first.loc['MLP', 'Команда']}».")
