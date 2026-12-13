"""Local operator interface. Only explicit form submissions write to SQLite."""

import sqlite3
from dataclasses import replace
from datetime import date, datetime, time

import pandas as pd
import streamlit as st

from src import storage
from src.battery import Battery
from src.data import DATA_SHA256, SERIES, read_load, read_scenario
from src.experiment import METHODS, STOP, archive_tables, calculate, context, export_csv
from src.features import FeatureBuilder, HORIZON
from src.reporting import curves, explain, forecast_series, number, plan_table

st.set_page_config(page_title="OS Edam | Накопители", page_icon=":material/battery_charging_full:", layout="wide")
PLAN = "Прогноз и план"
ARCHIVE = "Архивное сравнение"
REGISTRY = "Накопители"
HISTORY = "История"
FIELDS = {
    "capacity_kwh": "Ёмкость, кВт·ч", "max_charge_kw": "Заряд, кВт", "max_discharge_kw": "Разряд, кВт",
    "soc_min_percent": "Минимум, %", "soc_max_percent": "Максимум, %",
    "charge_efficiency": "КПД заряда", "discharge_efficiency": "КПД разряда",
}


def card_line(card):
    return f"№{card.id} · {card.name}"


def registry(db, cards, chosen):
    st.subheader("Реестр накопителей")
    st.dataframe(pd.DataFrame([{"№": c.id, "Название": c.name, "Место": c.location,
                                **{label: getattr(c.battery, k) for k, label in FIELDS.items()}}
                               for c in cards]), hide_index=True)
    edit = st.radio("Операция", ["Изменить выбранную", "Создать карточку"], horizontal=True) == "Изменить выбранную"
    with st.form(f"card-{chosen.id}-{edit}"):
        a, b = st.columns(2)
        name = a.text_input("Название", chosen.name if edit else "", max_chars=90)
        location = b.text_input("Место установки", chosen.location, max_chars=90)
        st.caption("Мощности задают верхние пределы. КПД укажите долей единицы, например 0.922.")
        values = {}
        cols = st.columns(3)
        for i, (k, label) in enumerate(FIELDS.items()):
            if i == 3:
                cols = st.columns(4)
            values[k] = cols[i if i < 3 else i - 3].number_input(
                label, value=float(getattr(chosen.battery, k)), step=0.001 if i >= 5 else 1.,
                format="%.3f" if i >= 5 else "%.2f")
        if st.form_submit_button("Сохранить карточку", type="primary"):
            battery = Battery(**values)
            if edit:
                db.update_card(storage.Card(chosen.id, name, location, battery))
                new_id = chosen.id
            else:
                new_id = db.create_card(name, location, battery)
            st.session_state.new_card = new_id
            st.rerun()


def table(frame, kind, run_id, label, height="auto"):
    counts = {"Прогнозов", "Оценено", "Пропущено при оценке"}
    config = {k: st.column_config.NumberColumn(format="%.0f" if k in counts else "%.2f")
              for k in frame.select_dtypes("float")}
    st.dataframe(frame, hide_index=True, column_config=config, height=height, placeholder="·")
    st.download_button(f"Скачать {label} в CSV", export_csv(frame), f"run-{run_id}-{kind}.csv",
                       mime="text/csv", on_click="ignore", icon=":material/download:")


def indicator(column, label, value):
    with column.container(border=True, gap=None):
        st.caption(label)
        st.markdown(f"#### {value}")


def show_plan(row, c, run_id, *, chart=True):
    if chart:
        s = row.schedule.steps[0].step
        peak = max(p.forecast_kw for p in row.schedule.steps)
        a, b, d = st.columns(3)
        indicator(a, "Ожидаемый максимум", f"{number(peak)} кВт")
        indicator(b, "Сверх минимума", f"{number(s.before_kwh - c.card.battery.min_kwh)} кВт·ч")
        indicator(d, s.action + " · 15 минут", f"{number(s.charge_kw + s.discharge_kw)} кВт")
    message = st.warning if row.schedule.max_uncovered_kw else st.info
    message(explain(row, c.card.battery))
    if chart:
        st.altair_chart(curves(forecast_series(row, c.context_kw), limit=c.limit_kw), theme=None, width="stretch")
        st.caption("Красный пунктир показывает предел импорта. Измерения заканчиваются перед прогнозом. "
                   "На графике отмечены начала интервалов.")
    st.markdown("**План на 16 интервалов**")
    st.caption("Через 15 минут план пересчитывается. Только первая команда относится к ближайшему шагу.")
    table(plan_table(row), f"{row.method}-{row.origin_utc:%Y%m%d-%H%M}", run_id, "план", 605)


def show_archive(c, rows, run_id):
    summary, journal, errors, power, energy = archive_tables(c, rows)
    st.subheader("Пики импорта в симуляции")
    for col, record in zip(st.columns(len(summary)), summary.to_dict("records")):
        indicator(col, record["Режим"], f'{number(record["Пик, кВт"])} кВт')
    st.caption("Нагрузка линии измерена. Две кривые с батареей рассчитаны после исполнения первой команды "
               "каждого плана. Красный пунктир показывает предел. Совпадающие кривые могут перекрываться.")
    st.altair_chart(curves(power, limit=c.limit_kw), theme=None, width="stretch")
    st.markdown("**Запас энергии в батарее**")
    st.altair_chart(curves(energy), theme=None, width="stretch")
    st.subheader("Итоги за период")
    st.caption("Снижение отсчитано от пика без батареи. Отрицательное значение означает рост. "
               "Точка означает, что показатель не применяется или нет данных. Прокрутите таблицу вправо.")
    table(summary, "summary", run_id, "итоги")
    if summary["Конец, кВт·ч"].dropna().nunique() > 1:
        st.caption("Конечные запасы различаются. Сравнивая пики, учитывайте разницу в расходе энергии батареи.")
    n = int(summary.iloc[1]["Оценено"])
    st.write(f"На каждый метод получено {len(power)} из {len(power)} прогнозов. "
             f"Для средней абсолютной ошибки (MAE) оценено {n} полных прогнозов, "
             f"пропущено {len(power) - n}. Всего сравнивается {16 * n} пар на метод.")
    st.caption("Для оценки последних прогнозов используются также измерения после конца симуляции. "
               "Они не участвуют в выборе команд и расчёте пиков.")
    with st.expander("Ошибка на каждом из 16 интервалов"):
        table(errors, "errors", run_id, "ошибки")
    st.subheader("Журнал исполнения")
    value = st.radio("Показать строки", ["Оба метода", *journal["Прогноз"].unique()], horizontal=True)
    filtered = journal if value == "Оба метода" else journal[journal["Прогноз"] == value]
    table(filtered, "journal", run_id, "журнал")
    with st.expander("Открыть план для отдельного шага"):
        options = [r for r in rows if value == "Оба метода" or METHODS[r.method] == value]
        row = st.selectbox("Момент выдачи и метод", options,
                           format_func=lambda r: f"{r.origin_utc:%d.%m %H:%M} UTC · {METHODS[r.method]}")
        show_plan(row, c, run_id, chart=False)


def display(db, run_id):
    c, rows = db.get_run(run_id)
    if not c.context_kw and c.data_sha256 == DATA_SHA256:
        try:  # Compatibility with journals saved before the interface was added.
            load = read_load()
            c = replace(c, context_kw=context(FeatureBuilder(load[load.timestamp < STOP]), c))
        except (OSError, ValueError):
            st.warning("Для старого запуска нет дополнительных измерений. Доступна только сохранённая часть.")
    st.divider()
    title = "Симуляция" if c.mode == "archive" else f"План · {METHODS[rows[0].method]}"
    st.subheader(f"{title} · расчёт №{run_id}")
    st.text(f"{card_line(c.card)}  |  {c.series}  |  {c.start_utc:%d.%m.%Y %H:%M} – {c.end_utc:%d.%m.%Y %H:%M} UTC")
    st.caption(f"Начальный заряд {c.initial_soc_percent:g} % · Предел импорта {c.limit_kw:g} кВт")
    with st.expander("Сохранённые условия и проверка расчёта"):
        st.text(c.card.location)
        st.table(pd.DataFrame([{label: getattr(c.card.battery, k) for k, label in FIELDS.items()}]), hide_index=True)
        st.text(f"SHA-256 данных    {c.data_sha256}")
        for method, version in c.versions.items():
            st.text(f"{METHODS[method]}    {version}")
        if st.button("Повторить проверку по журналу"):
            if list(storage.replay(c, rows)) == rows:
                st.success("Все планы и результаты совпали. Использованы записанные прогнозы.")
            else:
                st.error("Повторный расчёт отличается от сохранённого.")
    if c.mode == "recommendation":
        show_plan(rows[0], c, run_id)
    else:
        show_archive(c, rows, run_id)


def inputs(db, card, page):
    archive = page == ARCHIVE
    defaults = read_scenario()
    b = card.battery
    initial = min(b.soc_max_percent, max(b.soc_min_percent, defaults["battery"]["soc_initial_percent"]))
    st.subheader("Сравнение трёх режимов" if archive else "Прогноз нагрузки на четыре часа")
    st.caption("Валидация · Сентябрь и октябрь 2024 г. · Шаг 15 минут · Все даты и время в UTC")
    with st.form(f"inputs-{page}-{card.id}"):
        a, bcol, d, e = st.columns(4)
        day = a.date_input("Дата начала", date(2024, 9, 27), format="DD.MM.YYYY")
        clock = bcol.time_input("Начало, UTC", time(16, 30), step=900)
        if archive:
            end_day = d.date_input("Дата окончания", date(2024, 9, 27), format="DD.MM.YYYY")
            end_time = e.time_input("Конец, не включая", time(20, 30), step=900)
            method = None
        else:
            method = d.selectbox("Метод", ["mlp", "weekly"], format_func=METHODS.get)
            e.markdown("**Горизонт**")
            e.write("16 × 15 минут")
        left, right = st.columns(2)
        soc = left.number_input("Начальный заряд, %", value=float(initial), step=5.,
                                help=f"Допустимо от {b.soc_min_percent:g} до {b.soc_max_percent:g} %")
        limit = right.number_input("Предел импорта, кВт", value=float(defaults["grid_import_target_kw"]), step=25.)
        submit = st.form_submit_button("Сравнить и сохранить" if archive else "Рассчитать и сохранить",
                                       type="primary", icon=":material/play_arrow:")
    settings = (card, day, clock, soc, limit, method, (end_day, end_time) if archive else None)
    if submit:
        st.session_state.pop(page, None)
        if not day or clock is None or (archive and (not end_day or end_time is None)):
            raise ValueError("Укажите дату и время.")
        start = pd.Timestamp(datetime.combine(day, clock), tz="UTC")
        end = pd.Timestamp(datetime.combine(end_day, end_time), tz="UTC") if archive else start + HORIZON
        with st.spinner("Рассчитываем и проверяем журнал…"):
            run_id = db.save_run(*calculate(card, start, end, soc, limit, method=method))
            st.session_state[page] = (settings, run_id)
    if page in st.session_state and st.session_state[page][0] == settings:
        display(db, st.session_state[page][1])
    else:
        st.info("Для примера оставьте 27 сентября, 16:30. Сравните начальный заряд 50 % и 10 %. "
                "Каждый запуск сохраняется в истории.")


def main():
    db = storage.Storage(storage.DB_PATH)
    cards = {c.id: c for c in db.list_cards()}
    with st.sidebar:
        st.header("OS Edam")
        st.caption("OpenSTEF · Liander 2025")
        if "new_card" in st.session_state:
            st.session_state.card = st.session_state.pop("new_card")
            st.success("Карточка сохранена.")
        selected = st.selectbox("Карточка для расчёта", list(cards), key="card",
                                format_func=lambda i: card_line(cards[i]))
        card = cards[selected]
        b = card.battery
        st.text(card.location)
        st.metric("Ёмкость", f"{b.capacity_kwh:g} кВт·ч")
        st.write(f"Рабочий диапазон **{b.soc_min_percent:g}–{b.soc_max_percent:g} %**")
        st.write(f"Заряд до **{b.max_charge_kw:g} кВт**  \nРазряд до **{b.max_discharge_kw:g} кВт**")
        st.divider()
        st.caption("Батарея моделируется. Программа не управляет реальным оборудованием.")
    st.title("Управление накопителем")
    page = st.segmented_control("Раздел", [PLAN, ARCHIVE, REGISTRY, HISTORY], default=PLAN,
                                label_visibility="collapsed", required=True)
    if page == REGISTRY:
        registry(db, list(cards.values()), card)
    elif page == HISTORY:
        runs = dict(db.list_runs())
        if not runs:
            st.info("Сохранённых расчётов пока нет.")
            return

        def label(i):
            c = runs[i]
            mode = "Архив" if c.mode == "archive" else METHODS[next(iter(c.versions))]
            return f"№{i} · {mode} · {c.start_utc:%d.%m %H:%M} UTC · {c.initial_soc_percent:g} % · {c.card.name}"

        display(db, st.selectbox("Сохранённый расчёт", list(runs), format_func=label))
    else:
        inputs(db, card, page)


try:
    main()
except FileNotFoundError:
    st.error("Не найден файл данных. Получите OS Edam командой python cli.py fetch-data и проверьте конфигурацию.")
except (ValueError, sqlite3.Error, OSError) as exc:
    st.error(str(exc))
