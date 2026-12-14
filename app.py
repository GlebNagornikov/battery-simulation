"""Local operator interface. Only explicit form submissions write to SQLite."""

import sqlite3
from dataclasses import replace
from datetime import date, datetime, time

import pandas as pd
import streamlit as st

from src import storage
from src.battery import Battery
from src.data import DATA_SHA256, STEP, read_load, read_scenario
from src.experiment import METHODS, STOP, archive_tables, calculate, context, export_csv
from src.features import FeatureBuilder, HORIZON
from src.labels import FIELDS, HINTS, MODE_HELP, REPLAY, ROLLING, SITE, SITE_HELP
from src.ui import archive_note, chart_controls, explain_graph, grid
from src.reporting import explain, forecast_series, number, plan_table

st.set_page_config(page_title="OS Edam | Накопители", page_icon=":material/battery_charging_full:", layout="wide")
PLAN = "Прогноз и план"
ARCHIVE = "Архивное сравнение"
REGISTRY = "Накопители"
HISTORY = "История"
FINAL = "Итоговый тест"


def card_line(card):
    return f"№{card.id} · {card.name}"


def registry(db, cards, chosen):
    st.subheader("Реестр накопителей")
    if "removed_card" in st.session_state:
        st.success(st.session_state.pop("removed_card"))
    if cards:
        grid(pd.DataFrame([{"№": c.id, "Название": c.name, SITE: c.location,
                            **{label: getattr(c.battery, k) for k, label in FIELDS.items()}}
                           for c in cards]))
        edit = st.radio("Операция", ["Изменить выбранную", "Создать карточку"],
                        horizontal=True) == "Изменить выбранную"
    else:
        st.info("В реестре пока нет батарей. Создайте карточку для нового расчёта.")
        chosen = storage.default_card()
        edit = False
    with st.form(f"card-{chosen.id}-{edit}"):
        a, b = st.columns(2)
        name = a.text_input("Название", chosen.name if edit else "", max_chars=90)
        location = b.text_input(SITE, chosen.location, max_chars=90, help=SITE_HELP)
        st.caption("Мощности задают верхние пределы. КПД укажите долей единицы, например 0.922.")
        values = {}
        cols = st.columns(3)
        for i, (k, label) in enumerate(FIELDS.items()):
            if i == 3:
                cols = st.columns(4)
            values[k] = cols[i if i < 3 else i - 3].number_input(
                label, help=HINTS[label], value=float(getattr(chosen.battery, k)), step=0.001 if i >= 5 else 1.,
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

    if edit:
        with st.expander("Удалить выбранную карточку"):
            st.warning("Батарея исчезнет из реестра и списка для новых расчётов. "
                       "Сохранённые расчёты останутся в разделе «История».")
            confirmed = st.checkbox(f"Подтверждаю удаление карточки {card_line(chosen)}",
                                    key=f"confirm-card-{chosen.id}-{hash(chosen)}")
            if st.button("Удалить из реестра", key=f"remove-card-{chosen.id}", disabled=not confirmed) and confirmed:
                db.delete_card(chosen)
                st.session_state.removed_card = f"Карточка {card_line(chosen)} удалена из реестра."
                st.rerun()


def table(frame, kind, run_id, label, height="auto"):
    grid(frame, height)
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
        indicator(a, "Пик нагрузки без батареи", f"{number(peak)} кВт")
        indicator(b, "В батарее в начале", f"{number(s.before_kwh)} кВт·ч")
        indicator(d, f"Первые 15 минут с {row.origin_utc:%H:%M}",
                  "Ожидание (0 кВт)" if s.action == "Ожидание"
                  else f"{s.action} {number(s.charge_kw + s.discharge_kw)} кВт")
    message = st.warning if row.schedule.max_uncovered_kw else st.info
    message(explain(row, c.card.battery))
    if chart:
        st.subheader("Измеренная нагрузка до расчёта и прогноз на четыре часа")
        explain_graph(row, c.context_kw)
        chart_controls(forecast_series(row, c.context_kw), f"forecast-{c.request_id}", c.limit_kw)
    st.markdown("**План на 16 интервалов**", help=ROLLING if c.mode == "recommendation" else None)
    table(plan_table(row), f"{row.method}-{row.origin_utc:%Y%m%d-%H%M}", run_id, "план", 605)


def show_archive(c, rows, run_id):
    summary, journal, errors, power, energy = archive_tables(c, rows)
    st.subheader("Пики импорта в симуляции")
    for col, record in zip(st.columns(len(summary)), summary.to_dict("records")):
        indicator(col, record["Режим"], f'{number(record["Пик, кВт"])} кВт')
    st.write("График показывает мощность сети. Серая линия соответствует измеренной нагрузке без батареи. "
             "Оранжевая и зелёная показывают результат работы батареи по недельному прогнозу и по прогнозу "
             "нейросети MLP. К измерению прибавляется мощность заряда и вычитается мощность разряда.")
    archive_note(power, journal)
    chart_controls(power, f"grid-{c.request_id}", c.limit_kw)
    st.markdown("**Запас энергии в батарее**")
    st.caption("Каждая точка показывает, сколько энергии осталось к указанному времени. "
               "Первая точка соответствует начальному запасу.")
    if energy.shape[1] == 2 and (energy.iloc[:, 0] - energy.iloc[:, 1]).abs().lt(1e-9).all():
        st.info("Запас батареи одинаков в обоих режимах на всём отрезке. Линии совпадают.")
    chart_controls(energy, f"energy-{c.request_id}")
    st.subheader("Итоги за период")
    st.caption("В столбце «Снижение, кВт» из пика без батареи вычитается пик с батареей. "
               "Например, если при заряде пик вырос с 1 000 до 1 050 кВт, таблица покажет −50 кВт "
               "и −5 %. Точка означает, что показатель неприменим или нет данных.")
    table(summary, "summary", run_id, "итоги")
    if summary["Конец, кВт·ч"].dropna().nunique() > 1:
        st.caption("Конечные запасы различаются. Сравнивая пики, учитывайте разницу в расходе энергии батареи.")
    n = int(summary.iloc[1]["Оценено"])
    st.write(f"За период каждый метод выдал {len(power)} прогнозов на четыре часа. "
             f"Полностью проверено {n}, пропущено {len(power) - n}. Для средней абсолютной ошибки (MAE) "
             f"сравниваем каждое прогнозное значение с измеренной нагрузкой за те же 15 минут. "
             f"На каждый метод приходится {n} × 16 = **{16 * n} сравнений**.")
    last = c.end_utc - STEP
    st.caption(f"Последний план построен {last:%d.%m в %H:%M} и заканчивается {last + HORIZON:%d.%m в %H:%M} UTC. "
               f"Симуляция заканчивается в {c.end_utc:%H:%M}. Измерения после неё нужны только для оценки "
               "ошибки прогнозов. Они не влияют на выбор команд заряда, разряда или ожидания и на пики за период.")
    with st.expander("Ошибка на каждом из 16 интервалов"):
        table(errors, "errors", run_id, "ошибки")
    st.subheader("Журнал исполнения")
    value = st.radio("Показать строки", ["Оба метода", *journal["Метод прогноза"].unique()], horizontal=True)
    filtered = journal if value == "Оба метода" else journal[journal["Метод прогноза"] == value]
    table(filtered, "journal", run_id, "журнал")
    st.markdown("**Как связан журнал с планами?**", help=ROLLING)
    with st.expander("Открыть план для отдельного шага"):
        st.write("Выберите строку по времени и методу. Первая команда этого плана попала в журнал. "
                 "Остальные строки показывают, что предлагалось в тот момент на следующие интервалы.")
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
    title = ARCHIVE if c.mode == "archive" else f"{PLAN} · {METHODS[rows[0].method]}"
    st.subheader(f"{title} · расчёт №{run_id}")
    st.text(f"{card_line(c.card)}  |  {c.series}  |  {c.start_utc:%d.%m.%Y %H:%M} – {c.end_utc:%d.%m.%Y %H:%M} UTC")
    st.caption(f"Начальный заряд {c.initial_soc_percent:g} % · Целевой предел импорта {c.limit_kw:g} кВт")
    with st.expander("Сохранённые условия и проверка расчёта"):
        grid(pd.DataFrame([{label: getattr(c.card.battery, k) for k, label in FIELDS.items()}]))
        st.markdown(f"**Исходные измерения нагрузки** · файл {c.series}.parquet, OpenSTEF / Liander, 2024 год")
        st.caption("SHA-256 представляет собой контрольную сумму всего файла измерений. "
                   "По ней можно проверить, использовалась ли та же версия файла при другом запуске.")
        st.code(c.data_sha256, language=None)
        for method, version in c.versions.items():
            if method == "weekly":
                st.markdown("**Недельный прогноз** · версия алгоритма")
                st.caption("Для каждой четверти часа берётся измерение ровно за 7 суток до неё по времени UTC. "
                           "В обозначении weekly означает недельный метод, 7d означает семь суток, v1 означает первую версию.")
            else:
                st.markdown("**Нейросеть MLP** · контрольная сумма SHA-256 файла обученной модели mlp.joblib")
                st.caption("Позволяет определить, какой экземпляр нейросети и сохранённых преобразований "
                           "использовали для прогноза. У файла измерений своя контрольная сумма.")
            st.code(version, language=None)
        if st.button("Пересчитать планы и сверить с журналом", help=REPLAY, key=f"check-{c.request_id}"):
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
    st.caption("Для проверки модели (валидации) выделены сентябрь и октябрь 2024 года. "
               "Выбирайте начало с 1 сентября 00:00 по 31 октября 20:00, чтобы все четыре часа прогноза "
               "попали в этот период. Время указано в UTC (всемирное координированное время), шаг равен 15 минутам.")
    demo = False
    if archive:
        demo = st.toggle("Подставить пример с разными пиками за 23 октября", key=f"demo-{card.id}")
        if demo:
            st.info("Для исходных параметров батареи с ёмкостью 1 000 кВт·ч этот пример показывает три разных пика. "
                    "Целевой предел импорта 900 кВт выбран для демонстрации. После подстановки нажмите «Сравнить и сохранить».")
    default_day = date(2024, 10, 23) if demo else date(2024, 9, 27)
    with st.form(f"inputs-{page}-{card.id}-{demo}"):
        a, bcol, d, e = st.columns(4)
        day = a.date_input("Дата начала", default_day, format="DD.MM.YYYY")
        clock = bcol.time_input("Начало, UTC", time(14 if demo else 16, 30), step=900)
        if archive:
            end_day = d.date_input("Дата окончания", default_day, format="DD.MM.YYYY")
            end_time = e.time_input("Окончание, UTC", time(18 if demo else 20, 30), step=900,
                                    help="Конец последнего интервала. В этот момент новая команда уже не выдаётся.")
            method = None
        else:
            method = d.selectbox("Метод", ["mlp", "weekly"], format_func=METHODS.get,
                                 help="MLP использует обученную нейросеть. Недельный метод повторяет значения семидневной давности.")
            e.markdown("**Длительность прогноза**")
            e.write("16 × 15 минут")
        left, right = st.columns(2)
        soc = left.number_input("Начальный заряд, %", value=float(initial), step=5.,
                                help=f"Допустимо от {b.soc_min_percent:g} до {b.soc_max_percent:g} %")
        limit = right.number_input("Целевой предел импорта, кВт", value=900. if demo else float(defaults["grid_import_target_kw"]), step=25.,
                                   help="Максимальная мощность, которую желательно получать из сети. Это цель для планировщика. "
                                        "Если мощности или запаса батареи не хватит, импорт может оказаться выше. "
                                        "Само превышение этой цели не означает аварию.")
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
            conditions, rows = calculate(card, start, end, soc, limit, method=method)
            run_id = db.save_run(conditions, rows)
            st.session_state[page] = (settings, run_id, conditions.request_id)
    if page in st.session_state and st.session_state[page][0] == settings:
        _, run_id, request_id = st.session_state[page]
        if any(i == run_id and c.request_id == request_id for i, c in db.list_runs()):
            display(db, run_id)
        else:
            st.session_state.pop(page, None)
            st.info("Этого расчёта больше нет в истории.")
    elif archive and not demo:
        st.info("Включите пример за 23 октября выше, чтобы увидеть разные пики. В примере за 27 сентября "
                "при заряде 50 % все три линии совпадают. Каждый запуск сохраняется в истории.")
    elif not archive:
        st.info("Для примера оставьте 27 сентября, 16:30 и метод MLP. Сравните начальный заряд 50 % и 10 %. "
                "Каждый запуск сохраняется в истории.")


def main():
    with st.sidebar:
        st.header("OS Edam")
        st.caption("OpenSTEF · Liander 2025")
    st.title("Управление накопителем")
    page = st.segmented_control("Раздел", [PLAN, ARCHIVE, REGISTRY, HISTORY, FINAL],
                                default=FINAL if st.query_params.get("report") == "final" else PLAN,
                                help=MODE_HELP, required=True)
    if page == FINAL:
        from src.final_ui import show_results
        show_results()
        return
    db = storage.Storage(storage.DB_PATH)
    cards = {c.id: c for c in db.list_cards()}
    with st.sidebar:
        if "new_card" in st.session_state:
            st.session_state.card = st.session_state.pop("new_card")
            st.success("Карточка сохранена.")
        if st.session_state.get("card") not in cards:
            st.session_state.pop("card", None)
        card = None
        if cards:
            selected = st.selectbox("Карточка для расчёта", list(cards), key="card",
                                    format_func=lambda i: card_line(cards[i]))
            card = cards[selected]
            b = card.battery
            st.text(f"{SITE} · {card.location}")
            st.metric("Ёмкость", f"{b.capacity_kwh:g} кВт·ч")
            st.write(f"Рабочий диапазон **{b.soc_min_percent:g}–{b.soc_max_percent:g} %**")
            st.write(f"Заряд до **{b.max_charge_kw:g} кВт**  \nРазряд до **{b.max_discharge_kw:g} кВт**")
        else:
            st.caption("В реестре нет батарей.")

    if page == REGISTRY:
        registry(db, list(cards.values()), card)
    elif page == HISTORY:
        runs = dict(db.list_runs())
        if not runs:
            if "deleted" in st.session_state:
                st.success(st.session_state.pop("deleted"))
            st.info("Сохранённых расчётов пока нет.")
            return

        def label(i):
            c = runs[i]
            mode = ARCHIVE if c.mode == "archive" else f"{PLAN} · {METHODS[next(iter(c.versions))]}"
            return (f"№{i} · {mode} · {c.start_utc:%d.%m.%Y %H:%M} – {c.end_utc:%d.%m %H:%M} UTC · "
                    f"{c.initial_soc_percent:g} % · Целевой предел импорта {c.limit_kw:g} кВт · {c.card.name}")

        if "deleted" in st.session_state:
            st.success(st.session_state.pop("deleted"))
        selected_run = st.selectbox("Сохранённый расчёт", list(runs), format_func=label)
        with st.expander("Удалить выбранные расчёты из истории"):
            ids = {c.request_id: i for i, c in runs.items()}
            choice = st.multiselect("Выберите расчёты для удаления", list(ids),
                                    format_func=lambda token: label(ids[token]))
            if choice:
                selection = {ids[token]: token for token in choice}
                numbers = ", ".join(f"№{i}" for i in selection)
                st.warning(f"Будут безвозвратно удалены расчёты {numbers}, их планы и строки журнала. "
                           "Карточки батарей, исходные измерения и скачанные файлы сохранятся.")
                confirmed = st.checkbox(f"Подтверждаю удаление {numbers}", key="confirm-" + "-".join(choice))
                if st.button("Удалить из истории", disabled=not confirmed, key="delete-" + "-".join(choice)):
                    db.delete_runs(selection)
                    st.session_state.deleted = f"Удалены расчёты {numbers}."
                    st.rerun()
        display(db, selected_run)
    elif card is None:
        st.info("Чтобы запустить расчёт, создайте карточку в разделе «Накопители». "
                "Прежние результаты можно открыть в разделе «История».")
    else:
        inputs(db, card, page)


try:
    main()
except FileNotFoundError:
    st.error("Не найден файл данных. Получите OS Edam командой python cli.py fetch-data и проверьте конфигурацию.")
except (ValueError, sqlite3.Error, OSError) as exc:
    st.error(str(exc))
