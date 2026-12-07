from pathlib import Path
import sys
import json

import pandas as pd
import streamlit as st
import altair as alt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from storage import get_connection, init_db
from metrics import THRESHOLDS

# задаем настройки страницы
st.set_page_config(
    page_title="мониторинг стоимости недвижимости",
    layout="wide"
)


st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
        max-width: 1500px;
    }

    h1 {
        font-size: 30px !important;
        font-weight: 700 !important;
        color: #172554 !important;
    }

    h2 {
        font-size: 23px !important;
        color: #1E293B !important;
    }

    h3 {
        font-size: 19px !important;
        color: #334155 !important;
    }

    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 18px;
        box-shadow: 0 3px 8px rgba(15,23,42,0.04);
        min-height: 120px;
    }

    div[data-testid="stMetricValue"] {
        font-size: 28px !important;
        font-weight: 600;
        color: #172554;
    }

    div[data-testid="stMetricLabel"] {
        color: #64748B;
    }

    div[data-testid="stVegaLiteChart"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0px;
        overflow: hidden;
    }

    div[data-testid="stDataFrame"] {
        border-radius: 10px;
    }

    .stTabs [data-baseweb="tab-list"] {
        gap: 12px;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 12px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)

st.title("Мониторинг стоимости недвижимости")

st.caption(
    "система анализа влияния инфраструктурных "
    "факторов на стоимость недвижимости"
)

init_db()

# получаем активную версию модели
config = json.loads(
    (ROOT / "models/current.json").read_text()
)

# загружаем данные из хранилища
conn = get_connection()

try:

    metrics = pd.read_sql_query("""
        SELECT *
        FROM metrics_history
        ORDER BY batch, metric
    """, conn)

    runs = pd.read_sql_query("""
        SELECT *
        FROM runs
        ORDER BY run_id DESC
    """, conn)

    violations = pd.read_sql_query("""
        SELECT
            q.batch,
            q.rule,
            q.description,
            q.action,
            COUNT(*) AS violations
        FROM quality_violations q
        JOIN runs r ON q.run_id = r.run_id
        WHERE r.run_id IN (
            SELECT MAX(run_id)
            FROM runs
            WHERE status IN (
                'ACCEPTED',
                'ACCEPTED_WITH_WARNINGS',
                'REJECTED'
            )
            GROUP BY batch
        )
        GROUP BY
            q.batch, q.rule,
            q.description, q.action
        ORDER BY q.batch, q.rule
    """, conn)

finally:
    conn.close()

# создаем боковую панель
st.sidebar.header("Управление")

st.sidebar.write(
    "активная модель:", config["version"]
)

st.sidebar.write("хранилище: SQLite")

if st.sidebar.button("обновить данные"):
    st.rerun()

# выводим журнал при отсутствии прогнозов
if metrics.empty:

    st.info(
        "успешно обработанных батчей пока нет"
    )

    st.subheader("История запусков")

    st.dataframe(
        runs,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Нарушения качества данных")

    st.dataframe(
        violations,
        use_container_width=True,
        hide_index=True
    )

    st.stop()

# преобразуем историю метрик в широкую таблицу
history = metrics.pivot(
    index="batch",
    columns="metric",
    values="value"
).sort_index()

batches = history.index.tolist()

batch_versions = (
    metrics[["batch", "model_version"]]
    .drop_duplicates(subset="batch")
    .set_index("batch")["model_version"]
    .to_dict()
)

selected = st.sidebar.selectbox(
    "выберите батч",
    batches,
    index=len(batches) - 1
)

current = history.loc[selected]

position = batches.index(selected)

previous = (
    history.iloc[position - 1]
    if position > 0 else None
)

# рассчитываем изменение относительно предыдущего батча
def delta(metric, digits=2):

    if previous is None:
        return None

    value = current[metric] - previous[metric]

    return round(float(value), digits)


# отображаем текущий статус мониторинга
status_code = int(
    current["monitoring_status_code"]
)


if status_code == 2:
    st.error(
        "критический статус мониторинга: "
        "нарушены критерии приемки модели "
        "или обнаружен критический дрейф"
    )
elif status_code == 1:
    st.warning(
        "предупреждение: требуется дополнительный контроль"
    )
else:
    st.success(
        "все контролируемые показатели в норме"
    )

st.write("выбранный батч:", selected)
st.caption(
    f"версия модели при обработке: "
    f"{batch_versions[selected]}"
)

# отображаем ключевые показатели
st.subheader("Ключевые показатели")

c1, c2, c3, c4 = st.columns(4)

c1.metric(
    "RMSE(log)",
    f"{current['RMSE_log']:.4f}",
    delta("RMSE_log", 4),
    delta_color="inverse"
)

c2.metric(
    "MAE, руб.",
    f"{current['MAE_rub']:,.0f}",
    delta("MAE_rub", 0),
    delta_color="inverse"
)

c3.metric(
    "P15, %",
    f"{current['P15_pct']:.2f}",
    delta("P15_pct")
)

c4.metric(
    "ошибка более 15%, %",
    f"{current['error_over_15_pct']:.2f}",
    delta("error_over_15_pct"),
    delta_color="inverse"
)

c5, c6, c7, c8 = st.columns(4)

c5.metric(
    "медианная цена за м², руб.",
    f"{current['median_price_sqm']:,.0f}",
    delta("median_price_sqm", 0),
    delta_color="off"
)

c6.metric(
    "нарушения качества, %",
    f"{current['invalid_pct']:.2f}",
    delta("invalid_pct"),
    delta_color="inverse"
)

c7.metric(
    "охват прогнозирования, %",
    f"{current['coverage_pct']:.2f}",
    delta("coverage_pct")
)

c8.metric(
    "время обработки, сек.",
    f"{current['processing_seconds']:.3f}"
)

# создаем график с пороговым значением
def metric_chart(metric, title, threshold):

    data = history.reset_index()[
        ["batch", metric]
    ].rename(columns={metric: "value"})

    line = alt.Chart(data).mark_line(
        point=True,
        color="#2563eb"
    ).encode(
        x=alt.X("batch:N", title="батч", axis=alt.Axis(labelAngle=0)),
        y=alt.Y(
            "value:Q",
            title=title,
            scale=alt.Scale(zero=False)
        ),
        tooltip=["batch", "value"]
    )

    rule = alt.Chart(
        pd.DataFrame({"threshold": [threshold]})
    ).mark_rule(
        color="#dc2626",
        strokeDash=[6, 4]
    ).encode(
        y="threshold:Q"
    )

    return (line + rule).properties(height=200)


# создаем вкладки панели
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "качество модели",
    "дрейф признаков",
    "качество данных",
    "решения",
    "история запусков"
])

# отображаем динамику качества модели
with tab1:

    st.subheader("Динамика качества модели")

    st.caption(
        "синяя линия — фактические значения, "
        "красная пунктирная — порог приемки"
    )

    left, right = st.columns(2)

    with left:

        st.altair_chart(
            metric_chart(
                "RMSE_log",
                "RMSE(log)",
                THRESHOLDS["RMSE_log"]
            ),
            use_container_width=True
        )

        st.altair_chart(
            metric_chart(
                "P15_pct",
                "P15, %",
                THRESHOLDS["P15_pct"]
            ),
            use_container_width=True
        )

    with right:

        st.altair_chart(
            metric_chart(
                "MAE_rub",
                "MAE, руб.",
                THRESHOLDS["MAE_rub"]
            ),
            use_container_width=True
        )

        st.altair_chart(
            metric_chart(
                "degradation_pct",
                "деградация RMSE, %",
                THRESHOLDS["degradation_pct"]
            ),
            use_container_width=True
        )

    st.altair_chart(
        metric_chart(
            "improvement_pct",
            "улучшение, %",
            THRESHOLDS["improvement_pct"]
        ),
        use_container_width=True
    )

# отображаем дрейф признаков
with tab2:

    st.subheader("Мониторинг дрейфа признаков")

    psi_cols = [
        col for col in history.columns
        if col.startswith("PSI_")
    ]

    psi_data = history[psi_cols].copy()

    psi_data.columns = [
        col.replace("PSI_", "")
        for col in psi_cols
    ]

    psi_long = psi_data.reset_index().melt(
        id_vars="batch",
        var_name="feature",
        value_name="psi"
    )

    psi_line = alt.Chart(
        psi_long
    ).mark_line(point=True).encode(
        x=alt.X("batch:N", title="батч", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("psi:Q", title="PSI"),
        color=alt.Color(
            "feature:N",
            title="признак"
        ),
        tooltip=["batch", "feature", "psi"]
    )

    warning = alt.Chart(
        pd.DataFrame({"value": [0.10]})
    ).mark_rule(
        color="orange",
        strokeDash=[5, 4]
    ).encode(y="value:Q")

    critical = alt.Chart(
        pd.DataFrame({"value": [0.25]})
    ).mark_rule(
        color="red",
        strokeDash=[5, 4]
    ).encode(y="value:Q")

    st.altair_chart(
        (psi_line + warning + critical).properties(
            height=350
        ),
        use_container_width=True
    )

    st.caption(
        "оранжевая линия — предупреждение 0,10; "
        "красная линия — критический дрейф 0,25"
    )


    st.subheader("Тепловая карта PSI")

    feature_names = {
        "full_sq": "общая площадь",
        "cafe_density_3000": "количество кафе",
        "is_investment": "инвест. назначение",
        "metro_min_walk": "время до метро",
        "dist_to_center": "до центра"
    }

    heat_data = psi_long.copy()

    heat_data["feature_ru"] = (
        heat_data["feature"].map(feature_names)
    )

    heat_data["status"] = heat_data["psi"].apply(
        lambda value:
        "стабильно" if value < 0.10
        else "предупреждение" if value < 0.25
        else "критический дрейф"
    )

    heat_base = alt.Chart(heat_data).encode(
        x=alt.X(
            "batch:N",
            title="батч",
            axis=alt.Axis(labelAngle=0)
        ),
        y=alt.Y(
            "feature_ru:N",
            title="признак",
            axis=alt.Axis(labelLimit=220)
        )
    )

    heat_cells = heat_base.mark_rect(
        cornerRadius=4
    ).encode(
        color=alt.Color(
            "status:N",
            title="статус",
            scale=alt.Scale(
                domain=[
                    "стабильно",
                    "предупреждение",
                    "критический дрейф"
                ],
                range=[
                    "#DCFCE7",
                    "#FEF3C7",
                    "#FECACA"
                ]
            )
        ),
        tooltip=[
            "batch",
            "feature_ru",
            alt.Tooltip("psi:Q", format=".4f"),
            "status"
        ]
    )

    heat_labels = heat_base.mark_text(
        color="#1E293B",
        fontSize=13,
        fontWeight="bold"
    ).encode(
        text=alt.Text("psi:Q", format=".4f")
    )

    st.altair_chart(
        (heat_cells + heat_labels).properties(
            height=230
        ),
        use_container_width=True
    )

    st.dataframe(
        psi_data.round(4),
        use_container_width=True
    )

# отображаем качество поступающих данных
with tab3:

    st.subheader("Качество поступающих данных")

    a, b, c, d = st.columns(4)

    a.metric(
        "всего записей",
        int(current["total_rows"])
    )

    b.metric(
        "допущено",
        int(current["accepted_rows"])
    )

    c.metric(
        "на исключение",
        int(current["excluded_rows"])
    )

    d.metric(
        "на ручную проверку",
        int(current["manual_review_rows"])
    )

    st.line_chart(
        history[
            ["invalid_pct", "coverage_pct"]
        ]
    )


    st.subheader("Распределение объектов по статусам")

    quality_conn = get_connection()

    try:
        quality_distribution = pd.read_sql_query("""
            SELECT quality_status, COUNT(*) AS objects
            FROM raw_data
            WHERE batch = ?
            GROUP BY quality_status
        """, quality_conn, params=(selected,))
    finally:
        quality_conn.close()

    quality_distribution["status"] = (
        quality_distribution["quality_status"].map({
            "accepted": "принято без правок",
            "corrected": "исправлено",
            "excluded": "исключено",
            "manual_review": "ручная проверка"
        })
    )

    quality_distribution["percent"] = (
        quality_distribution["objects"]
        / quality_distribution["objects"].sum()
        * 100
    )

    donut_chart = alt.Chart(
        quality_distribution
    ).mark_arc(
        innerRadius=75,
        outerRadius=120
    ).encode(
        theta=alt.Theta("objects:Q"),
        color=alt.Color(
            "status:N",
            title="статус",
            scale=alt.Scale(
                domain=[
                    "принято без правок",
                    "исправлено",
                    "ручная проверка",
                    "исключено"
                ],
                range=[
                    "#2563EB",
                    "#16A34A",
                    "#EAB308",
                    "#DC2626"
                ]
            )
        ),
        tooltip=[
            alt.Tooltip("status:N", title="статус"),
            alt.Tooltip("objects:Q", title="объекты"),
            alt.Tooltip(
                "percent:Q",
                title="доля, %",
                format=".2f"
            )
        ]
    ).properties(height=280)

    st.altair_chart(
        donut_chart,
        use_container_width=True
    )

    st.subheader("Нарушения по правилам")

    selected_violations = violations[
        violations["batch"] == selected
    ]

    st.bar_chart(
        selected_violations.set_index(
            "rule"
        )["violations"]
    )

    st.dataframe(
        selected_violations,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Динамика медианной цены за м²")

    st.line_chart(
        history["median_price_sqm"]
    )

# формируем таблицу решений
with tab4:

    st.subheader("Критерии приемки и решения")

    criteria = [
        (
            "RMSE(log)",
            "RMSE_log",
            "check_RMSE",
            "не более 0,50",
            "проверить качество модели"
        ),
        (
            "MAE",
            "MAE_rub",
            "check_MAE",
            "не более 2 млн руб.",
            "проанализировать ошибки прогнозирования"
        ),
        (
            "P15",
            "P15_pct",
            "check_P15",
            "не менее 40%",
            "оценить необходимость переобучения"
        ),
        (
            "улучшение относительно baseline",
            "improvement_pct",
            "check_Baseline",
            "не менее 10%",
            "сравнить модели"
        ),
        (
            "деградация RMSE",
            "degradation_pct",
            "check_Degradation",
            "не более 10%",
            "проверить стабильность модели"
        )
    ]

    decisions = []

    for name, metric, check, limit, action in criteria:

        passed = bool(current[check])

        decisions.append({
            "показатель": name,
            "значение": round(current[metric], 4),
            "требование": limit,
            "статус": "PASS" if passed else "FAIL",
            "действие": (
                "продолжить мониторинг"
                if passed else action
            )
        })

    st.dataframe(
        pd.DataFrame(decisions).style.map(
            lambda value: (
                "background-color: #DCFCE7; color: #166534"
                if value == "PASS"
                else "background-color: #FEE2E2; color: #991B1B"
            ),
            subset=["статус"]
        ),
        use_container_width=True,
        hide_index=True
    )

    # проверяем условия переобучения
    check_cols = [
        "check_RMSE",
        "check_MAE",
        "check_P15",
        "check_Baseline",
        "check_Degradation"
    ]

    model_failed = not all(
        bool(current[col])
        for col in check_cols
    )

    same_model = (
        position > 0
        and batch_versions[selected]
        == batch_versions[batches[position - 1]]
    )

    previous_failed = (
        previous is not None
        and same_model
        and not all(
            bool(previous[col])
            for col in check_cols
        )
    )

    critical_drift = any(
        current[col] >= THRESHOLDS["psi_critical"]
        for col in psi_cols
    )

    if critical_drift or (
        model_failed and previous_failed
    ):

        st.error(
            "рекомендация: запустить переобучение модели"
        )

    elif model_failed:

        st.warning(
            "зафиксировано нарушение критериев. "
            "необходимо проконтролировать следующий батч"
        )

    else:

        st.success(
            "переобучение не требуется"
        )

    if current["processing_seconds"] > 120:

        st.warning(
            "превышено допустимое время обработки батча"
        )

# отображаем историю запусков
with tab5:

    st.subheader("Журнал обработки")

    st.dataframe(
        runs[[
            "run_id",
            "batch",
            "started_at",
            "status",
            "total_rows",
            "accepted_rows",
            "duration_seconds",
            "model_version",
            "message"
        ]],
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Полная история показателей")

    st.dataframe(
        history.round(4),
        use_container_width=True
    )
