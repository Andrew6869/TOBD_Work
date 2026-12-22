import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from statsmodels.tsa.statespace.sarimax import SARIMAX

st.set_page_config(
    page_title="ТОБД 2.6 — Аналитический дашборд (Рынок США)",
    layout="wide"
)

st.title("Анализ изменчивости потребительских предпочтений (Рынок США)")
st.markdown(
    "Итоговый интерактивный дашборд по этапам 2.2–2.5: проверка гипотез **H1–H5**, "
    "**RFM-сегментация в PCA-проекции**, результаты **ML-моделей**, **реальный прогноз SARIMA на 12 мес.** "
    "и **бенчмарки производительности**."
)


@st.cache_data
def load_data():
    fact = pd.read_parquet('fact_monthly_usa.parquet')
    sales = pd.read_parquet('sales_usa_clean.parquet')
    sales['Order_Date'] = pd.to_datetime(sales['Order_Date'])
    return fact, sales


fact, sales = load_data()

st.sidebar.header("Фильтры (US Product Sales)")

all_months = sorted(sales['Month'].unique())
selected_months = st.sidebar.multiselect(
    "Месяцы",
    options=all_months,
    default=all_months,
    format_func=lambda x: f"{x:02d}"
)

all_categories = sorted(sales['Category'].unique())
selected_categories = st.sidebar.multiselect(
    "Категории товаров",
    options=all_categories,
    default=all_categories
)

all_regions = sorted(sales['Region'].unique())
selected_regions = st.sidebar.multiselect(
    "Макрорегионы США",
    options=all_regions,
    default=all_regions
)

sales_f = sales[
    (sales['Month'].isin(selected_months)) &
    (sales['Category'].isin(selected_categories)) &
    (sales['Region'].isin(selected_regions))
].copy()

if sales_f.empty:
    st.warning("По выбранным фильтрам нет данных. Измените параметры на боковой панели.")
    st.stop()

st.subheader("Ключевые показатели (по отфильтрованным данным США)")

total_revenue = sales_f['Revenue'].sum()
total_profit = sales_f['Profit'].sum()
n_customers = sales_f['Customer_Name'].nunique()
n_orders = sales_f['Order_ID'].nunique()

cust_rev = sales_f.groupby('Customer_Name')['Revenue'].sum().values
if len(cust_rev) > 1 and cust_rev.sum() > 0:
    x_asc = np.sort(np.asarray(cust_rev, dtype=float))
    n_c = len(x_asc)
    idx = np.arange(1, n_c + 1)
    gini = (2 * np.sum(idx * x_asc)) / (n_c * x_asc.sum()) - (n_c + 1) / n_c
    cum_rev_asc = np.cumsum(x_asc) / x_asc.sum()
    idx_20_bottom = np.searchsorted(cum_rev_asc, 0.20) + 1
    top_share80 = 1.0 - (idx_20_bottom / n_c)
else:
    gini = 0.0
    top_share80 = 0.0
    cum_rev_asc = np.array([1.0])

freq = sales_f.groupby('Customer_Name')['Order_ID'].nunique()
share1 = (freq == 1).mean() if len(freq) > 0 else 0

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Выручка США", f"{total_revenue:,.0f} $", f"Прибыль: {total_profit:,.0f} $")
c2.metric("Клиентов / Заказов", f"{n_customers:,} / {n_orders:,}")
c3.metric("Индекс Gini", f"{gini:.3f}", help="0 = полное равенство, 1 = максимальная концентрация (в 2.4: 0.554)")
c4.metric("Топ-клиенты (80% кассы)", f"{top_share80*100:.1f}%", help="Доля наиболее доходных клиентов, дающих 80% выручки (в 2.4: 40.4%)")
c5.metric("Доля однократных", f"{share1*100:.1f}%", help="Клиенты с 1 заказом (в 2.4: 72.0%)")

st.divider()

tab1, tab2, tab3, tab4 = st.tabs([
    "Гипотезы H1–H5",
    "RFM-сегментация (PCA)",
    "ML и Прогноз США (SARIMA)",
    "Бенчмарки (п.2.5)"
])

with tab1:
    st.markdown("### H1: Временные паттерны и сезонные индексы США")
    col_h1_1, col_h1_2 = st.columns([2, 1])
    with col_h1_1:
        h1_data = sales_f.groupby('Month')['Revenue'].sum().reset_index().sort_values('Month')
        h1_data['Seasonal_Index'] = h1_data['Revenue'] / h1_data['Revenue'].mean()
        fig_h1 = px.bar(
            h1_data, x='Month', y='Revenue',
            title="Выручка и сезонный индекс по месяцам (US Product Sales)",
            labels={'Month': 'Месяц', 'Revenue': 'Выручка, $', 'Seasonal_Index': 'Индекс'},
            color='Seasonal_Index', color_continuous_scale='Blues',
            hover_data={'Seasonal_Index': ':.2f'},
            text_auto='.2s'
        )
        fig_h1.update_xaxes(type='category')
        fig_h1.update_layout(bargap=0.3)
        st.plotly_chart(fig_h1, use_container_width=True)
    with col_h1_2:
        st.info(
            "**Вывод по H1 (Подтверждается):**\n\n"
            "* **Официальная розница США MRTS (69 мес.):** пик в декабре (индекс **1.11**), спад в феврале (**0.88**).\n"
            "* **US Product Sales (2023–2024):** пик в ноябре (**2.30**), спад в феврале (**0.48**).\n"
            "* **Корреляции Спирмена (США):**\n"
            "  - Розница MRTS vs E-commerce США: **ρ = 0.920 (p < 0.0001)**;\n"
            "  - Розница MRTS vs ВВП США (XML): **ρ = 0.821 (p < 0.0001)**;\n"
            "  - Розница MRTS vs Безработица США: **ρ = -0.491 (p < 0.0001)**."
        )

    st.divider()

    col_h2, col_h5 = st.columns(2)
    with col_h2:
        st.markdown("### H2: Кривая Лоренца (Рис. 2.5)")
        n_l = len(cum_rev_asc)
        x_lorenz = np.concatenate(([0.0], np.arange(1, n_l + 1) / n_l))
        y_lorenz = np.concatenate(([0.0], cum_rev_asc))

        fig_h2 = go.Figure()
        fig_h2.add_trace(go.Scatter(x=x_lorenz, y=y_lorenz, mode='lines', name='Кривая Лоренца', line=dict(color='navy', width=2.5), fill='tonexty'))
        fig_h2.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode='lines', name='Абсолютное равенство', line=dict(dash='dash', color='gray')))
        fig_h2.add_hline(y=0.2, line_dash="dot", line_color="crimson")
        fig_h2.add_vline(x=1 - top_share80, line_dash="dot", line_color="crimson", annotation_text=f"Топ-{top_share80*100:.1f}% дают 80%")
        fig_h2.update_layout(
            title=f"Кривая Лоренца концентрации выручки США (Gini = {gini:.3f})",
            xaxis_title="Накопленная доля клиентов (от бедных к богатым)",
            yaxis_title="Накопленная доля выручки"
        )
        st.plotly_chart(fig_h2, use_container_width=True)

    with col_h5:
        st.markdown("### H5: Частота заказов на клиента")
        freq_hist = freq.value_counts().sort_index().reset_index()
        freq_hist.columns = ['orders', 'count']
        fig_h5 = px.bar(
            freq_hist[freq_hist['orders'] <= 15],
            x='orders', y='count',
            title=f"Распределение заказов (однократных = {share1*100:.1f}%, отток по месяцам χ² = 4565.2, p < 0.0001)",
            labels={'orders': 'Число заказов', 'count': 'Клиентов'},
            color_discrete_sequence=['teal']
        )
        fig_h5.add_vline(x=freq.mean(), line_dash="dash", line_color="red", annotation_text=f"Среднее: {freq.mean():.2f}")
        st.plotly_chart(fig_h5, use_container_width=True)

    st.divider()

    st.markdown("### H3: Спрос по макрорегионам США и дням недели")
    col_h3_1, col_h3_2 = st.columns(2)
    with col_h3_1:
        reg_avg = sales_f.groupby('Region')['Revenue'].agg(['mean', 'median', 'sum', 'count']).reset_index()
        fig_h3_reg = px.bar(
            reg_avg, x='Region', y='mean',
            title="Средний чек по макрорегионам США (Kruskal-Wallis H = 1653.1, p < 0.0001)",
            labels={'Region': 'Макрорегион США', 'mean': 'Средний чек, $', 'count': 'Заказов'},
            hover_data=['median', 'sum', 'count'],
            color='Region',
            text_auto='.1f'
        )
        fig_h3_reg.update_layout(showlegend=False)
        st.plotly_chart(fig_h3_reg, use_container_width=True)

    with col_h3_2:
        dow_map = {0: 'Пн', 1: 'Вт', 2: 'Ср', 3: 'Чт', 4: 'Пт', 5: 'Сб', 6: 'Вс'}
        dow_orders = sales_f.groupby('DayOfWeek')['Order_ID'].nunique().reset_index()
        dow_orders['day_name'] = dow_orders['DayOfWeek'].map(dow_map)
        fig_h3_dow = px.bar(
            dow_orders, x='day_name', y='Order_ID',
            title="Число заказов по дням недели (чек по дням: Kruskal p = 0.755 — равномерно)",
            labels={'day_name': 'День недели', 'Order_ID': 'Количество заказов'},
            color_discrete_sequence=['#2b5c8f']
        )
        st.plotly_chart(fig_h3_dow, use_container_width=True)

    st.divider()

    st.markdown("### H4: Сезонность товарных подкатегорий США")
    pivot = sales_f.pivot_table(index='Sub_Category', columns='Month', values='Revenue', aggfunc='sum', fill_value=0)
    pivot_share = pivot.div(pivot.sum(axis=1), axis=0)
    cv = (pivot_share.std(axis=1) / pivot_share.mean(axis=1)).sort_values(ascending=True)

    col_h4_1, col_h4_2 = st.columns([3, 2])
    with col_h4_1:
        fig_h4 = px.imshow(
            pivot_share,
            aspect='auto',
            title="Доля месяца в выручке подкатегории (квартальный Kruskal-Wallis p < 0.0001 во всех группах)",
            labels=dict(x="Месяц", y="Подкатегория", color="Доля"),
            color_continuous_scale='YlOrRd'
        )
        st.plotly_chart(fig_h4, use_container_width=True)

    with col_h4_2:
        cv_df = cv.reset_index()
        cv_df.columns = ['Sub_Category', 'CV']
        fig_cv = px.bar(
            cv_df, x='CV', y='Sub_Category', orientation='h',
            title="Коэффициент вариации (CV) помесячного спроса",
            labels={'CV': 'CV (ст. откл. / среднее)', 'Sub_Category': ''},
            color='CV', color_continuous_scale='OrRd',
            text_auto='.2f'
        )
        st.plotly_chart(fig_cv, use_container_width=True)

with tab2:
    st.markdown("### RFM-кластеризация клиентов США (KMeans, k = 4, PCA-проекция)")
    snap = sales_f['Order_Date'].max() + pd.Timedelta(days=1)
    rfm = sales_f.groupby('Customer_Name').agg(
        Recency=('Order_Date', lambda s: (snap - s.max()).days),
        Frequency=('Order_ID', 'nunique'),
        Monetary=('Revenue', 'sum')
    ).reset_index()
    rfm = rfm[(rfm['Recency'] >= 0) & (rfm['Frequency'] > 0) & (rfm['Monetary'] > 0)]

    if len(rfm) >= 4:
        X = rfm[['Recency', 'Frequency', 'Monetary']].values
        X_log = np.log1p(X)
        X_scaled = StandardScaler().fit_transform(X_log)

        km = KMeans(n_clusters=4, random_state=42, n_init=10)
        rfm['cluster'] = km.fit_predict(X_scaled)

        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(X_scaled)
        rfm['PC1'] = coords[:, 0]
        rfm['PC2'] = coords[:, 1]
        centers_pca = pca.transform(km.cluster_centers_)

        prof = rfm.groupby('cluster').agg(
            n=('Customer_Name', 'count'),
            Recency=('Recency', 'mean'),
            Frequency=('Frequency', 'mean'),
            Monetary=('Monetary', 'mean'),
            Total_Rev=('Monetary', 'sum')
        )

        sorted_by_money = prof.sort_values('Monetary', ascending=False).index.tolist()
        seg_names = {
            sorted_by_money[0]: 'VIP-ядро',
            sorted_by_money[1]: 'Активные'
        }
        low_c = sorted_by_money[2:]
        if prof.loc[low_c[0], 'Recency'] < prof.loc[low_c[1], 'Recency']:
            seg_names[low_c[0]] = 'Новые'
            seg_names[low_c[1]] = 'Разовые / спящие'
        else:
            seg_names[low_c[1]] = 'Новые'
            seg_names[low_c[0]] = 'Разовые / спящие'

        rfm['Сегмент'] = rfm['cluster'].map(seg_names)
        prof['Сегмент'] = prof.index.map(seg_names)
        prof['Доля клиентов, %'] = (prof['n'] / prof['n'].sum() * 100).round(1)
        prof['Доля выручки, %'] = (prof['Total_Rev'] / prof['Total_Rev'].sum() * 100).round(1)

        col_rfm_1, col_rfm_2 = st.columns([3, 2])
        with col_rfm_1:
            rfm_sample = rfm.sample(n=min(5000, len(rfm)), random_state=42)
            fig_rfm = px.scatter(
                rfm_sample, x='PC1', y='PC2', color='Сегмент',
                title=f"Рисунок 2.6. RFM-кластеры в PCA-проекции (дисперсия: {pca.explained_variance_ratio_.sum()*100:.1f}%)",
                labels={
                    'PC1': f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)',
                    'PC2': f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)'
                },
                hover_data=['Customer_Name', 'Recency', 'Frequency', 'Monetary'],
                color_discrete_map={
                    'VIP-ядро': '#1f77b4',
                    'Активные': '#2ca02c',
                    'Новые': '#ff7f0e',
                    'Разовые / спящие': '#d62728'
                }
            )
            for cid in sorted_by_money:
                fig_rfm.add_trace(go.Scatter(
                    x=[centers_pca[cid, 0]], y=[centers_pca[cid, 1]],
                    mode='markers', marker=dict(symbol='x', size=14, color='black', line=dict(width=2)),
                    name=f"Центр: {seg_names[cid]}", showlegend=False
                ))
            st.plotly_chart(fig_rfm, use_container_width=True)

        with col_rfm_2:
            st.markdown("#### Профиль RFM-сегментов")
            disp_prof = prof[['Сегмент', 'n', 'Доля клиентов, %', 'Доля выручки, %', 'Recency', 'Frequency', 'Monetary']].copy()
            disp_prof = disp_prof.sort_values('Monetary', ascending=False).round({'Recency': 1, 'Frequency': 2, 'Monetary': 1})
            st.dataframe(disp_prof, hide_index=True, use_container_width=True)

            fig_pie = px.pie(
                disp_prof, values='Доля выручки, %', names='Сегмент',
                title="Вклад сегментов в общую выручку США",
                hole=0.4
            )
            st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("Недостаточно клиентов для построения 4 кластеров при текущих фильтрах.")

with tab3:
    st.markdown("### Результаты машинного обучения и прогнозирования (п.2.4)")
    col_ml1, col_ml2 = st.columns(2)
    with col_ml1:
        st.markdown("#### ML-1: Классификация тональности (Amazon Reviews)")
        st.caption("Признаки: TF-IDF (10 000 слов) → TruncatedSVD (100 компонент), 21 055 отзывов.")
        ml1_df = pd.DataFrame([
            {'Модель': 'LogisticRegression', 'Accuracy': 0.770, 'F1-macro': 0.623, 'F1-weighted': 0.824, 'Обучение, сек': 0.66},
            {'Модель': 'LinearSVC (лучшая)', 'Accuracy': 0.880, 'F1-macro': 0.633, 'F1-weighted': 0.874, 'Обучение, сек': 1.54},
            {'Модель': 'RandomForest', 'Accuracy': 0.858, 'F1-macro': 0.578, 'F1-weighted': 0.842, 'Обучение, сек': 8.64},
        ])
        st.dataframe(ml1_df, hide_index=True, use_container_width=True)
        st.success("Выбор для продакшена: LinearSVC — Accuracy 88,0%, F1-macro 0,633 и время инференса 0,002 сек.")

    with col_ml2:
        st.markdown("#### ML-2: Прогноз оборота розницы США на 12 мес. вперёд")
        st.caption("Модель SARIMA(1,1,1)(1,1,1,12) по 69-месячному ряду U.S. Census Bureau MRTS (2019-01 — 2024-09).")
        ml2_df = pd.DataFrame([
            {'Модель прогноза': 'SARIMA(1,1,1)(1,1,1,12)', 'R² (валидация)': 0.895, 'MAPE (%)': '1.47%', 'RMSE (млн $)': 11557, 'Горизонт': '12 мес. (2024-10 — 2025-09)'},
        ])
        st.dataframe(ml2_df, hide_index=True, use_container_width=True)
        st.info("Вывод: модель SARIMA прогнозирует сезонный пик розницы США в декабре 2024 г. (766 453 млн $) и плановую коррекцию в январе–феврале 2025 г. (~643 000 млн $).")

    st.divider()

    st.markdown("### Реальный прогноз розничного оборота США на 12 месяцев вперёд (95% ДИ)")
    ts_df = fact[['YearMonth', 'mrts_retail_unadj']].dropna().sort_values('YearMonth').reset_index(drop=True)
    ts_df['date'] = pd.to_datetime(ts_df['YearMonth'] + '-01')
    y_series = pd.Series(ts_df['mrts_retail_unadj'].values, index=pd.DatetimeIndex(ts_df['date'], freq='MS'))

    sarima_full = SARIMAX(
        y_series,
        order=(1, 1, 1),
        seasonal_order=(1, 1, 1, 12),
        enforce_stationarity=False,
        enforce_invertibility=False
    ).fit(disp=False)
    fc_obj = sarima_full.get_forecast(steps=12)
    fc_mean = fc_obj.predicted_mean
    fc_ci = fc_obj.conf_int(alpha=0.05)

    col_fc1, col_fc2 = st.columns([3, 2])
    with col_fc1:
        fig_fc = go.Figure()
        fig_fc.add_trace(go.Scatter(
            x=y_series.index, y=y_series.values,
            name='Факт MRTS США (2019–2024)', mode='lines+markers', line=dict(color='steelblue', width=2)
        ))
        fig_fc.add_trace(go.Scatter(
            x=fc_mean.index, y=fc_mean.values,
            name='Прогноз SARIMA (2024-10 — 2025-09)', mode='lines+markers', line=dict(color='crimson', width=2.5)
        ))
        fig_fc.add_trace(go.Scatter(
            x=list(fc_mean.index) + list(fc_mean.index[::-1]),
            y=list(fc_ci.iloc[:, 1].values) + list(fc_ci.iloc[:, 0].values[::-1]),
            fill='toself', fillcolor='rgba(220, 20, 60, 0.15)',
            line=dict(color='rgba(255,255,255,0)'), name='95% доверительный интервал'
        ))
        fig_fc.update_layout(
            title="Фактический оборот розницы США и прогноз на 12 месяцев вперёд (млн $)",
            xaxis_title="Месяц", yaxis_title="Оборот розницы США, млн $"
        )
        st.plotly_chart(fig_fc, use_container_width=True)

    with col_fc2:
        fc_table = pd.DataFrame({
            'Месяц': fc_mean.index.strftime('%Y-%m'),
            'Прогноз (млн $)': fc_mean.values.round(1),
            'Ниж. 95% ДИ': fc_ci.iloc[:, 0].values.round(1),
            'Верх. 95% ДИ': fc_ci.iloc[:, 1].values.round(1),
        })
        st.dataframe(fc_table, hide_index=True, use_container_width=True)

    with st.expander("Показать интегрированную витрину fact_monthly_usa (69 месяцев США)"):
        st.dataframe(fact, use_container_width=True)

with tab4:
    st.markdown("### Сравнительная оценка методов с замерами времени (п.2.5)")
    col_b1, col_b2 = st.columns(2)
    with col_b1:
        load_bench = pd.DataFrame([
            {'Формат / Метод': 'XLSX (openpyxl)', 'Время, сек': 62.03},
            {'Формат / Метод': 'CSV (pandas.read_csv)', 'Время, сек': 0.41},
            {'Формат / Метод': 'Parquet (pandas.read_parquet)', 'Время, сек': 0.25},
        ])
        fig_b1 = px.bar(
            load_bench, x='Формат / Метод', y='Время, сек',
            title="Скорость загрузки US Product Sales (200 000 строк)",
            color='Формат / Метод', text_auto='.2f'
        )
        fig_b1.update_layout(showlegend=False)
        st.plotly_chart(fig_b1, use_container_width=True)

    with col_b2:
        agg_bench = pd.DataFrame([
            {'Метод агрегации': 'pandas groupby (in-memory)', 'Время, сек': 0.06},
            {'Метод агрегации': 'SQLite (только SQL-запрос)', 'Время, сек': 0.40},
            {'Метод агрегации': 'SQLite (загрузка в БД + запрос)', 'Время, сек': 2.79},
        ])
        fig_b2 = px.bar(
            agg_bench, x='Метод агрегации', y='Время, сек',
            title="Скорость месячной агрегации (pandas vs SQLite)",
            color='Метод агрегации', text_auto='.2f'
        )
        fig_b2.update_layout(showlegend=False)
        st.plotly_chart(fig_b2, use_container_width=True)

    st.success(
        "Итоговая архитектура продакшена (п.2.5): Parquet + pandas + LinearSVC + SARIMA.\n"
        "Переход с XLSX на Parquet ускорил чтение данных в 248 раз (с 62,03 сек до 0,25 сек) и сжал файл на диске в 2,4 раза (до 5,71 МБ)."
    )

st.caption("Данные: US Product Sales (2023–2024), U.S. Census Bureau MRTS (2019–2024), World Bank USA (XML), Amazon Reviews. Выполнено по п.2.2–2.6.")
