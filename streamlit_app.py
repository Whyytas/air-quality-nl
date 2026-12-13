"""Air quality in the Netherlands: Air Pollutant Index dashboard (Streamlit).

ASSIST Big Data Challenge, team NL. Charts and data live in charts.py;
forecasts and backtests are precomputed by forecast_pipeline.py (Prophet).
"""
import streamlit as st

import charts as c

st.set_page_config(page_title="Air quality in the Netherlands", page_icon="🌬️", layout="wide")
st.markdown(f"<style>{c.CSS} [data-testid='stMainBlockContainer']{{padding-top:2.5rem}}</style>",
            unsafe_allow_html=True)


def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Filters")
    city = st.selectbox("City", c.CITIES, index=c.CITIES.index("Amsterdam"))
    years = st.pills("Years", c.YEARS, selection_mode="multi", default=c.YEARS) or c.YEARS
    measure = st.radio("Measure", list(c.MEASURES), index=0)
    st.caption("API = MAX(PM10, PM2.5, NO2, O3, SO2, CO). Years and measure apply to the history tabs; "
               "forecast and backtesting use all data.")

st.title("Air quality in the Netherlands")
st.markdown(f"**Air Pollutant Index (API) dashboard** · daily air pollution in {len(c.CITIES)} Dutch cities, "
            f"{c.YEARS[0]}–{c.YEARS[-1]}: when is it worst, what drives it, and what will next week look like?")

tabs = st.tabs(["Overview", "Months & weekdays", "Time series", "Pollutants", "Weather", "Compare cities",
                "Forecast (7 days)", "Backtesting", "About"])

with tabs[0]:
    st.markdown(c.kpis(city, years, measure), unsafe_allow_html=True)
    show(c.calendar(city, years, measure))

with tabs[1]:
    by_month, by_weekday, heat = c.patterns(city, years, measure)
    left, right = st.columns(2)
    with left:
        show(by_month)
    with right:
        show(by_weekday)
    show(heat)

with tabs[2]:
    show(c.timeseries(city, years, measure))

with tabs[3]:
    dominant, monthly = c.pollutants(city, years)
    left, right = st.columns(2)
    with left:
        show(dominant)
    with right:
        show(monthly)

with tabs[4]:
    wlabel = st.radio("Weather variable", list(c.WEATHER), index=1, horizontal=True)
    scatter, corr, coef = c.weather(city, years, wlabel)
    left, right = st.columns([3, 2])
    with left:
        show(scatter)
    with right:
        show(corr)
        st.caption("Prophet weather coefficients: API change per +1 unit, other things equal")
        if coef is not None:
            st.dataframe(coef, hide_index=True, width="stretch")

with tabs[5]:
    bars, heat = c.compare(city, years, measure)
    left, right = st.columns(2)
    with left:
        show(bars)
    with right:
        show(heat)

with tabs[6]:
    fc_fig, fc_tab, comp, hol = c.forecast(city)
    show(fc_fig)
    st.caption("7-day forecast (multivariate Prophet, ex-ante weather)")
    st.dataframe(fc_tab, hide_index=True, width="stretch")
    show(comp)
    show(hol)

with tabs[7]:
    st.markdown(f"Can the forecast be trusted? Each model was tested {c.N_FOLDS} times on 7 days it had not seen. "
                "**Ex-post** uses the real weather of those days (optimistic); **ex-ante** uses forecast weather "
                "(what you get in practice). **Naive** repeats the last observed value — a model must beat it to be useful.")
    a, b, d = st.columns(3)
    with a:
        metric = st.radio("Error measure", c.METRICS, horizontal=True)
    with b:
        model = st.selectbox("Model shown on the timeline", c.MODELS, index=2)
    with d:
        fold = st.slider("Backtest window", 1, c.N_FOLDS, c.N_FOLDS)
    table, bar, timeline, detail = c.backtest(city, metric, model, fold)
    left, right = st.columns(2)
    with left:
        st.caption("Mean error over all backtests (this city)")
        st.dataframe(table, hide_index=True, width="stretch")
    with right:
        show(bar)
    show(timeline)
    show(detail)

with tabs[8]:
    st.markdown(c.ABOUT)
