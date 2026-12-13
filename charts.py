"""Data and charts for the Air quality in the Netherlands dashboard (ASSIST Big Data Challenge, team NL).

API = MAX(PM10, PM2.5, NO2, O3, SO2, CO) of daily city-median AQI sub-indices (US EPA scale).
Data: WAQI COVID-19 open dataset (aqicn.org/data-platform/covid19), 2020-2025, 11 Dutch cities.
Forecasts and backtesting are precomputed by forecast_pipeline.py (Prophet).
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from pathlib import Path

# ---------------------------------------------------------------- data
HERE = Path(__file__).parent
DAILY = pd.read_csv(HERE / "nl_daily.csv", parse_dates=["Date"])
FC = pd.read_csv(HERE / "forecast.csv", parse_dates=["ds"])
BT = pd.read_csv(HERE / "backtest_predictions.csv", parse_dates=["ds", "Origin"])
MET = pd.read_csv(HERE / "backtest_metrics.csv")
COEF = pd.read_csv(HERE / "regressor_coefficients.csv")
HOL = pd.read_csv(HERE / "holiday_effects.csv")

CITIES = sorted(DAILY.City.unique())
YEARS = sorted(DAILY.Date.dt.year.unique().tolist())
MEASURES = {"API (overall index)": "API", "PM2.5": "pm25", "PM10": "pm10", "O3 (ozone)": "o3",
            "NO2": "no2"}
POLL_NAMES = {"pm25": "PM2.5", "pm10": "PM10", "o3": "O3", "no2": "NO2", "so2": "SO2", "co": "CO"}
WEATHER = {"Temperature (°C)": "temperature", "Wind speed (m/s)": "wind_speed",
           "Humidity (%)": "humidity", "Pressure (hPa)": "pressure"}
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
WDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
MODELS = ["Prophet univariate", "Prophet multivariate (ex-post)", "Prophet multivariate (ex-ante)", "Naive"]
METRICS = ["RMSE", "MdAE", "MAPE", "sMAPE"]
N_FOLDS = int(BT.Fold.max())

# colours: categorical slots in fixed order, one-hue sequential ramp, status colours for AQI bands
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "yellow": "#f2a600",
     "magenta": "#ee7fac", "green": "#008a17", "gray": "#9c9c9c", "ink": "#191919", "ink2": "#666666"}
POLL_COL = {"pm25": C["blue"], "o3": C["orange"], "pm10": C["aqua"], "no2": C["yellow"],
            "so2": C["magenta"], "co": C["green"]}
MODEL_COL = {MODELS[0]: C["blue"], MODELS[1]: C["orange"], MODELS[2]: C["aqua"], MODELS[3]: C["gray"]}
SEQ = [[0, "#eaf3fe"], [0.25, "#9dc8f7"], [0.5, "#519ced"], [0.75, "#2370cd"], [1, "#0e3d7e"]]
DIV = [[0, "#1b64be"], [0.5, "#efefef"], [1, "#dc3c3d"]]
BANDS = [(0, 50, "Good", "#0aac23"), (50, 100, "Moderate", "#fbb315"),
         (100, 150, "Unhealthy for sensitive groups", "#f18a59"), (150, 200, "Unhealthy", "#dc3c3d")]


def category(v):
    if pd.isna(v):
        return ""
    for lo, hi, name, _ in BANDS:
        if v <= hi:
            return name
    return "Very unhealthy"


def style(fig, height=380, legend=True, title=None):
    top = (40 if title else 15) + (45 if legend else 0)
    fig.update_layout(template="plotly_white", height=height, margin=dict(l=50, r=20, t=top, b=40),
                      font=dict(family="Inter, Arial, sans-serif", size=12, color=C["ink"]),
                      title=dict(text=title, font=dict(size=14), x=0.01, y=1, yref="container", yanchor="top",
                                 pad=dict(t=12)) if title else None,
                      showlegend=legend, hoverlabel=dict(bgcolor="white", font_size=12),
                      legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="left", x=0, traceorder="normal"))
    fig.update_xaxes(showgrid=False, linecolor="#d0d0d0", ticks="outside", tickcolor="#d0d0d0")
    fig.update_yaxes(gridcolor="#eeeeee", zeroline=False)
    return fig


def subset(city, years):
    years = years or YEARS
    d = DAILY[(DAILY.City == city) & DAILY.Date.dt.year.isin(years)].copy()
    d["Month"] = d.Date.dt.month
    d["Weekday"] = d.Date.dt.dayofweek
    return d


def empty(msg="No data for this selection"):
    fig = go.Figure()
    fig.add_annotation(text=msg, showarrow=False, font=dict(size=14, color=C["ink2"]))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    return style(fig, 250, False)


# ---------------------------------------------------------------- overview
def kpis(city, years, mlabel):
    col = MEASURES[mlabel]
    d = subset(city, years).dropna(subset=[col])
    if d.empty:
        return "<p>No data for this selection.</p>"
    bym = d.groupby("Month")[col].mean()
    byw = d.groupby("Weekday")[col].mean()
    a = d.dropna(subset=["API"])
    dom = a.Dominant.value_counts(normalize=True)
    cards = [
        ("Average " + mlabel.split(" (")[0], f"{d[col].mean():.1f}", f"median {d[col].median():.1f}"),
        ("Most polluted month", MONTHS[bym.idxmax() - 1], f"avg {bym.max():.1f} · cleanest {MONTHS[bym.idxmin() - 1]} ({bym.min():.1f})"),
        ("Most polluted weekday", WDAYS[byw.idxmax()], f"avg {byw.max():.1f} · cleanest {WDAYS[byw.idxmin()]} ({byw.min():.1f})"),
        ("Days above 50 (Moderate+)", f"{100 * (d[col] > 50).mean():.0f}%", f"above 100: {100 * (d[col] > 100).mean():.1f}%"),
        ("Main pollutant", POLL_NAMES.get(dom.index[0], "–") if len(dom) else "–",
         f"sets the API on {100 * dom.iloc[0]:.0f}% of days" if len(dom) else ""),
        ("Days with data", f"{len(d):,}", f"{min(d.Date).date()} → {max(d.Date).date()}"),
    ]
    html = "".join(f"<div class='kpi'><div class='kl'>{t}</div><div class='kv'>{v}</div><div class='ks'>{s}</div></div>"
                   for t, v, s in cards)
    return f"<div class='kpis'>{html}</div>"


def calendar(city, years, mlabel):
    col = MEASURES[mlabel]
    d = subset(city, years)
    ys = sorted(d.Date.dt.year.unique())
    if not ys:
        return empty()
    zmax = float(np.nanpercentile(DAILY[col], 99))
    fig = make_subplots(rows=len(ys), cols=1, subplot_titles=[str(y) for y in ys], vertical_spacing=0.06)
    for i, y in enumerate(ys, 1):
        days = pd.DataFrame({"Date": pd.date_range(f"{y}-01-01", f"{y}-12-31")})
        g = days.merge(d[["Date", col]], on="Date", how="left")
        start = g.Date.iloc[0].dayofweek
        g["week"] = (g.Date.dt.dayofyear - 1 + start) // 7
        g["wd"] = g.Date.dt.dayofweek
        z = np.full((7, g.week.max() + 1), np.nan)
        txt = np.full(z.shape, "", dtype=object)
        for r in g.itertuples():
            z[r.wd, r.week] = getattr(r, col)
            txt[r.wd, r.week] = f"{r.Date:%a %d %b %Y}<br>{mlabel.split(' (')[0]}: " + (
                "no data" if pd.isna(getattr(r, col)) else f"{getattr(r, col):.0f}")
        fig.add_trace(go.Heatmap(z=z, text=txt, hoverinfo="text", colorscale=SEQ, zmin=0, zmax=zmax,
                                 xgap=2, ygap=2, showscale=(i == 1),
                                 colorbar=dict(title=mlabel.split(" (")[0], len=0.6, thickness=12)), row=i, col=1)
        firsts = g.groupby(g.Date.dt.month).week.min()
        fig.update_xaxes(tickvals=firsts.values, ticktext=MONTHS, showgrid=False, row=i, col=1)
        fig.update_yaxes(tickvals=[0, 2, 4, 6], ticktext=["Mon", "Wed", "Fri", "Sun"], autorange="reversed",
                         showgrid=False, row=i, col=1)
    style(fig, 120 + 150 * len(ys), False, f"Daily {mlabel.split(' (')[0]} calendar · {city}")
    fig.update_layout(plot_bgcolor="white")
    return fig


# ---------------------------------------------------------------- patterns
def box_by(d, col, key, labels, mlabel, title):
    fig = go.Figure()
    for k, lab in enumerate(labels):
        v = d.loc[d[key] == (k + 1 if key == "Month" else k), col].dropna()
        fig.add_trace(go.Box(y=v, name=lab, marker_color=C["blue"], line_width=1.5, boxmean=True,
                             boxpoints=False, hovertemplate=f"{lab}<br>%{{y:.1f}}<extra></extra>"))
    style(fig, 360, False, title)
    fig.update_yaxes(title=mlabel.split(" (")[0])
    return fig


def patterns(city, years, mlabel):
    col = MEASURES[mlabel]
    d = subset(city, years).dropna(subset=[col])
    if d.empty:
        return empty(), empty(), empty()
    f1 = box_by(d, col, "Month", MONTHS, mlabel, f"By month · {city} (box = quartiles, dashed = mean)")
    f2 = box_by(d, col, "Weekday", WDAYS, mlabel, f"By weekday · {city}")
    p = d.pivot_table(index="Weekday", columns="Month", values=col, aggfunc="mean").reindex(index=range(7), columns=range(1, 13))
    fig = go.Figure(go.Heatmap(z=p.values, x=MONTHS, y=WDAYS, colorscale=SEQ, xgap=2, ygap=2,
                               text=np.round(p.values, 0), texttemplate="%{text:.0f}", textfont=dict(size=10),
                               hovertemplate="%{y} in %{x}: %{z:.1f}<extra></extra>",
                               colorbar=dict(title="mean", thickness=12)))
    style(fig, 330, False, f"Mean {mlabel.split(' (')[0]} by month and weekday · {city}")
    fig.update_yaxes(autorange="reversed", showgrid=False)
    return f1, f2, fig


# ---------------------------------------------------------------- time series
def timeseries(city, years, mlabel):
    col = MEASURES[mlabel]
    d = subset(city, years).set_index("Date")[col].asfreq("D")
    if d.dropna().empty:
        return empty()
    roll = d.rolling(30, min_periods=10, center=True).mean()
    fig = go.Figure()
    ymax = max(110, float(d.max()) * 1.05)
    for lo, hi, name, colr in BANDS:
        if lo < ymax:
            fig.add_hrect(y0=lo, y1=min(hi, ymax), fillcolor=colr, opacity=0.08, line_width=0)
            fig.add_annotation(x=1.005, xref="paper", y=(lo + min(hi, ymax)) / 2, text=name.replace(" for ", "<br>for "),
                               showarrow=False, xanchor="left", align="left", font=dict(size=10, color=C["ink2"]))
    fig.add_trace(go.Scatter(x=d.index, y=d, mode="lines", name="Daily", line=dict(color="#84b9f3", width=1),
                             hovertemplate="%{x|%a %d %b %Y}: %{y:.0f}<extra>daily</extra>"))
    fig.add_trace(go.Scatter(x=roll.index, y=roll, mode="lines", name="30-day average",
                             line=dict(color="#0f4a96", width=2),
                             hovertemplate="%{x|%d %b %Y}: %{y:.1f}<extra>30-day avg</extra>"))
    style(fig, 450, True, f"{mlabel.split(' (')[0]} over time · {city} (shaded = US EPA AQI categories)")
    fig.update_layout(margin_r=110)
    fig.update_yaxes(title=mlabel.split(" (")[0], range=[0, ymax])
    fig.update_xaxes(rangeslider_visible=True, rangeselector=dict(x=1, xanchor="right", y=1.03, yanchor="bottom", buttons=[
        dict(count=1, label="1m", step="month", stepmode="backward"),
        dict(count=6, label="6m", step="month", stepmode="backward"),
        dict(count=1, label="YTD", step="year", stepmode="todate"),
        dict(count=1, label="1y", step="year", stepmode="backward"), dict(step="all")]))
    return fig


# ---------------------------------------------------------------- pollutants
def pollutants(city, years):
    d = subset(city, years)
    a = d.dropna(subset=["API"])
    if a.empty:
        return empty(), empty()
    share = (a.groupby("Month").Dominant.value_counts(normalize=True).unstack().fillna(0) * 100)
    f1 = go.Figure()
    for p in ["pm25", "o3", "pm10", "no2"]:
        if p in share:
            f1.add_trace(go.Bar(x=[MONTHS[m - 1] for m in share.index], y=share[p], name=POLL_NAMES[p],
                                marker=dict(color=POLL_COL[p], line=dict(color="white", width=1)),
                                hovertemplate=f"{POLL_NAMES[p]} %{{x}}: %{{y:.0f}}% of days<extra></extra>"))
    style(f1, 360, True, f"Which pollutant sets the API? Share of days by month · {city}")
    f1.update_layout(barmode="stack", bargap=0.25)
    f1.update_yaxes(title="% of days", range=[0, 100])
    mm = d.groupby("Month")[["pm25", "pm10", "o3", "no2"]].mean()
    f2 = go.Figure()
    for p in ["pm25", "o3", "pm10", "no2"]:
        f2.add_trace(go.Scatter(x=[MONTHS[m - 1] for m in mm.index], y=mm[p], name=POLL_NAMES[p], mode="lines+markers",
                                line=dict(color=POLL_COL[p], width=2), marker=dict(size=8, line=dict(color="white", width=2)),
                                hovertemplate=f"{POLL_NAMES[p]} %{{x}}: %{{y:.1f}}<extra></extra>"))
    style(f2, 360, True, f"Monthly mean sub-index per pollutant · {city}")
    f2.update_yaxes(title="AQI sub-index (US EPA)")
    return f1, f2


# ---------------------------------------------------------------- weather
def spearman(x, y):
    """Spearman rank correlation without scipy: Pearson correlation of the ranks."""
    xy = pd.concat([x, y], axis=1).dropna()
    return xy.iloc[:, 0].rank().corr(xy.iloc[:, 1].rank())


def weather(city, years, wlabel):
    w = WEATHER[wlabel]
    d = subset(city, years).dropna(subset=["API", w])
    if d.empty:
        return empty(), empty(), None
    f1 = go.Figure(go.Scatter(x=d[w], y=d.API, mode="markers", name="days",
                              marker=dict(size=6, color=C["blue"], opacity=0.25),
                              hovertemplate=f"%{{customdata|%d %b %Y}}<br>{wlabel}: %{{x:.1f}}<br>API: %{{y:.0f}}<extra></extra>",
                              customdata=d.Date))
    bins = pd.qcut(d[w], 12, duplicates="drop")
    b = d.groupby(bins, observed=True).agg(x=(w, "median"), y=("API", "median"))
    f1.add_trace(go.Scatter(x=b.x, y=b.y, mode="lines+markers", name="median by bin",
                            line=dict(color=C["orange"], width=2), marker=dict(size=8, line=dict(color="white", width=2))))
    style(f1, 380, True, f"API vs {wlabel.split(' (')[0].lower()} · {city}")
    f1.update_xaxes(title=wlabel)
    f1.update_yaxes(title="API")
    corr = pd.Series({k: spearman(d.API, d[v]) for k, v in WEATHER.items()}).sort_values()
    f2 = go.Figure(go.Bar(x=corr.values, y=corr.index, orientation="h",
                          marker=dict(color=corr.values, colorscale=DIV, cmin=-0.6, cmax=0.6),
                          text=[f"{v:+.2f}" for v in corr.values], textposition="outside",
                          hovertemplate="%{y}: ρ = %{x:.2f}<extra></extra>"))
    style(f2, 300, False, f"Spearman correlation with API · {city}")
    f2.update_xaxes(range=[-0.7, 0.7], zeroline=True, zerolinecolor="#999", title="ρ")
    cf = COEF[COEF.City == city].copy()
    cf["Weather variable"] = cf.regressor.map({v: k for k, v in WEATHER.items()})
    cf["API change per +1 unit"] = cf.coef.round(2)
    return f1, f2, cf[["Weather variable", "API change per +1 unit"]]


# ---------------------------------------------------------------- compare cities
def compare(city, years, mlabel):
    col = MEASURES[mlabel]
    years = years or YEARS
    d = DAILY[DAILY.Date.dt.year.isin(years)].dropna(subset=[col])
    s = d.groupby("City")[col].mean().sort_values()
    f1 = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h",
                          marker_color=[C["orange"] if c == city else C["blue"] for c in s.index],
                          text=[f"{v:.1f}" for v in s.values], textposition="outside",
                          hovertemplate="%{y}: %{x:.1f}<extra></extra>"))
    style(f1, 420, False, f"Average {mlabel.split(' (')[0]} by city (selected city in orange)")
    f1.update_xaxes(range=[0, s.max() * 1.15])
    p = d.assign(Month=d.Date.dt.month).pivot_table(index="City", columns="Month", values=col, aggfunc="mean")
    p = p.loc[s.index[::-1]]
    f2 = go.Figure(go.Heatmap(z=p.values, x=MONTHS, y=p.index, colorscale=SEQ, xgap=2, ygap=2,
                              text=np.round(p.values, 0), texttemplate="%{text:.0f}", textfont=dict(size=10),
                              hovertemplate="%{y}, %{x}: %{z:.1f}<extra></extra>", colorbar=dict(thickness=12)))
    style(f2, 420, False, f"Monthly mean {mlabel.split(' (')[0]} by city")
    f2.update_yaxes(autorange="reversed")
    return f1, f2


# ---------------------------------------------------------------- forecast
def forecast(city):
    f = FC[FC.City == city]
    start = f.loc[f.is_forecast, "ds"].min()
    win = f[f.ds >= start - pd.Timedelta(days=90)]
    hist, fut = win[~win.is_forecast], win[win.is_forecast]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=list(fut.ds) + list(fut.ds[::-1]), y=list(fut.yhat_upper) + list(fut.yhat_lower[::-1]),
                             fill="toself", fillcolor="rgba(244,114,48,0.15)", line=dict(width=0), mode="lines",
                             name="80% interval", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=hist.ds, y=hist.yhat, mode="lines", name="model fit",
                             line=dict(color=C["blue"], width=1.5, dash="dot"),
                             hovertemplate="%{x|%d %b %Y}: fit %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=hist.ds, y=hist.y, mode="lines+markers", name="observed API",
                             line=dict(color=C["ink"], width=1.5), marker=dict(size=5),
                             hovertemplate="%{x|%d %b %Y}: observed %{y:.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=fut.ds, y=fut.yhat, mode="lines+markers", name="7-day forecast",
                             line=dict(color=C["orange"], width=2.5), marker=dict(size=8, line=dict(color="white", width=2)),
                             hovertemplate="%{x|%a %d %b %Y}: forecast %{y:.0f}<extra></extra>"))
    fig.add_vline(x=start, line=dict(color="#999", dash="dash", width=1))
    style(fig, 420, True, f"API: last 90 days and 7-day forecast · {city}")
    fig.update_yaxes(title="API", rangemode="tozero")

    tab = fut[["ds", "yhat", "yhat_lower", "yhat_upper", "temperature", "wind_speed"]].copy()
    tab.insert(1, "Day", tab.ds.dt.strftime("%a"))
    tab["Category"] = tab.yhat.map(category)
    tab["ds"] = tab.ds.dt.strftime("%Y-%m-%d")
    tab.columns = ["Date", "Day", "Forecast API", "Low (10%)", "High (90%)", "Temp. forecast °C",
                   "Wind forecast m/s", "Category"]
    tab = tab.round(1)

    comp = make_subplots(rows=2, cols=2, subplot_titles=["Trend", "Yearly seasonality", "Weekly seasonality",
                                                         "Weather effect (last 90 days + forecast)"],
                         vertical_spacing=0.18, horizontal_spacing=0.08)
    comp.add_trace(go.Scatter(x=f.ds, y=f.trend, line=dict(color=C["blue"], width=2),
                              hovertemplate="%{x|%b %Y}: %{y:.1f}<extra></extra>"), 1, 1)
    yr = f[f.ds.dt.year == 2024]
    comp.add_trace(go.Scatter(x=yr.ds.dt.strftime("%d %b"), y=yr.yearly, line=dict(color=C["blue"], width=2),
                              hovertemplate="%{x}: %{y:+.1f}<extra></extra>"), 1, 2)
    wk = f.iloc[-21:-14]
    wk = wk.assign(wd=wk.ds.dt.dayofweek).sort_values("wd")
    comp.add_trace(go.Bar(x=[WDAYS[i] for i in wk.wd], y=wk.weekly, marker_color=C["blue"],
                          hovertemplate="%{x}: %{y:+.2f}<extra></extra>"), 2, 1)
    comp.add_trace(go.Scatter(x=win.ds, y=win.extra_regressors_additive, line=dict(color=C["aqua"], width=2),
                              hovertemplate="%{x|%d %b %Y}: %{y:+.1f}<extra></extra>"), 2, 2)
    comp.update_xaxes(tickvals=[f"01 {m}" for m in MONTHS[::2]], ticktext=MONTHS[::2], row=1, col=2)
    style(comp, 540, False, f"What the Prophet model is made of · {city} (API points added to the trend)")
    comp.update_layout(margin_t=80)
    comp.update_annotations(font_size=12)

    h = HOL[HOL.City == city].sort_values("effect")
    hf = go.Figure(go.Bar(x=h.effect, y=h.holiday, orientation="h",
                          marker_color=[C["orange"] if v > 0 else C["blue"] for v in h.effect],
                          text=[f"{v:+.1f}" for v in h.effect], textposition="outside",
                          hovertemplate="%{y}: %{x:+.1f} API<extra></extra>"))
    style(hf, 380, False, f"Holiday effects (Dutch public holidays) · {city}")
    hf.update_xaxes(title="API points vs a normal day", zeroline=True, zerolinecolor="#999",
                    range=[min(h.effect.min() * 1.3, -5), max(h.effect.max() * 1.25, 5)])
    return fig, tab, comp, hf


# ---------------------------------------------------------------- backtesting
def backtest(city, metric, model, fold):
    m = MET[MET.City == city].set_index("Model").loc[MODELS, METRICS].round(1).reset_index()
    table = m.assign(Model=["Univariate", "Multivariate ex-post", "Multivariate ex-ante", "Naive"])
    avg = MET.groupby("Model")[METRICS].mean().loc[MODELS]
    short = ["Prophet<br>univariate", "Prophet multivar.<br>ex-post", "Prophet multivar.<br>ex-ante", "Naive<br>(baseline)"]
    f1 = go.Figure()
    f1.add_trace(go.Bar(x=short, y=m.set_index("Model")[metric], name=city, marker_color=C["blue"],
                        text=[f"{v:.1f}" for v in m.set_index("Model")[metric]], textposition="outside",
                        hovertemplate="%{x}: %{y:.2f}<extra>" + city + "</extra>"))
    f1.add_trace(go.Bar(x=short, y=avg[metric], name="all 11 cities (mean)", marker_color=C["gray"],
                        text=[f"{v:.1f}" for v in avg[metric]], textposition="outside",
                        hovertemplate="%{x}: %{y:.2f}<extra>all cities</extra>"))
    style(f1, 380, True, f"{metric} over {N_FOLDS} backtests of 7 days (lower is better)")
    f1.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08)
    f1.update_yaxes(title=metric + (" (%)" if "MAPE" in metric else " (API points)"),
                    range=[0, 1.18 * max(m[metric].max(), avg[metric].max())])

    b = BT[BT.City == city]
    act = FC[(FC.City == city) & (FC.ds >= b.ds.min() - pd.Timedelta(days=14)) & (~FC.is_forecast)]
    f2 = go.Figure()
    for k, g in b[b.Model == model].groupby("Fold"):
        f2.add_vrect(x0=g.ds.min() - pd.Timedelta(hours=12), x1=g.ds.max() + pd.Timedelta(hours=12),
                     fillcolor="#f47230" if k == fold else "#cccccc", opacity=0.15 if k == fold else 0.12, line_width=0)
    f2.add_trace(go.Scatter(x=act.ds, y=act.y, mode="lines", name="observed API", line=dict(color=C["ink"], width=1.2),
                            hovertemplate="%{x|%d %b %Y}: %{y:.0f}<extra>observed</extra>"))
    for k, g in b[b.Model == model].groupby("Fold"):
        f2.add_trace(go.Scatter(x=g.ds, y=g.pred, mode="lines", name=model, showlegend=bool(k == 1),
                                line=dict(color=MODEL_COL[model], width=2.5),
                                hovertemplate="%{x|%d %b %Y}: %{y:.0f}<extra>backtest " + str(k) + "</extra>"))
    style(f2, 380, True, f"All {N_FOLDS} backtest windows · {model} · {city} (window {fold} highlighted)")
    f2.update_yaxes(title="API", rangemode="tozero")

    g = b[b.Fold == fold]
    f3 = go.Figure()
    a = g[g.Model == MODELS[0]]
    f3.add_trace(go.Scatter(x=a.ds, y=a.actual, mode="lines+markers", name="observed",
                            line=dict(color=C["ink"], width=2), marker=dict(size=8)))
    for mdl in MODELS:
        gm = g[g.Model == mdl]
        f3.add_trace(go.Scatter(x=gm.ds, y=gm.pred, mode="lines+markers", name=mdl,
                                line=dict(color=MODEL_COL[mdl], width=2, dash="dash" if mdl == "Naive" else "solid"),
                                marker=dict(size=8, line=dict(color="white", width=2)),
                                hovertemplate="%{x|%a %d %b}: %{y:.0f}<extra>" + mdl + "</extra>"))
    origin = pd.Timestamp(g.Origin.iloc[0])
    style(f3, 380, True, f"Backtest window {fold}: {origin:%d %b %Y} – {origin + pd.Timedelta(days=6):%d %b %Y} · {city}")
    f3.update_yaxes(title="API", rangemode="tozero")
    return table, f1, f2, f3


# ---------------------------------------------------------------- texts
CSS = """
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:4px 0 8px}
.kpi{border:1px solid #e5e7eb;border-radius:10px;padding:12px 14px;background:#fff}
.kl{font-size:12px;color:#666;text-transform:uppercase;letter-spacing:.03em}
.kv{font-size:26px;font-weight:650;color:#191919;margin:4px 0 2px}
.ks{font-size:12px;color:#666}
.note{font-size:13px;color:#555}
"""

ABOUT = f"""
### Method
**Air Pollutant Index:** `API = MAX(PM10, PM2.5, NO2, O3, SO2, CO)` for each city and day. WAQI publishes every pollutant
as a US EPA AQI sub-index (daily median of the city's stations), so the maximum is the overall index.
Days where PM2.5 or O3 is missing are left out (these two set the API on over 99% of days, so without them the index would be understated).

**AQI categories (US EPA):** 0–50 Good · 51–100 Moderate · 101–150 Unhealthy for sensitive groups · 151–200 Unhealthy.

**Forecast:** Prophet (Taylor & Letham, 2018) per city, additive model = trend + yearly + weekly seasonality +
Dutch public holidays + 4 weather regressors (temperature, humidity, pressure, wind speed). Horizon: 7 days.
Future weather is not known, so it is itself forecast with univariate Prophet models (*ex-ante* forecast).

**Backtesting:** {N_FOLDS} rolling-origin tests over the last year of data (every 4 weeks; train on all earlier data, test on the next 7 days).
Compared models: Naive (last value repeated), Prophet univariate, Prophet multivariate *ex-post* (real future weather — optimistic)
and *ex-ante* (forecast weather — realistic). Errors: RMSE, MdAE, MAPE, sMAPE.

### Data
WAQI COVID-19 open dataset, [aqicn.org/data-platform/covid19](https://aqicn.org/data-platform/covid19/), years {YEARS[0]}–{YEARS[-1]},
{len(CITIES)} Dutch cities: {", ".join(CITIES)}. Observational data, not officially validated by WAQI.

### Team
Vitas Ilekis · Gvidas Ambrozaitis · Guoda Stulpinaitė · Mažvydas Launikaitis — ASSIST Big Data Challenge (KTU).
"""
