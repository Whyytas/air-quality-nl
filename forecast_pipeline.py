"""7-day API forecasting with Prophet + rolling-origin backtesting, for every city.

Usage: python forecast_pipeline.py <daily.csv> <out_dir> [n_folds] [n_jobs]   (n_folds=0: final forecast only)

Models compared in backtesting (test window = forecast horizon = 7 days):
  Naive               - last observed API repeated 7 days (baseline)
  Prophet univariate  - API history only
  Prophet multivariate (ex-post) - API history + real future weather (optimistic)
  Prophet multivariate (ex-ante) - API history + weather forecast by univariate Prophet (realistic)
Weather regressors: temperature, humidity, pressure, wind_speed.
"""
import logging
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
logging.getLogger("cmdstanpy").disabled = True
logging.getLogger("prophet").setLevel(logging.ERROR)

from prophet import Prophet  # noqa: E402
from prophet.utilities import regressor_coefficients  # noqa: E402

H = 7
REGS = ["temperature", "humidity", "pressure", "wind_speed"]


def city_frame(d):
    s = d.set_index("Date").asfreq("D")
    s[REGS] = s[REGS].interpolate(limit_direction="both")
    s = s.reset_index().rename(columns={"Date": "ds", "API": "y"})
    return s[["ds", "y"] + REGS]


def new_model():
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
                interval_width=0.8)
    m.add_country_holidays(country_name="NL")
    return m


def fit_uni(train, col, periods):
    m = new_model()
    m.fit(train[["ds", col]].rename(columns={col: "y"}).dropna())
    fut = m.make_future_dataframe(periods=periods, include_history=False)
    return m.predict(fut)


def fit_multi(train):
    m = new_model()
    for r in REGS:
        m.add_regressor(r, standardize=True)
    m.fit(train.dropna(subset=["y"]))
    return m


def weather_exante(train, periods):
    out = pd.DataFrame({"ds": pd.date_range(train.ds.max() + pd.Timedelta(days=1), periods=periods)})
    for r in REGS:
        out[r] = fit_uni(train, r, periods)["yhat"].values
    return out


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    ok = ~np.isnan(y)
    y, p = y[ok], p[ok]
    if len(y) == 0:
        return dict(RMSE=np.nan, MdAE=np.nan, MAPE=np.nan, sMAPE=np.nan, n=0)
    e = y - p
    return dict(RMSE=np.sqrt(np.mean(e ** 2)), MdAE=np.median(np.abs(e)),
                MAPE=100 * np.mean(np.abs(e) / y),
                sMAPE=100 * np.mean(np.abs(p - y) / ((np.abs(y) + np.abs(p)) / 2)), n=len(y))


def backtest_city(args):
    city, s, origins = args
    rows = []
    for k, origin in enumerate(origins, 1):
        train = s[s.ds < origin]
        test = s[(s.ds >= origin) & (s.ds < origin + pd.Timedelta(days=H))].reset_index(drop=True)
        last = train.dropna(subset=["y"]).y.iloc[-1]
        preds = {"Naive": np.repeat(last, H)}
        preds["Prophet univariate"] = fit_uni(train, "y", H)["yhat"].values
        m = fit_multi(train)
        preds["Prophet multivariate (ex-post)"] = m.predict(test[["ds"] + REGS])["yhat"].values
        preds["Prophet multivariate (ex-ante)"] = m.predict(weather_exante(train, H))["yhat"].values
        for name, p in preds.items():
            for i in range(H):
                rows.append(dict(City=city, Fold=k, Origin=origin.date(), ds=test.ds[i], Model=name,
                                 actual=test.y[i], pred=max(float(p[i]), 0.0)))
    return rows


def final_city(args):
    city, s = args
    m = fit_multi(s)
    wx = weather_exante(s, H)
    hist = s[["ds"] + REGS]
    full = m.predict(pd.concat([hist, wx], ignore_index=True))
    full["y"] = pd.concat([s.y, pd.Series([np.nan] * H)], ignore_index=True)
    full["is_forecast"] = full.ds > s.ds.max()
    full["City"] = city
    cols = ["City", "ds", "y", "yhat", "yhat_lower", "yhat_upper", "trend", "yearly", "weekly",
            "holidays", "extra_regressors_additive", "is_forecast"] + REGS
    for r in REGS:
        full[r] = pd.concat([s[r], wx[r]], ignore_index=True)
    for c in ["yhat", "yhat_lower"]:
        full[c] = full[c].clip(lower=0)
    coef = regressor_coefficients(m)[["regressor", "coef"]]
    coef["City"] = city
    hol = []
    for name in m.train_holiday_names:
        v = full.loc[full[name] != 0, name]
        if len(v):
            hol.append(dict(City=city, holiday=name, effect=float(v.iloc[0])))
    return full[cols], coef, pd.DataFrame(hol)


if __name__ == "__main__":
    src, out = sys.argv[1], Path(sys.argv[2])
    n_folds = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    n_jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(src, parse_dates=["Date"])
    series = {c: city_frame(g) for c, g in d.groupby("City")}
    end = d.Date.max()
    # origins every 4 weeks, last test window ends on the last day of data
    origins = [end - pd.Timedelta(days=H - 1) - pd.Timedelta(weeks=4 * i) for i in range(n_folds)][::-1]

    with Pool(n_jobs) as pool:
        fin = pool.map(final_city, list(series.items()))
        pd.concat([f for f, _, _ in fin]).round(3).to_csv(out / "forecast.csv", index=False)
        pd.concat([c for _, c, _ in fin]).round(4).to_csv(out / "regressor_coefficients.csv", index=False)
        pd.concat([h for _, _, h in fin]).round(2).to_csv(out / "holiday_effects.csv", index=False)
        if n_folds == 0:
            sys.exit(0)
        bt = pool.map(backtest_city, [(c, s, origins) for c, s in series.items()])
    folds = pd.DataFrame([r for rows in bt for r in rows])
    folds.to_csv(out / "backtest_predictions.csv", index=False)

    per_fold = (folds.groupby(["City", "Model", "Fold"])
                .apply(lambda g: pd.Series(metrics(g.actual, g.pred))).reset_index())
    summary = per_fold.groupby(["City", "Model"])[["RMSE", "MdAE", "MAPE", "sMAPE"]].mean().reset_index()
    summary.round(2).to_csv(out / "backtest_metrics.csv", index=False)
    print(summary.groupby("Model")[["RMSE", "MdAE", "MAPE", "sMAPE"]].mean().round(2))
