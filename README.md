# Air quality in the Netherlands: Air Pollutant Index dashboard

ASSIST Big Data Challenge (KTU), complex variant. Team: Vitas Ilekis, Gvidas Ambrozaitis, Guoda Stulpinaitė, Mažvydas Launikaitis.

- **Index:** API = MAX(PM10, PM2.5, NO2, O3, SO2, CO) from daily city-median AQI sub-indices (US EPA scale).
- **Data:** WAQI COVID-19 open dataset (aqicn.org/data-platform/covid19), 2020–2025, 11 Dutch cities.
- **Forecast:** Prophet with yearly/weekly seasonality, Dutch holidays and 4 weather regressors; 7-day horizon, ex-ante weather.
- **Backtesting:** 12 rolling-origin windows of 7 days; Naive vs univariate vs multivariate (ex-post / ex-ante); RMSE, MdAE, MAPE, sMAPE.

Run locally: `pip install -r requirements.txt` then `streamlit run streamlit_app.py`.

Reproduce the data files: `python prepare_data.py nl_daily.csv waqi-covid19-airqualitydata-20*.csv`, then `python forecast_pipeline.py nl_daily.csv . 12` (needs `prophet`).
