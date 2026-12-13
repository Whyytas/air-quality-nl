"""Prepare daily Air Pollutant Index (API) data for Dutch cities from WAQI yearly CSVs.

Usage: python prepare_data.py <out_daily.csv> <waqi-covid19-airqualitydata-YYYY.csv> [more yearly files...]
API = MAX(PM10, PM2.5, NO2, O3, SO2, CO) of daily city-median AQI sub-indices (US EPA scale).
"""
import sys
import numpy as np
import pandas as pd

POLLUTANTS = ["pm25", "pm10", "no2", "o3", "so2", "co"]
WEATHER = ["temperature", "humidity", "pressure", "wind-speed"]

out_path, files = sys.argv[1], sys.argv[2:]
df = pd.concat([pd.read_csv(f, comment="#", usecols=["Date", "Country", "City", "Specie", "count", "median"],
                            dtype={"Country": str, "City": str, "Specie": str}, low_memory=False)
                .query("Country == 'NL'") for f in files], ignore_index=True)
df["Date"] = pd.to_datetime(df["Date"])
df[["count", "median"]] = df[["count", "median"]].apply(pd.to_numeric, errors="coerce")
df["Specie"] = df["Specie"].str.replace(" ", "-")
# yearly files overlap by a few days: keep the record built from more samples
df = df.sort_values("count").drop_duplicates(["Date", "City", "Specie"], keep="last")
df = df[(df.Date >= "2020-01-01") & (df.Date <= "2025-12-31")]

wide = df.pivot_table(index=["City", "Date"], columns="Specie", values="median").reset_index()
wide.columns.name = None
pol = [p for p in POLLUTANTS if p in wide.columns]
wide = wide.dropna(subset=pol, how="all")
# PM2.5 and O3 set the index on ~98% of days; without either, the max would be understated,
# so the API is left missing (not zero) for those days.
complete = wide["pm25"].notna() & wide["o3"].notna()
wide["API"] = wide[pol].max(axis=1, skipna=True).where(complete)
wide["Dominant"] = wide[pol].fillna(-1).idxmax(axis=1).where(complete)
keep = ["City", "Date", "API", "Dominant"] + pol + [w for w in WEATHER if w in wide.columns]
wide = wide[keep].rename(columns={"wind-speed": "wind_speed"})
wide = wide.sort_values(["City", "Date"])
num = wide.select_dtypes("number").columns
wide[num] = wide[num].round(2)
wide.to_csv(out_path, index=False)

print(wide.shape)
cov = wide.groupby("City").agg(first=("Date", "min"), last=("Date", "max"), days=("API", "count"))
cov["expected"] = (cov["last"] - cov["first"]).dt.days + 1
cov["completeness_%"] = (100 * cov.days / cov.expected).round(1)
print(cov)
print(wide.isna().mean().round(3))
