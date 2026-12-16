from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
import io
import geopandas as gpd
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

# 1. Station -> Département map
stations = pd.read_excel(
    "Dataset_D.xls",
    sheet_name="AirQualityStations",
    usecols=["NatlStationCode", "Latitude", "Longitude"],
).dropna()

gdf_stations = gpd.GeoDataFrame(
    stations[["NatlStationCode"]],
    geometry=gpd.points_from_xy(stations["Longitude"], stations["Latitude"]),
    crs="EPSG:4326",
)
depts = gpd.read_file(
    "https://raw.githubusercontent.com/gregoiredavid/france-geojson/master/departements.geojson"
)[["code", "nom", "geometry"]].rename(columns={"code": "dept", "nom": "dept_name"})

station_dept_map = (
    gpd.sjoin(gdf_stations, depts, how="inner", predicate="within")
    [["NatlStationCode", "dept"]]
    .rename(columns={"NatlStationCode": "code site"})
    .drop_duplicates(subset=["code site"])
)

# 2. Fetch ONLY O3 with validité in [1, 4] from 2025-07-01 to 2026-12-15
session = requests.Session()
session.mount("https://", HTTPAdapter(pool_connections=20, pool_maxsize=20, max_retries=1))

BASE_URL = (
    "https://files.data.gouv.fr/ineris/lcsqa/"
    "concentrations-de-polluants-atmospheriques-reglementes/temps-reel"
)
USE_COLS = ["code site", "Polluant", "type d'influence", "valeur", "validité"]


def fetch_o3_day(target_date: date) -> pd.DataFrame | None:
    iso = target_date.isoformat()
    url = f"{BASE_URL}/{target_date.year}/FR_E2_{iso}.csv"
    try:
        resp = session.get(url, timeout=(5, 20))
        if resp.status_code != 200:
            return None
        df = pd.read_csv(io.BytesIO(resp.content), sep=";", encoding="utf-8-sig", usecols=USE_COLS)
        df = df[
            (df["Polluant"] == "O3")
            & (df["validité"].isin([1, 4]))
            & (df["type d'influence"] == "Fond")
        ]
        df = df.merge(station_dept_map, on="code site", how="inner")
        if df.empty:
            return None
        return (
            df.groupby("dept", as_index=False)["valeur"]
            .mean()
            .rename(columns={"valeur": "O3_patched"})
            .assign(date=iso)
        )
    except Exception:
        return None


start_date = date(2025, 7, 1)
end_date = date(2026, 12, 15)
patch_dates = [start_date + timedelta(days=i) for i in range((end_date - start_date).days + 1)]

o3_chunks = []
with ThreadPoolExecutor(max_workers=16) as executor:
    futures = [executor.submit(fetch_o3_day, d) for d in patch_dates]
    for i, f in enumerate(as_completed(futures), 1):
        res = f.result()
        if res is not None:
            o3_chunks.append(res)
        if i % 100 == 0 or i == len(patch_dates):
            print(f"Patched {i}/{len(patch_dates)} days...")

o3_patch = pd.concat(o3_chunks, ignore_index=True)

# 3. Patch daily panel & re-aggregate to ISO weekly panel
daily_df = pd.read_parquet("pollution.parquet")
daily_df = daily_df.merge(o3_patch, on=["dept", "date"], how="left")
daily_df["O3"] = daily_df["O3"].fillna(daily_df["O3_patched"])
daily_df = daily_df.drop(columns=["O3_patched"])
daily_df.to_parquet("pollution.parquet", index=False)

# Merge Corse-du-Sud (2A) & Haute-Corse (2B) -> dept 20 BEFORE weekly grouping
corsica_mask = daily_df["dept"].isin(["2A", "2B"])
daily_df.loc[corsica_mask, "dept"] = "20"
daily_df.loc[corsica_mask, "dept_name"] = "Corse"
daily_df["dept"] = daily_df["dept"].astype(int)

iso = pd.to_datetime(daily_df["date"]).dt.isocalendar()
daily_df["Year"] = iso["year"].astype(int)
daily_df["Week"] = iso["week"].astype(int)

weekly_df = (
    daily_df.drop(columns=["date", "CO", "C6H6", "SO2"], errors="ignore")
    .groupby(["dept", "dept_name", "Year", "Week"], as_index=False)
    .mean(numeric_only=True)
    .sort_values(["dept", "Year", "Week"])
)

weekly_df.to_parquet("pollution_weekly.parquet", index=False)
print("O3 missing weeks after patch:", weekly_df["O3"].isna().sum())