from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
import io
from pathlib import Path
import time
import geopandas as gpd
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

# 1. Load Station Coordinates from Dataset_D.xls & map to Départements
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
    [["NatlStationCode", "dept", "dept_name"]]
    .rename(columns={"NatlStationCode": "code site"})
    .drop_duplicates(subset=["code site"])
)
print(f"Mapped {len(station_dept_map)} stations across {station_dept_map['dept'].nunique()} départements.")

# 2. HTTP Keep-Alive Session + Crash-Proof Daily CSV Cache
session = requests.Session()
session.mount("https://", HTTPAdapter(pool_connections=20, pool_maxsize=20, max_retries=1))

BASE_URL = (
    "https://files.data.gouv.fr/ineris/lcsqa/"
    "concentrations-de-polluants-atmospheriques-reglementes/temps-reel"
)
USE_COLS = ["code site", "Polluant", "type d'influence", "valeur", "validité"]
CACHE_DIR = Path("cache_daily")
CACHE_DIR.mkdir(exist_ok=True)


def fetch_and_aggregate_day(target_date: date) -> pd.DataFrame | None:
    iso = target_date.isoformat()
    cache_file = CACHE_DIR / f"{iso}.csv"
    if cache_file.exists():
        return pd.read_csv(cache_file, dtype={"dept": str})

    url = f"{BASE_URL}/{target_date.year}/FR_E2_{iso}.csv"
    try:
        resp = session.get(url, timeout=(5, 20))
        if resp.status_code != 200:
            return None

        df = pd.read_csv(
            io.BytesIO(resp.content),
            sep=";",
            encoding="utf-8-sig",
            usecols=USE_COLS,
            engine="c",
        )
        # Keep valid measurements (validité == 1) and background ("Fond") stations
        df = df[(df["validité"] == 1) & (df["type d'influence"] == "Fond")]
        df = df.merge(station_dept_map, on="code site", how="inner")

        if df.empty:
            return None

        daily = (
            df.groupby(["dept", "dept_name", "Polluant"], as_index=False)["valeur"]
            .mean()
            .assign(date=iso)
        )
        daily.to_csv(cache_file, index=False)
        return daily
    except Exception as e:
        print(f"Error on {iso}: {e}")
        return None


# 3. Download and aggregate 2021-01-01 to 2026-12-15
start_date = date(2021, 1, 1)
end_date = date(2026, 12, 15)
all_dates = [start_date + timedelta(days=i) for i in range((end_date - start_date).days + 1)]

t0 = time.time()
chunks = []
with ThreadPoolExecutor(max_workers=16) as executor:
    futures = {executor.submit(fetch_and_aggregate_day, d): d for d in all_dates}
    for i, future in enumerate(as_completed(futures), 1):
        res = future.result()
        if res is not None:
            chunks.append(res)
        if i % 50 == 0 or i == len(all_dates):
            elapsed = time.time() - t0
            rate = i / elapsed
            eta_min = (len(all_dates) - i) / rate / 60
            print(f"[{i}/{len(all_dates)}] {rate:.1f} days/s | ETA: {eta_min:.1f} min")

# 4. Pivot into modeling-ready daily panel: 1 row per (dept, date), pollutants as columns
raw_panel = pd.concat(chunks, ignore_index=True)
dept_panel = (
    raw_panel.pivot(index=["dept", "dept_name", "date"], columns="Polluant", values="valeur")
    .reset_index()
    .sort_values(["dept", "date"])
)

dept_panel.to_parquet("pollution.parquet", index=False)
print("Done! Shape:", dept_panel.shape)
print(dept_panel.head())