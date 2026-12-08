"""
Add external features to the CCTV car-count dataset (Aug 25-31, 2026).

Sources
  1. Open-Meteo Historical Weather API   (JSON API, no scraping needed)
  2. Open-Meteo Air Quality API          (JSON API, no scraping needed)
  3. BMA accidents dashboard             (JS-rendered -> capture its XHR with Playwright)

Run:  pip install requests pandas playwright && playwright install chromium
"""
import json
import time
import requests
import pandas as pd
import numpy as np

START, END = "2026-08-25", "2026-08-31"
TZ = "Asia/Bangkok"

# ---------------------------------------------------------------------------
# 0. Car counts per camera per hour
# ---------------------------------------------------------------------------
import os
DATA_DIR = "/content/drive/MyDrive/Colab Notebooks/test"   # <- folder holding your CSVs
os.chdir(DATA_DIR)

cams = pd.read_csv("cctv_info.csv")

if os.path.exists("vehicle_counts_per_image.csv"):
    # best: per-frame counts INCLUDING frames with zero vehicles
    cnt = pd.read_csv("vehicle_counts_per_image.csv", parse_dates=["datetime"])
    cnt["heavy_count"] = cnt["bus_count"] + cnt["truck_count"]
else:
    print("WARNING: vehicle_counts_per_image.csv not found -> rebuilding counts from "
          "detection_data.csv. Frames with 0 detections are missing, so averages are "
          "biased upward. Copy vehicle_counts_per_image.csv into this folder for the real thing.")
    det = pd.read_csv("detection_data.csv", parse_dates=["datetime"])
    cnt = (det.groupby(["camera_id", "datetime"])
              .agg(total_count=("class_id", "size"),
                   car_count=("class_name", lambda s: (s == "car").sum()),
                   motorcycle_count=("class_name", lambda s: (s == "motorcycle").sum()),
                   heavy_count=("class_name", lambda s: s.isin(["bus", "truck"]).sum()))
              .reset_index())

cnt["hour"] = cnt["datetime"].dt.floor("h")
hourly = (cnt.groupby(["camera_id", "hour"])
             .agg(avg_total=("total_count", "mean"),
                  avg_car=("car_count", "mean"),
                  avg_moto=("motorcycle_count", "mean"),
                  avg_heavy=("heavy_count", "mean"),
                  n_frames=("total_count", "size"))
             .reset_index())
hourly = hourly.merge(cams[["camera_id", "latitude", "longitude"]], on="camera_id")

# ---------------------------------------------------------------------------
# 1. Weather  (archive API: https://open-meteo.com/en/docs/historical-weather-api)
#    Open-Meteo grid is ~10 km, so round coordinates to 0.1 deg and de-duplicate
# ---------------------------------------------------------------------------
cams["lat_r"] = cams["latitude"].round(1)
cams["lon_r"] = cams["longitude"].round(1)
hourly["lat_r"] = hourly["latitude"].round(1)
hourly["lon_r"] = hourly["longitude"].round(1)
points = cams[["lat_r", "lon_r"]].drop_duplicates().reset_index(drop=True)
print(f"{len(cams)} cameras -> {len(points)} unique weather/AQ grid points")

WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "precipitation",
                "cloud_cover", "wind_speed_10m", "weather_code"]
AQ_VARS = ["pm10", "pm2_5", "us_aqi", "nitrogen_dioxide", "ozone"]


def fetch_hourly(url, variables, lat, lon):
    params = dict(latitude=lat, longitude=lon, start_date=START, end_date=END,
                  hourly=",".join(variables), timezone=TZ)
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    h = r.json()["hourly"]
    df = pd.DataFrame(h)
    df["hour"] = pd.to_datetime(df.pop("time"))
    df["lat_r"], df["lon_r"] = lat, lon
    return df


wx, aq = [], []
for _, p in points.iterrows():
    wx.append(fetch_hourly("https://archive-api.open-meteo.com/v1/archive",
                           WEATHER_VARS, p.lat_r, p.lon_r))
    aq.append(fetch_hourly("https://air-quality-api.open-meteo.com/v1/air-quality",
                           AQ_VARS, p.lat_r, p.lon_r))
    time.sleep(0.3)          # be polite; free tier has rate limits
weather = pd.concat(wx, ignore_index=True)
air = pd.concat(aq, ignore_index=True)

# keep the raw scraped tables as their own files (needed for submission)
weather.to_csv("raw_weather_openmeteo.csv", index=False)
air.to_csv("raw_air_quality_openmeteo.csv", index=False)

# If the archive API lags behind "today" for recent dates, switch the weather
# URL to https://api.open-meteo.com/v1/forecast with past_days / start_date.

# ---------------------------------------------------------------------------
# 2. Accidents  (JS-rendered dashboard -> sniff the XHR/JSON it loads)
# ---------------------------------------------------------------------------
def sniff_dashboard(save_to="accident_xhr.json"):
    """Open the dashboard in headless Chromium and save every JSON response."""
    from playwright.sync_api import sync_playwright   # only needed when this runs
    captured = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=True)
        page = browser.new_page()

        def on_response(resp):
            ct = resp.headers.get("content-type", "")
            if "json" in ct:
                try:
                    captured.append({"url": resp.url, "status": resp.status,
                                     "body": resp.json()})
                except Exception:
                    pass

        page.on("response", on_response)
        page.goto("https://accidents-ttd.bangkok.go.th/dashboard",
                  wait_until="networkidle")
        # TODO: set the date range / district filters in the UI here if needed, e.g.
        # page.fill("input[placeholder*='วันที่']", "25/08/2569")
        # page.click("text=ค้นหา")
        page.wait_for_timeout(5000)
        browser.close()
    with open(save_to, "w", encoding="utf-8") as f:
        json.dump(captured, f, ensure_ascii=False, indent=2)
    for c in captured:
        print(c["status"], c["url"])
    return captured


# STEP A (run once): find which request carries the accident data.
# captured = sniff_dashboard()
#
# STEP B: once you know the endpoint + its query parameters, call it directly
# with requests (much faster/more stable than driving a browser):
#
# r = requests.get("https://accidents-ttd.bangkok.go.th/<endpoint-you-found>",
#                  params={"start_date": START, "end_date": END, "district": ""},
#                  headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
# acc = pd.json_normalize(r.json())
#
# Expected shape after cleaning -> one row per accident with at least
#   date/time, district (เขต), (lat, lon if present)
# Then:
# acc["hour"] = pd.to_datetime(acc["datetime"]).dt.floor("h")
# acc_hourly = acc.groupby(["district", "hour"]).size().rename("n_accidents").reset_index()
#
# Map each camera to a district: either read it from cctv_info (location text),
# or reverse-geocode lat/lon, or spatial-join with a Bangkok district GeoJSON.
# acc_feat = cams[["camera_id", "district"]].merge(acc_hourly, on="district")

# ---------------------------------------------------------------------------
# 3. Merge everything + calendar features
# ---------------------------------------------------------------------------
df = (hourly
      .merge(weather, on=["hour", "lat_r", "lon_r"], how="left")
      .merge(air, on=["hour", "lat_r", "lon_r"], how="left"))
# df = df.merge(acc_feat, on=["camera_id", "hour"], how="left").fillna({"n_accidents": 0})

df["hour_of_day"] = df["hour"].dt.hour
df["dow"] = df["hour"].dt.dayofweek
df["is_weekend"] = df["dow"].isin([5, 6]).astype(int)
df["is_rush"] = df["hour_of_day"].isin([7, 8, 9, 16, 17, 18, 19]).astype(int)
df["is_raining"] = (df["precipitation"] > 0.1).astype(int)

df.to_csv("model_table.csv", index=False)
print(df.shape)
print(df.isna().mean().sort_values(ascending=False).head(10))