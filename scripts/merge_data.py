"""
Build the fused dataset: YOLO counts + weather + air quality + OSM road features + sunrise/sunset.

Reads:  data/yolo/vehicle_counts_per_image.csv, data/raw/cctv_info.csv
        data/external/raw_weather_openmeteo.csv, raw_air_quality_openmeteo.csv,
        data/external/camera_osm_features.csv, data/external/sunrise_sunset.csv
Makes:  data/processed/data_original_plus_scraped.csv
Run:    python scripts/merge_data.py       (works from any folder inside the repo)
"""
from pathlib import Path
import pandas as pd


def find_repo_root():
    """Walk up from this file until the folder that contains data/."""
    root = Path(__file__).resolve().parent
    while not (root / "data").exists():
        if root == root.parent:
            raise FileNotFoundError("could not find a data/ folder above this script")
        root = root.parent
    return root


ROOT = find_repo_root()
RAW = ROOT / "data" / "raw"
YOLO = ROOT / "data" / "yolo"
EXT = ROOT / "data" / "external"
OUT = ROOT / "data" / "processed"
OUT_FILE = OUT / "data_original_plus_scraped.csv"


def build_hourly_counts():
    """YOLO counts: one row per camera per hour, with camera coordinates."""
    cnt = pd.read_csv(YOLO / "vehicle_counts_per_image.csv", parse_dates=["datetime"])
    cams = pd.read_csv(RAW / "cctv_info.csv")
    cnt["heavy_count"] = cnt["bus_count"] + cnt["truck_count"]
    cnt["hour"] = cnt["datetime"].dt.floor("h")
    hourly = (cnt.groupby(["camera_id", "hour"])
                 .agg(avg_total=("total_count", "mean"),
                      avg_car=("car_count", "mean"),
                      avg_moto=("motorcycle_count", "mean"),
                      avg_heavy=("heavy_count", "mean"),
                      n_frames=("total_count", "size"))
                 .reset_index())
    return hourly.merge(cams[["camera_id", "latitude", "longitude"]], on="camera_id")


def add_weather_and_air(df):
    """Open-Meteo weather + air quality, matched on the 0.1-degree grid point and the hour."""
    df["lat_r"] = df["latitude"].round(1)
    df["lon_r"] = df["longitude"].round(1)
    weather = pd.read_csv(EXT / "raw_weather_openmeteo.csv", parse_dates=["hour"])
    air = pd.read_csv(EXT / "raw_air_quality_openmeteo.csv", parse_dates=["hour"])
    keys = ["hour", "lat_r", "lon_r"]
    df = df.merge(weather, on=keys, how="left").merge(air, on=keys, how="left")
    return df.drop(columns=["lat_r", "lon_r"])


def add_osm(df):
    """OpenStreetMap road features, one row per camera."""
    osm = pd.read_csv(EXT / "camera_osm_features.csv")
    return df.merge(osm, on="camera_id", how="left")


def add_sun(df):
    sun = pd.read_csv(EXT / "sunrise_sunset_geocode.csv", index_col=0)

    location = sun[["camera_id", "latitude", "longitude", "district", "subdistrict"]]
    location = location.drop_duplicates(subset="camera_id")

    df = df.drop(columns=["latitude", "longitude"])
    df = df.merge(location, on="camera_id", how="left")

    df["date"] = df["hour"].dt.strftime("%Y-%m-%d")
    df = df.merge(
        sun[["camera_id", "date", "sunrise_dt", "sunset_dt", "dawn_dt", "dusk_dt"]],
        on=["camera_id", "date"],
        how="left"
    )

    return df.drop(columns="date")


def main():
    df = build_hourly_counts()
    df = add_weather_and_air(df)
    df = add_osm(df)
    df = add_sun(df)

    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_FILE, index=False)

    print(df.shape, "cameras:", df["camera_id"].nunique())
    gaps = df.isna().mean()[lambda s: s > 0].round(2)
    print("missing share, columns with any gaps:")
    print(gaps.to_string() if len(gaps) else "none")


if __name__ == "__main__":
    main()