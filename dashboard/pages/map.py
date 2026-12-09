from utils import load_data, load_model, load_counts
import streamlit as st
import datetime as dt
import pandas as pd

model = load_model()
df_eda, df_osm, df_camera, df_sunrise = load_data()
df_count = load_counts()
df_count["datetime"] = pd.to_datetime(df_count["datetime"])

date = st.date_input(
    "Select date",
    value=dt.date(2026, 8, 25),
    min_value=dt.date(2026, 8, 25),
    max_value=dt.date(2026, 8, 31),
    format="YYYY-MM-DD",
)
time = st.slider("Select time:", value=dt.time(12, 0), min_value=dt.time(6, 0), max_value=dt.time(21, 0), step=dt.timedelta(minutes=10))

# Compute each camera's historical average BEFORE filtering to one timestamp
df_count["cam_mean"] = df_count.groupby("camera_id")["total_count"].transform("mean")

# Pick the closest timestamp (or per-camera closest reading)
target_dt = dt.datetime.combine(date, time)
df_count["time_diff"] = (df_count["datetime"] - target_dt).abs()
df_snap = df_count.loc[df_count.groupby("camera_id")["time_diff"].idxmin()].copy()

def colorize(row):
    if row["total_count"] > row["cam_mean"] * 1.25:
        return "#FF0000"
    elif row["total_count"] < row["cam_mean"] * 0.75:
        return "#FFFF00"
    else:
        return "#00FF00"

df_snap["color"] = df_snap.apply(colorize, axis=1)

# Attach coordinates from df_camera if df_count doesn't already have them
if "latitude" not in df_snap.columns:
    df_snap = df_snap.merge(
        df_camera[["camera_id", "latitude", "longitude"]],
        on="camera_id",
        how="left",
    )

st.map(df_snap.dropna(subset=["latitude", "longitude"]), color="color")