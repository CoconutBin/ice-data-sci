from utils import load_data, load_model, load_counts, render_page_header
import streamlit as st
import datetime as dt
import pandas as pd

model = load_model()
df_eda, df_osm, df_camera, df_sunrise = load_data()
df_count = load_counts()
df_count["datetime"] = pd.to_datetime(df_count["datetime"])

render_page_header(
    "Traffic map",
    "Compare camera counts around Bangkok at the closest available observation time.",
)

with st.container(border=True):
    st.subheader("Select a time")
    date_col, time_col = st.columns([1, 2])
    with date_col:
        date = st.date_input(
            "Date",
            value=dt.date(2026, 8, 25),
            min_value=dt.date(2026, 8, 25),
            max_value=dt.date(2026, 8, 31),
            format="YYYY-MM-DD",
        )
    with time_col:
        time = st.slider(
            "Time",
            value=dt.time(12, 0),
            min_value=dt.time(6, 0),
            max_value=dt.time(21, 0),
            step=dt.timedelta(minutes=10),
        )

# Compute each camera's historical average BEFORE filtering to one timestamp
df_count["cam_mean"] = df_count.groupby("camera_id")["total_count"].transform("mean")

# Pick the closest timestamp (or per-camera closest reading)
target_dt = dt.datetime.combine(date, time)
df_count["time_diff"] = (df_count["datetime"] - target_dt).abs()
df_snap = df_count.loc[df_count.groupby("camera_id")["time_diff"].idxmin()].copy()

def colorize(row):
    if row["total_count"] > row["cam_mean"] * 1.25:
        return "#e76f51"
    elif row["total_count"] < row["cam_mean"] * 0.75:
        return "#2a9d8f"
    else:
        return "#e9c46a"

df_snap["color"] = df_snap.apply(colorize, axis=1)

# Attach coordinates from df_camera if df_count doesn't already have them
if "latitude" not in df_snap.columns:
    df_snap = df_snap.merge(
        df_camera[["camera_id", "latitude", "longitude"]],
        on="camera_id",
        how="left",
    )

mapped_cameras = df_snap.dropna(subset=["latitude", "longitude"])
metric_cols = st.columns(3)
metric_cols[0].metric("Cameras", f"{len(mapped_cameras):,}", border=True)
metric_cols[1].metric(
    "Avg count",
    f"{mapped_cameras['total_count'].mean():.1f}" if not mapped_cameras.empty else "—",
    border=True,
)
metric_cols[2].metric("Time", target_dt.strftime("%H:%M"), border=True)

with st.container(border=True):
    st.subheader("Camera activity")
    st.caption("Colors compare each camera with its own historical average.")
    legend_cols = st.columns(3)
    legend_cols[0].markdown(":green[∎ Quieter - below typical traffic (< 75% of average)]")
    legend_cols[1].markdown(":orange[∎ Typical - average ± 25%]")
    legend_cols[2].markdown(":red[∎ Busier - above typical traffic (> 125% of average)]")
    st.map(mapped_cameras, color="color", size="total_count")