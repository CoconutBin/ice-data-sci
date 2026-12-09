from utils import load_data, load_model, get_day_of_week
import streamlit as st
import pandas as pd

model = load_model()
df_eda, df_osm, df_camera, df_sunrise = load_data()

# --- Prediction Section ---
st.subheader("Predict Traffic")

# Dropdown prevents empty strings, typos, and int-vs-str mismatches
loc_series = (
    df_camera.dropna(subset=["camera_id"])
    .set_index("camera_id")["location_en"]
    .replace("", pd.NA)  # treat blank strings as missing too
)

fallback_series = (
    df_camera.dropna(subset=["camera_id"])
    .set_index("camera_id")["location"]  # your backup column
    .replace("", pd.NA)
)

loc_map = (
    loc_series
    .combine_first(fallback_series)
    .fillna("Unknown location")
    .to_dict()
)

camera_id = st.selectbox(
    "Camera ID",
    options=sorted(df_osm["camera_id"].unique()),
    format_func=lambda d: f"{d} - {loc_map.get(d, 'Unknown location')}",
)

inline1, inline2 = st.columns(2)
with inline1:
    hour = st.number_input("Hour (6–21)", min_value=6, max_value=21, value=12, step=1)
with inline2:
    day_of_week = st.selectbox(
        "Day of week",
        options=[0, 1, 2, 3, 4, 5, 6],
        format_func=lambda d: get_day_of_week(d),
    )

input_df = df_osm[df_osm["camera_id"] == camera_id].copy()
input_df = input_df.merge(
    df_camera[["camera_id", "latitude", "longitude"]],
    on="camera_id",
    how="left",
)
input_df["hour"] = hour
input_df["day_of_week"] = day_of_week
input_df["district"] = df_sunrise[df_sunrise["camera_id"] == camera_id]["district"].values[0]
input_df["subdistrict"] = df_sunrise[df_sunrise["camera_id"] == camera_id]["subdistrict"].values[0]
input_df['sunrise_dt'] = df_sunrise[df_sunrise["camera_id"] == camera_id]["sunrise_dt"].values[0]
input_df['sunset_dt'] = df_sunrise[df_sunrise["camera_id"] == camera_id]["sunset_dt"].values[0]
input_df['dawn_dt'] = df_sunrise[df_sunrise["camera_id"] == camera_id]["dawn_dt"].values[0]
input_df['dusk_dt'] = df_sunrise[df_sunrise["camera_id"] == camera_id]["dusk_dt"].values[0]

LOW_TRAFFIC_UPPER_BOUND = 7.70 # 33rd percentile of dataset
MODERATE_TRAFFIC_UPPER_BOUND = 13.50 # 67th percentile of dataset

def avg_total_to_traffic_condition_text(n):
    if n <= LOW_TRAFFIC_UPPER_BOUND:
        return {"text":"Low Traffic", "color":"normal", "arrow":"down"}
    elif n <= MODERATE_TRAFFIC_UPPER_BOUND:
        return {"text":"Moderate Traffic", "color":"yellow", "arrow":"off"}
    return {"text":"High Traffic", "color":"inverse", "arrow":"up"}

if input_df.empty:
    st.warning("No feature row found for this camera.")
else:
    pred = model.predict(input_df)
    pred_traffic_condition_text = avg_total_to_traffic_condition_text(round(pred[0], 2))
    st.metric("Predicted avg_total", f"{pred[0]:.2f}", delta = pred_traffic_condition_text["text"], delta_color = pred_traffic_condition_text["color"], delta_arrow = pred_traffic_condition_text["arrow"], border=True)
st.markdown(f":green[0–{LOW_TRAFFIC_UPPER_BOUND} - Low Traffic]")
st.markdown(f":yellow[{LOW_TRAFFIC_UPPER_BOUND + 0.01:.2f}–{MODERATE_TRAFFIC_UPPER_BOUND} - Moderate Traffic]")
st.markdown(f":red[{MODERATE_TRAFFIC_UPPER_BOUND + 0.01:.2f}+ - High Traffic]")

hours = list(range(6, 22))
hourly_df = pd.concat([input_df] * len(hours), ignore_index=True)
hourly_df["hour"] = hours
predicted_values = model.predict(hourly_df)
hour_pred = pd.DataFrame({
    "hour": hours,
    "avg_total": predicted_values,
})
st.line_chart(
    data=hour_pred,
    x="hour",
    y="avg_total",
    x_label=f"6 AM - 9 PM (Camera {camera_id}, {get_day_of_week(day_of_week)})",
    y_label="Average Vehicles per hour (avg_total)"
)