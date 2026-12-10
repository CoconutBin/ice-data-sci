from utils import load_data, load_model, get_day_of_week, build_model_input, render_page_header
import streamlit as st
import pandas as pd

model = load_model()
df_eda, df_osm, df_camera, df_sunrise = load_data()

render_page_header(
    "Predict traffic",
    "Explore an hourly forecast for a camera and day of the week.",
)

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

with st.container(border=True):
    st.subheader("Choose a scenario")
    camera_id = st.selectbox(
        "Camera",
        options=sorted(df_osm["camera_id"].unique()),
        format_func=lambda d: f"{d} — {loc_map.get(d, 'Unknown location')}",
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

input_df = build_model_input(camera_id, [hour], day_of_week)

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
    st.stop()
else:
    pred = model.predict(input_df)
    pred_traffic_condition_text = avg_total_to_traffic_condition_text(round(pred[0], 2))
    metric_col, condition_col, _ = st.columns([1, 1, 2])
    with metric_col:
        st.metric(
            "Predicted vehicles per frame",
            f"{pred[0]:.2f}",
            delta=pred_traffic_condition_text["text"],
            delta_color=pred_traffic_condition_text["color"],
            delta_arrow=pred_traffic_condition_text["arrow"],
            border=True,
        )
    with condition_col:
        st.markdown("**Traffic level guide**")
        st.markdown(f":green[Low · 0–{LOW_TRAFFIC_UPPER_BOUND}]")
        st.markdown(
            f":orange[Moderate · {LOW_TRAFFIC_UPPER_BOUND + 0.01:.2f}–{MODERATE_TRAFFIC_UPPER_BOUND}]"
        )
        st.markdown(f":red[High · above {MODERATE_TRAFFIC_UPPER_BOUND}]")

hours = list(range(6, 22))
hourly_df = build_model_input(camera_id, hours, day_of_week)
predicted_values = model.predict(hourly_df)
hour_pred = pd.DataFrame({
    "hour": hours,
    "avg_total": predicted_values,
})
with st.container(border=True):
    st.subheader("Hourly forecast")
    st.caption(
        f"Camera {camera_id} · {get_day_of_week(day_of_week)} · "
        "Predicted average vehicles per hour"
    )
    st.line_chart(
        data=hour_pred,
        x="hour",
        y="avg_total",
        x_label="Hour of day",
        y_label="Average vehicles per hour",
        color="#176b87",
    )