from utils import load_data, render_page_header
import streamlit as st


df_eda, _, _, _ = load_data()

render_page_header(
    "Traffic insights",
    "Find the daily rhythm, busiest periods, and district-level differences in the recorded data.",
)

vehicle_columns = {
    "Total traffic": "avg_total",
    "Cars": "avg_car",
    "Motorcycles": "avg_moto",
    "Heavy vehicles": "avg_heavy",
}
selected_vehicle = st.selectbox("Vehicle group", list(vehicle_columns))
target = vehicle_columns[selected_vehicle]
traffic = df_eda.dropna(subset=[target]).copy()

hourly = traffic.groupby("hour", as_index=False)[target].mean().sort_values("hour")
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
by_day = (
    traffic.groupby("day_of_week")[target]
    .mean()
    .reindex(day_order)
    .rename("average")
    .rename_axis("day")
    .reset_index()
)
by_district = (
    traffic.groupby("district", as_index=False)[target]
    .mean()
    .sort_values(target, ascending=False)
    .head(10)
)
peak_hour = hourly.loc[hourly[target].idxmax()]
busiest_day = by_day.loc[by_day["average"].idxmax()]

metric_row_one = st.columns(2)
metric_row_one[0].metric("Avg per record", f"{traffic[target].mean():.1f}", border=True)
metric_row_one[1].metric("Peak hour", f"{int(peak_hour['hour']):02d}:00", border=True)
metric_row_two = st.columns(2)
metric_row_two[0].metric("Busiest day", busiest_day["day"][:3], border=True)
metric_row_two[1].metric("Districts covered", f"{traffic['district'].nunique():,}", border=True)

with st.container(border=True):
    st.subheader("Daily Traffic")
    st.caption(f"Average {selected_vehicle.lower()} count by hour")
    st.line_chart(
        hourly,
        x="hour",
        y=target,
        x_label="Hour of day",
        y_label="Average vehicles",
        color="#176b87",
    )

with st.container(border=True):
    st.subheader("Weekday comparison")
    st.caption(f"Average {selected_vehicle.lower()} count across the week")
    st.bar_chart(
        by_day,
        x="day",
        y="average",
        x_label="Day of week",
        y_label="Average vehicles",
        color="#e9a23b",
        sort=False,
    )

with st.container(border=True):
    st.subheader("Busiest Districts")
    st.caption(f"Which district had the highest {selected_vehicle.lower()} count on average?")
    st.bar_chart(
        by_district,
        x="district",
        y=target,
        x_label="District",
        y_label="Average vehicles",
        horizontal=True,
        sort=f"-{target}",
        color="#2a9d8f",
    )

st.caption(
    f"Based on {len(traffic):,} recorded camera-hour observations. "
    "Averages summarize the available sample and may not represent every day or time."
)
