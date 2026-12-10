from utils import load_data, render_page_header
import streamlit as st

df_eda, df_osm, df_camera, df_sunrise = load_data()

render_page_header(
    "What moves traffic?",
    "Explore how recorded traffic levels relate to features.",
)

with st.container(border=True):
    st.subheader("Choose a vehicle group")
    target = st.selectbox("Vehicle type", ["Total", "Cars", "Heavy Vehicles", "Motorcycles"])
targets = {
    "Total": "avg_total",
    "Cars": "avg_car",
    "Heavy Vehicles": "avg_heavy",
    "Motorcycles": "avg_moto",
}
target = targets[target]

corr_df = (
    df_eda.drop(columns=list(targets.values()), errors="ignore")
    .corrwith(df_eda[target], method="pearson", numeric_only=True)
    .rename("pearson")
    .rename_axis("column")
    .reset_index()
)

with st.container(border=True):
    st.subheader("Feature relationships")
    st.caption(
        "Pearson correlation across numeric features; values nearer ±1 indicate stronger linear relationships."
    )
    st.bar_chart(
        corr_df,
        x="column",
        y="pearson",
        horizontal=True,
        sort="-pearson",
        color="#176b87",
    )

    feature_cols = (
        df_eda.drop(columns=list(targets.values()), errors="ignore")
        .select_dtypes(include="number")
        .columns
    )
    shown_column = st.selectbox("Inspect a feature", feature_cols)
    st.scatter_chart(df_eda, x=shown_column, y=target, color="#e76f51")
