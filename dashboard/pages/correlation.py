from utils import load_data, load_model
import streamlit as st
import pandas as pd

model = load_model()
df_eda, df_osm, df_camera, df_sunrise = load_data()

# --- EDA Section ---
target = st.selectbox("Type of vehicle to analyze", ["Total", "Cars", "Heavy Vehicles", "Motorcycles"])
targets = {
    "Total": "avg_total", 
    "Cars": "avg_car",
    "Heavy Vehicles": "avg_heavy",
    "Motorcycles": "avg_moto"
}
target = targets[target]

corr_df = (
    df_eda.drop(columns=list(targets.values()), errors="ignore")
    .corrwith(df_eda[target], method="pearson", numeric_only=True)
    .rename("pearson")
    .rename_axis("column")
    .reset_index()
)
st.bar_chart(corr_df, x="column", y="pearson", horizontal=True, sort="-pearson")

feature_cols = df_eda.drop(columns=list(targets.values()), errors="ignore").columns
shown_column = st.selectbox("Pick a column to inspect correlation", feature_cols)
st.scatter_chart(df_eda, x=shown_column, y=target)
