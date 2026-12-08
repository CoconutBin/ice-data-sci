import streamlit as st
import pandas as pd
import pickle

root_dir = "."

@st.cache_resource
def load_model():
    with open(f'{root_dir}/models/best_model.pkl', "rb") as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    df_eda = pd.read_csv(f'{root_dir}/data/processed/data_original_plus_scraped.csv', parse_dates=["hour"])
    df_osm = pd.read_csv(f'{root_dir}/data/external/camera_osm_features.csv')
    df_camera = pd.read_csv(f'{root_dir}/data/raw/cctv_info.csv')
    return df_eda, df_osm, df_camera

@st.cache_data
def load_counts():
    df_count = pd.read_csv(f'{root_dir}/data/yolo/vehicle_counts_per_image.csv', parse_dates=True)
    return df_count