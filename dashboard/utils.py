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
    df_eda["hour"], df_eda["day_of_week"] = df_eda["hour"].dt.hour, df_eda["hour"].dt.day_of_week
    df_eda["day_of_week"] = df_eda["day_of_week"].map({0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 4: "Friday", 5: "Saturday", 6: "Sunday"})
    df_eda = df_eda.drop(columns=["n_frames"])
    target_encoder = load_model()["preprocessor"]["target_enc"]
    df_eda["camera_id"] = target_encoder.transform(df_eda[["camera_id"]])
    df_eda.rename(columns={"camera_id": "camera_id_encoded"}, inplace=True)

    df_osm = pd.read_csv(f'{root_dir}/data/external/camera_osm_features.csv')
    df_camera = pd.read_csv(f'{root_dir}/data/raw/cctv_info.csv')
    df_sunrise = pd.read_csv(f'{root_dir}/data/external/sunrise_sunset_geocode.csv', parse_dates=["date"])
    return df_eda, df_osm, df_camera, df_sunrise

@st.cache_data
def load_counts():
    df_count = pd.read_csv(f'{root_dir}/data/yolo/vehicle_counts_per_image.csv', parse_dates=True)
    return df_count

@st.cache_data
def get_day_of_week(int):
    return ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][int]