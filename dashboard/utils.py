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
    target_encoder = load_model()["preprocessor"]
    df_eda = pd.DataFrame(target_encoder.transform(df_eda), columns=target_encoder.feature_names_in_)
    df_eda["day_of_week"].replace({0: "Monday", 1: "Tuesday", 2: "Wednesday", 3: "Thursday", 4: "Friday", 5: "Saturday", 6: "Sunday"}, inplace=True)
    df_eda = pd.get_dummies(df_eda, columns=["day_of_week"], drop_first=False)

    df_osm = pd.read_csv(f'{root_dir}/data/external/camera_osm_features.csv')
    df_camera = pd.read_csv(f'{root_dir}/data/raw/cctv_info.csv')
    return df_eda, df_osm, df_camera

@st.cache_data
def load_counts():
    df_count = pd.read_csv(f'{root_dir}/data/yolo/vehicle_counts_per_image.csv', parse_dates=True)
    return df_count