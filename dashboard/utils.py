import html
import streamlit as st
import pandas as pd
import pickle

root_dir = "."


def render_page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div>
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


STATIC_COLS = ["road_rank", "lanes", "maxspeed", "oneway", "is_bridge", "n_ways_near", "n_ways_wide", "n_signals"]
SUN_COLS = ["sunrise_dt", "sunset_dt", "dawn_dt", "dusk_dt"]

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

@st.cache_data
def load_category_codes():
    """district/subdistrict -> integer code.

    The model was trained on sklearn LabelEncoder output (index into the sorted unique
    values of the training CSV) but the encoders were never pickled, so we rebuild
    the identical mapping here.
    """
    cats = pd.read_csv(f'{root_dir}/data/processed/data_original_plus_scraped.csv', usecols=["district", "subdistrict"])
    return {c: {v: i for i, v in enumerate(sorted(cats[c].unique()))} for c in cats.columns}

def _seconds_since_midnight(ts):
    # Training used the local wall-clock time of day in seconds (tz offset ignored, not converted).
    t = pd.Timestamp(ts)
    return t.hour * 3600 + t.minute * 60 + t.second + t.microsecond / 1e6

def build_model_input(camera_id, hours, day_of_week):
    """Feature frame in exactly the form the pickled pipeline was trained on.

    Returns an empty frame for an unknown camera. Raises KeyError if the model expects a
    column that is not built here (e.g. after retraining with new features) rather than
    silently predicting garbage.
    """
    model = load_model()
    _, df_osm, df_camera, df_sunrise = load_data()
    codes = load_category_codes()

    static = df_osm[df_osm["camera_id"] == camera_id]
    if static.empty:
        return pd.DataFrame()
    row = static.iloc[0][STATIC_COLS].to_dict()
    cam = df_camera[df_camera["camera_id"] == camera_id].iloc[0]
    row.update(camera_id=camera_id, latitude=cam["latitude"], longitude=cam["longitude"])

    # The model's day_of_week is tied to the 7 dates it was trained on, so use that day's sun times.
    sun = df_sunrise[(df_sunrise["camera_id"] == camera_id) & (df_sunrise["date"].dt.dayofweek == day_of_week)].iloc[0]
    row["district"] = codes["district"][sun["district"]]
    row["subdistrict"] = codes["subdistrict"][sun["subdistrict"]]
    for c in SUN_COLS:
        row[c] = _seconds_since_midnight(sun[c])
    row["day_of_week"] = day_of_week

    out = pd.DataFrame([row] * len(hours))
    out["hour"] = list(hours)
    return out[list(model.feature_names_in_)]