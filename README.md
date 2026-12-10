# Bangkok Traffic Prediction

A data science project for exploring and predicting vehicle traffic at Bangkok CCTV camera locations. The repository combines vehicle counts with weather, air-quality, road-network, and sunrise/sunset features, and includes a trained model and a Streamlit dashboard.

## What’s included

- **Traffic prediction:** estimate average vehicle counts for a selected camera, hour, and day of the week.
- **Traffic insights:** compare traffic by hour, weekday, vehicle type, and district.
- **Camera map:** view observed vehicle counts at a selected date and time, compared with each camera’s typical count.
- **Correlation explorer:** inspect Pearson correlations between traffic and numeric features.
- **Data preparation and modeling:** notebooks and scripts for feature collection, merging, exploration, and model training.

## Dashboard

### Run locally

Use Python 3.10 or later. From the repository root, create and activate a virtual environment, then install the project dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, activate the environment with:

```bash
source .venv/bin/activate
```

Start the app from the repository root:

```bash
python -m streamlit run dashboard/streamlit_app.py
```

Streamlit prints a local URL (usually <http://localhost:8501>) to open in your browser. The app expects the checked-in model and data files to remain in their repository-relative locations.

### Pages

| Page | Description |
| --- | --- |
| **Predict Traffic** | Choose a camera, hour, and weekday to see the model’s predicted average total vehicle count and an hourly forecast. |
| **Insights** | Compare average counts by hour and weekday, and view the ten highest-average districts. |
| **Map** | Select a date and time to view the closest available camera observations. Marker colors compare each observation with that camera’s average. |
| **Correlation** | Choose a vehicle group and explore its correlations with numeric features and a selected feature scatter plot. |

The correlation page shows associations, not evidence that a feature causes a change in traffic.

## Data and model

The available traffic observations cover **August 25–31, 2026**, with hourly records for daytime hours. The processed dataset contains vehicle-count targets for total vehicles, cars, motorcycles, and heavy vehicles, along with environmental, road, location, and solar-time features.

The checked-in `models/best_model.pkl` is a scikit-learn pipeline trained in [`notebooks/4_model.ipynb`](./notebooks/4_model.ipynb). The notebook uses a target encoder for camera IDs and a `HistGradientBoostingRegressor`; it also documents model selection and evaluation.

Feature sources represented in the data include:

- Vehicle counts from CCTV imagery, processed with YOLO.
- Weather and air quality from Open-Meteo.
- Nearby road and traffic-signal attributes from OpenStreetMap.
- Camera locations and sunrise, sunset, dawn, and dusk times.

### Repository data files

- `data/processed/data_original_plus_scraped.csv` — merged dataset used by the dashboard and modeling notebook.
- `data/yolo/vehicle_counts_per_image.csv` — per-image vehicle counts used by the map and data-merging workflow.
- `data/raw/cctv_info.csv` — camera locations and metadata.
- `data/external/` — Open-Meteo, OpenStreetMap, and sunrise/sunset feature tables.
- `models/best_model.pkl` — trained prediction pipeline.

The original `cctv_images.zip` and `data/yolo/detection_data.csv` are not included. The repository does include processed vehicle counts and the merged dataset, so they are not needed to run the dashboard.

## Data preparation

The primary local merge script combines the vehicle counts, camera metadata, external weather and air-quality tables, road features, and sunrise/sunset data into the processed dataset:

```bash
python scripts/merge_data.py
```

Run it from the repository root. It expects the input CSV files listed in the script’s module documentation to be present under `data/raw/`, `data/yolo/`, and `data/external/`; it writes `data/processed/data_original_plus_scraped.csv`.

The `scripts/add_osm_features.py` and `scripts/add_external_features.py` scripts document data collection workflows. They currently use a Google Colab-specific `DATA_DIR`; adapt that path and prepare their expected inputs before running them locally. API availability and rate limits may also affect collection.

## Repository layout

```text
dashboard/
  streamlit_app.py       Streamlit entry point
  pages/                 Prediction, map, correlation, and insights pages
  utils.py               Shared data, model, and feature-building helpers
data/
  raw/                   Camera metadata and available source files
  yolo/                  Processed per-image vehicle counts
  external/              Weather, air-quality, road, and solar-time features
  processed/             Merged modeling dataset
models/                  Serialized trained model
notebooks/               Data collection, exploration, and modeling notebooks
scripts/                 Data preparation and feature collection scripts
```

## Dependencies

The dashboard and primary data-preparation workflow use the packages listed in [`requirements.txt`](./requirements.txt). Notebooks and the optional feature-collection workflows may require additional packages; install those in the environment used to run the specific notebook or script.

## Responsible-use note

Predictions and summaries reflect the available cameras, dates, and features. They should be treated as exploratory estimates, not as a real-time traffic service or a substitute for official traffic information.

For the project’s AI-use disclosure, see [`AI_Declaration.md`](./AI_Declaration.md).
