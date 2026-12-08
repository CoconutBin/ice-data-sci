"""
Camera-level road features from OpenStreetMap (Overpass API).

Needs in DATA_DIR: cctv_info.csv
Makes:             camera_osm_features.csv   (one row per camera)
Run:               !python add_osm_features.py
Saves after every camera and resumes on rerun, so only missing/failed cameras are refetched.
"""
import os
import re
import time
import numpy as np
import pandas as pd
import requests

DATA_DIR = "/content/drive/MyDrive/Colab Notebooks/test"
MIRRORS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",            # community mirror; availability varies
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",  # community mirror; availability varies
]
REQUEST_TIMEOUT = 40   # seconds per request (query itself is capped at 30 s)
HEADERS = {"User-Agent": "dsde-cctv-student-project/1.0"}   # polite identification

NEAR_M, WIDE_M, SIGNAL_M = 50, 200, 60
ROAD_RANK = {"motorway": 6, "motorway_link": 6, "trunk": 5, "trunk_link": 5,
             "primary": 4, "primary_link": 4, "secondary": 3, "secondary_link": 3,
             "tertiary": 2, "tertiary_link": 2, "residential": 1, "unclassified": 1,
             "living_street": 1, "service": 0}


def first_number(x):
    """'2;3' -> 2, '60 mph' -> 60, None -> NaN"""
    if x is None:
        return np.nan
    m = re.search(r"\d+(\.\d+)?", str(x))
    return float(m.group()) if m else np.nan


def build_query(lat, lon):
    return f"""[out:json][timeout:30];
way(around:{NEAR_M},{lat},{lon})["highway"]->.near;
way(around:{WIDE_M},{lat},{lon})["highway"]->.wide;
node(around:{SIGNAL_M},{lat},{lon})["highway"="traffic_signals"]->.sig;
.near out tags;
.sig out count;
.wide out count;"""


def parse_elements(elements):
    """Turn one Overpass response into one row of static features."""
    ways = [e for e in elements if e.get("type") == "way"]
    counts = [e for e in elements if e.get("type") == "count"]
    n_signals = int(counts[0]["tags"]["total"]) if len(counts) >= 1 else np.nan
    n_ways_wide = int(counts[1]["tags"]["total"]) if len(counts) >= 2 else np.nan

    best = None
    for w in ways:
        tags = w.get("tags", {})
        rank = ROAD_RANK.get(tags.get("highway"), -1)
        if best is None or rank > best[0]:
            best = (rank, tags)
    if best is None:
        return dict(road_rank=np.nan, lanes=np.nan, maxspeed=np.nan, oneway=np.nan,
                    is_bridge=np.nan, n_ways_near=0, n_ways_wide=n_ways_wide,
                    n_signals=n_signals)
    rank, tags = best
    return dict(road_rank=rank,
                lanes=first_number(tags.get("lanes")),
                maxspeed=first_number(tags.get("maxspeed")),
                oneway=int(tags.get("oneway") == "yes"),
                is_bridge=int(tags.get("bridge", "no") not in ("no", "")),
                n_ways_near=len(ways), n_ways_wide=n_ways_wide, n_signals=n_signals)


def fetch_camera(lat, lon, retries=3):
    """Try each server in MIRRORS in turn (up to `retries` rounds); None if all fail."""
    for attempt in range(retries):
        for url in MIRRORS:
            try:
                r = requests.post(url, data={"data": build_query(lat, lon)},
                                  headers=HEADERS, timeout=REQUEST_TIMEOUT)
                if r.status_code == 429 or r.status_code >= 500:   # busy -> next server
                    continue
                r.raise_for_status()
                return parse_elements(r.json()["elements"])
            except (requests.RequestException, ValueError, KeyError):
                continue
        time.sleep(3 * (attempt + 1))
    return None


def main():
    os.chdir(DATA_DIR)
    cams = pd.read_csv("cctv_info.csv")

    # resume: keep cameras already fetched, redo only the missing or failed ones
    if os.path.exists("camera_osm_features.csv"):
        done = pd.read_csv("camera_osm_features.csv")
        done = done[done["n_signals"].notna()]
    else:
        done = pd.DataFrame(columns=["camera_id"])
    rows = done.to_dict("records")
    done_ids = set(done["camera_id"])
    todo = cams[~cams["camera_id"].isin(done_ids)]
    print(f"{len(done_ids)} cameras already done, {len(todo)} to fetch")

    for n, (_, c) in enumerate(todo.iterrows(), 1):
        t0 = time.time()
        feat = fetch_camera(c.latitude, c.longitude)
        if feat is None:
            print(f"  failed: camera {c.camera_id} ({time.time() - t0:.0f}s)")
            feat = {}
        feat["camera_id"] = c.camera_id
        rows.append(feat)
        pd.DataFrame(rows).to_csv("camera_osm_features.csv", index=False)   # save after EVERY camera
        if n % 5 == 0:
            print(f"{n}/{len(todo)} fetched this run (last took {time.time() - t0:.0f}s)")
        time.sleep(1.0)                      # public server: stay under ~1 request/second

    osm = pd.read_csv("camera_osm_features.csv")
    print(f"\nCameras with no OSM data: {int(osm['n_signals'].isna().sum())}/{len(osm)}")
    print(osm.describe(include="all").T[["count", "mean", "min", "max"]])


if __name__ == "__main__":
    main()