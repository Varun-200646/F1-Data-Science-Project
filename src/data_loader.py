"""
data_loader.py — Jolpica F1 API fetcher with local caching.

Jolpica is the maintained successor to the Ergast API.
Base URL: https://api.jolpi.ca/ergast/f1/
"""

import json
import os
import time
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

# ── Constants ─────────────────────────────────────────────────────────────────
BASE_URL = "https://api.jolpi.ca/ergast/f1"
RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

SEASONS = list(range(2018, 2025))  # 2018 – 2024 inclusive

# Map Jolpica circuit IDs → our internal circuit_ids (circuit_features.csv)
CIRCUIT_ID_MAP = {
    "monaco": "monaco",
    "baku": "baku",
    "singapore": "singapore",
    "jeddah": "jeddah",
    "las_vegas": "las_vegas",
    "miami": "miami",
    "monza": "monza",
    "spa": "spa",
    "silverstone": "silverstone",
    "villeneuve": "canada",
    "red_bull_ring": "austria",
    "bahrain": "bahrain",
    "hungaroring": "hungary",
    "catalunya": "barcelona",
    "yas_marina": "abu_dhabi",
    "americas": "cota",
    "suzuka": "suzuka",
    "albert_park": "melbourne",
    "zandvoort": "zandvoort",
    "interlagos": "brazil",
    "rodriguez": "mexico",
    "imola": "imola",
    "shanghai": "china",
    "losail": "qatar",
    "portimao": "portugal",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def _cache_path(season: int, round_num: int) -> Path:
    return RAW_DIR / f"{season}_round_{round_num:02d}.json"


def _fetch_json(url: str, params: dict = None, retries: int = 3) -> Optional[dict]:
    """GET a URL and return parsed JSON, with retry logic."""
    for attempt in range(retries):
        try:
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code == 200:
                return resp.json()
            elif resp.status_code == 429:
                time.sleep(2 ** attempt)
        except requests.RequestException:
            time.sleep(1)
    return None


def _fetch_race_results(season: int, round_num: int) -> Optional[dict]:
    """Fetch race results for a specific season/round with caching."""
    cache = _cache_path(season, round_num)
    if cache.exists():
        with open(cache) as f:
            return json.load(f)

    url = f"{BASE_URL}/{season}/{round_num}/results.json"
    data = _fetch_json(url, params={"limit": 30})
    if data:
        with open(cache, "w") as f:
            json.dump(data, f)
        time.sleep(0.15)  # polite rate limiting
    return data


def _season_round_count(season: int) -> int:
    """Get the number of rounds in a season."""
    cache = RAW_DIR / f"{season}_schedule.json"
    if cache.exists():
        with open(cache) as f:
            data = json.load(f)
    else:
        url = f"{BASE_URL}/{season}.json"
        data = _fetch_json(url)
        if data:
            with open(cache, "w") as f:
                json.dump(data, f)
            time.sleep(0.15)

    if not data:
        return 0
    return int(data["MRData"]["total"])


# ── Public API ────────────────────────────────────────────────────────────────

def load_race_results(progress_callback=None) -> pd.DataFrame:
    """
    Load all race results from 2018–2024 via Jolpica F1 API.
    Returns a DataFrame with columns:
        season, round, circuit_id, driver_id, driver_name,
        constructor_id, position, points, status, grid
    """
    records = []

    for season in SEASONS:
        n_rounds = _season_round_count(season)
        if n_rounds == 0:
            continue

        for rnd in range(1, n_rounds + 1):
            data = _fetch_race_results(season, rnd)
            if not data:
                continue

            races = data["MRData"]["RaceTable"]["Races"]
            if not races:
                continue

            race = races[0]
            jolpica_circuit_id = race["Circuit"]["circuitId"]
            circuit_id = CIRCUIT_ID_MAP.get(jolpica_circuit_id, jolpica_circuit_id)

            for result in race.get("Results", []):
                driver = result["Driver"]
                constructor = result["Constructor"]
                pos = result.get("position", None)
                pts = float(result.get("points", 0))
                grid = int(result.get("grid", 0))
                status = result.get("status", "")

                records.append(
                    {
                        "season": season,
                        "round": rnd,
                        "circuit_id": circuit_id,
                        "jolpica_circuit_id": jolpica_circuit_id,
                        "driver_id": driver["driverId"],
                        "driver_name": f"{driver['givenName']} {driver['familyName']}",
                        "constructor_id": constructor["constructorId"],
                        "constructor_name": constructor["name"],
                        "position": int(pos) if pos and pos.isdigit() else None,
                        "points": pts,
                        "grid": grid,
                        "status": status,
                    }
                )

            if progress_callback:
                progress_callback(season, rnd, n_rounds)

    df = pd.DataFrame(records)
    if not df.empty:
        df["podium"] = df["position"].apply(
            lambda p: 1 if (p is not None and p <= 3) else 0
        )
        df["win"] = df["position"].apply(
            lambda p: 1 if (p is not None and p == 1) else 0
        )
        df["finished"] = df["status"].apply(
            lambda s: 1 if "Finished" in s or "Lap" in s else 0
        )

    return df


def load_circuit_features() -> pd.DataFrame:
    """Load the manually curated circuit feature table."""
    path = Path(__file__).parent.parent / "data" / "circuit_features.csv"
    df = pd.read_csv(path)
    return df


def load_all_data(progress_callback=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Convenience function: load both circuit features and race results.
    Returns (circuit_df, results_df)
    """
    circuits = load_circuit_features()
    results = load_race_results(progress_callback=progress_callback)
    return circuits, results
