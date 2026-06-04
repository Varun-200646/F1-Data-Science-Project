# 🏎️ Circuit DNA — F1 Track Clustering & Driver Affinity Analysis

> Unsupervised ML to classify F1 circuits by racing DNA, then reveal which drivers dominate which type of track.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![Scikit-learn](https://img.shields.io/badge/Scikit--learn-KMeans%20%7C%20PCA-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red) ![Data](https://img.shields.io/badge/Data-Jolpica%20F1%20API-green)

---

## 📌 Project Overview

Every F1 circuit has a personality — Monaco punishes aggression, Monza rewards raw power, Hungary suffocates overtaking. But nobody had quantified this systematically.

This project uses **K-Means clustering** on 9 circuit features (downforce level, top speed, tyre degradation, safety car probability, and more) to group all 25 F1 circuits into 4 distinct DNA types. It then overlays **7 seasons of race results (2018–2024)** to compute each driver's performance affinity per cluster — separating driver skill from car advantage.

**The headline finding:** A driver's podium rate can swing by over 30% depending on circuit type, even within the same season in the same car.

---

## 🧬 Circuit Clusters Discovered

| Cluster | Name | Circuits | Characteristics |
|---------|------|----------|----------------|
| 0 | 🏙️ Street Fighters | Monaco, Baku, Singapore, Jeddah, Las Vegas, Miami | Slow, technical, high safety car risk, zero overtaking |
| 1 | ⚡ Power Tracks | Monza, Spa, Silverstone, Canada, Austria | Low downforce, high speed, good overtaking, low tyre deg |
| 2 | 🔧 Technical Temples | Hungary, Barcelona, Bahrain, Abu Dhabi, Mexico | High downforce, low overtaking, tyre-sensitive |
| 3 | ⚖️ Balanced Circuits | COTA, Suzuka, Melbourne, Zandvoort, Brazil, China, Qatar | Mixed characteristics, rewards all-round setup |

---

## 🚀 Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the dashboard
streamlit run app.py
```

The app fetches race data from the **Jolpica F1 API** on first load and caches responses in `data/raw/`. Subsequent loads are instant.

---

## 📁 Project Structure

```
f1-circuit-dna/
│
├── data/
│   ├── circuit_features.csv        # manually built circuit feature table (25 circuits × 9 features)
│   └── raw/                        # cached Jolpica API responses (JSON)
│
├── pages/
│   ├── 1_Home.py                   # Project intro, key insights, teaser heatmap
│   ├── 2_Explore_Circuits.py       # PCA scatter + radar charts + world map
│   ├── 3_Driver_Affinity.py        # Full heatmap + per-driver deep dive
│   ├── 4_Head_to_Head.py           # Two-driver comparison with radar + bar charts
│   └── 5_Methodology.py            # Elbow curve, PCA variance, correlation, explainer
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py              # Jolpica API fetcher with caching
│   ├── clustering.py               # K-Means pipeline + StandardScaler + PCA
│   └── driver_affinity.py          # Affinity score computation
│
├── app.py                          # Streamlit entry point (5-page navigation)
├── requirements.txt
└── README.md
```

---

## 📈 Dashboard Pages

1. **Home** — Project intro, key insight summary, cluster cards, teaser heatmap
2. **Explore Circuits** — PCA scatter plot + convex hull shading + world map + radar DNA fingerprints
3. **Driver Affinity** — Full heatmap (drivers × clusters) + per-driver breakdown + circuit-level table
4. **Head to Head** — Pick any two drivers, compare affinity radar + grouped bar + edge table
5. **Methodology** — Elbow curve, silhouette scores, PCA explained variance, feature correlation heatmap, written explainer

---

## 🔬 Methodology

### Circuit Feature Engineering
25 circuits × 9 features compiled from official F1 technical guides and historical data:

| Feature | Description |
|---------|-------------|
| `lap_length_km` | Circuit length in km |
| `corners_count` | Total corners per lap |
| `avg_top_speed_kmh` | Average peak speed in qualifying |
| `downforce_level` | 1–10 scale (10 = maximum downforce) |
| `street_circuit` | Binary flag |
| `overtaking_difficulty` | 1–10 scale (10 = nearly impossible) |
| `tyre_degradation` | 1–10 scale |
| `safety_car_probability` | Historical SC rate per race |
| `altitude_m` | Circuit altitude above sea level |

### Clustering Pipeline
```
Raw features → StandardScaler → K-Means (k=4) → Label Remapping → PCA (2D visualisation)
```
Optimal k selected using elbow method + silhouette scores. k=4 gave the best silhouette score and cleanest domain interpretation.

### Driver Affinity Score
For each driver × cluster combination across 2018–2024:
```
affinity_score = 0.50 × podium_rate + 0.30 × (avg_points / max_points) + 0.20 × win_rate
```
Only combinations with ≥3 races per cluster are included for statistical validity.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| `scikit-learn` | K-Means, PCA, StandardScaler, silhouette scoring |
| `pandas / numpy` | Data wrangling |
| `plotly` | All interactive charts (heatmaps, radar, scatter, maps) |
| `streamlit` | 5-page interactive dashboard |
| `requests` | Jolpica F1 API calls with retry logic |
| `scipy` | Convex hull computation for PCA cluster shading |

---

## 📄 Data Sources

- [Jolpica F1 API](https://api.jolpi.ca/) — The maintained successor to the Ergast API. Race results, qualifying, standings (free, no key required)
- F1 Official Technical Guides — Circuit specifications
- Historical safety car data — Wikipedia + motorsport-reference.com

---

## 🔮 Future Improvements

- [ ] Pull tyre compound data from FastF1 telemetry to add `soft_tyre_share` as a feature
- [ ] Add 2025 season data as it completes race by race
- [ ] Extend to constructor affinity — which teams are built for which track type?
- [ ] Add weather data (OpenMeteo API) — does wet weather reshuffle the clusters?
- [ ] Try DBSCAN or hierarchical clustering and compare results
- [ ] Normalise affinity scores by car competitiveness (championship position)

---

## 📝 License

MIT License — free to use, fork, and build on.
