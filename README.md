# Multi-Source Spatio-Temporal Fusion Network (MS-STFN)

**Department of Artificial Intelligence — National University of Technology (NUTECH)**  
**Course:** Artificial Neural Network and Deep Learning (PBL Project)  
**Author:** Noor-ul-Eman (`F24607061`)  
**Supervisor:** Sir Qasim Safeer

## Overview
MS-STFN is an end-to-end deep learning system for real-time, multi-horizon (1–72 hour) air quality forecasting and automated alerting. It fuses five heterogeneous data sources:
1. Ground-station pollutants ($PM_{2.5}$, $PM_{10}$, $NO_2$, $O_3$, $CO$, $SO_2$)
2. Meteorology (wind vectors $u, v$, temperature, humidity, pressure, PBL height)
3. Satellite observations (Sentinel-5P $NO_2/CO$, MODIS AOD)
4. Fire hotspot counts (NASA FIRMS)
5. Cyclic calendar features

### Architecture
* **Temporal Encoders:** Per-source Bi-LSTM encoders over a 72-hour look-back window.
* **Cross-Attention Fusion:** Multi-head attention where pollutant embeddings query meteorological, satellite, and fire embeddings.
* **Spatial Module:** Graph Convolutional Network (GCN) over a station adjacency graph.
* **Multi-Horizon Output Heads:** Jointly predicts quantile intervals (10th, 50th, 90th) and AQI alert-class probabilities for horizons `[1, 6, 12, 24, 48, 72]` hours.

## Setup Instructions

### 1. Clone the Repository
```bash
git clone <YOUR_REPO_URL>
cd ms-stfn-air-quality
```

### 2. Create Virtual Environment & Install Dependencies
```bash
python -m venv venv
# On Linux/macOS:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

pip install -r requirements.txt
```

### 3. Run Training & Evaluation
```bash
python -m src.train
python -m src.evaluate
```
*(Or run `bash run_pipeline.sh` on Linux/macOS/Git Bash.)*

### 4. Run Tests
```bash
pytest tests/
```

### 5. Start the Real-Time Forecasting API
```bash
uvicorn src.api:app --host 0.0.0.0 --port 8000 --reload
```
Visit `http://localhost:8000/docs` for the interactive Swagger UI.

## Reproducibility
All random seeds (`random`, `numpy`, `torch`) are fixed via `configs/config.yaml` (`seed: 42`). The repository includes a deterministic synthetic multi-source dataset generator inside `src/data_loader.py` so the full training, evaluation, and API serving pipeline runs immediately without external API keys.
