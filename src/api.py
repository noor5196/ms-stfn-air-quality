"""FastAPI real-time inference and alerting service for MS-STFN."""

import os
from typing import Dict, List

import torch
from fastapi import FastAPI
from pydantic import BaseModel

from src.data_loader import generate_adjacency_matrix
from src.model import MSSTFN
from src.train import get_device, load_config

AQI_LABELS = ["Good", "Moderate", "USG", "Unhealthy", "Very Unhealthy", "Hazardous"]

cfg = load_config("configs/config.yaml")
device = get_device(cfg["project"]["device"])
adj = generate_adjacency_matrix(cfg["data"]["num_stations"], cfg["project"]["seed"]).to(device)

model = MSSTFN(cfg).to(device)
ckpt_path = os.path.join(cfg["training"]["checkpoint_dir"], "best_msstfn.pth")
if os.path.exists(ckpt_path):
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
model.eval()

app = FastAPI(
    title="MS-STFN Air Quality Forecasting API",
    version="1.0.0",
    description="Real-time 1–72h PM2.5 quantile forecasting and AQI alerting.",
)


class ForecastResponse(BaseModel):
    horizons: List[int]
    station_0_median_pm25: List[float]
    station_0_aqi_class: List[str]
    alert_triggered: bool


@app.get("/health")
def health_check() -> Dict[str, str]:
    return {"status": "ok", "model_loaded": str(os.path.exists(ckpt_path))}


@app.get("/forecast/demo", response_model=ForecastResponse)
def demo_forecast() -> ForecastResponse:
    """Run a live forward pass using a sample 72-hour multi-source window."""
    t_len = cfg["data"]["lookback_hours"]
    n_st = cfg["data"]["num_stations"]
    f = cfg["data"]["features"]

    sample_inputs = {
        "pollutants": torch.randn(1, t_len, n_st, f["pollutant_dim"], device=device),
        "meteo": torch.randn(1, t_len, n_st, f["meteo_dim"], device=device),
        "satellite": torch.randn(1, t_len, n_st, f["satellite_dim"], device=device),
        "fire": torch.randn(1, t_len, n_st, f["fire_dim"], device=device),
        "calendar": torch.randn(1, t_len, n_st, f["calendar_dim"], device=device),
    }

    with torch.no_grad():
        q_preds, c_logits = model(sample_inputs, adj)
        med = q_preds[0, 0, :, 1].cpu().tolist()
        cls_idx = torch.argmax(c_logits[0, 0], dim=-1).cpu().tolist()

    labels = [AQI_LABELS[i] for i in cls_idx]
    alert = any(i >= 3 for i in cls_idx)

    return ForecastResponse(
        horizons=cfg["data"]["horizons"],
        station_0_median_pm25=[round(x, 2) for x in med],
        station_0_aqi_class=labels,
        alert_triggered=alert,
    )
