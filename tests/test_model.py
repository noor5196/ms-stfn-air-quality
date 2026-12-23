"""Basic shape and forward-pass sanity tests for MS-STFN."""

import torch

from src.data_loader import generate_adjacency_matrix
from src.model import MSSTFN
from src.train import load_config


def test_msstfn_forward_shapes() -> None:
    cfg = load_config("configs/config.yaml")
    model = MSSTFN(cfg)
    b, t, n = 2, cfg["data"]["lookback_hours"], cfg["data"]["num_stations"]
    f = cfg["data"]["features"]
    adj = generate_adjacency_matrix(n, cfg["project"]["seed"])

    inputs = {
        "pollutants": torch.randn(b, t, n, f["pollutant_dim"]),
        "meteo": torch.randn(b, t, n, f["meteo_dim"]),
        "satellite": torch.randn(b, t, n, f["satellite_dim"]),
        "fire": torch.randn(b, t, n, f["fire_dim"]),
        "calendar": torch.randn(b, t, n, f["calendar_dim"]),
    }

    q_out, c_out = model(inputs, adj)
    assert q_out.shape == (b, n, len(cfg["data"]["horizons"]), len(cfg["model"]["quantiles"]))
    assert c_out.shape == (b, n, len(cfg["data"]["horizons"]), cfg["model"]["num_aqi_classes"])
