"""Data generation, preprocessing, and PyTorch Dataset utilities for MS-STFN."""

import random
from typing import Dict, Tuple

import numpy as np
import torch
from sklearn.preprocessing import RobustScaler
from torch.utils.data import DataLoader, Dataset


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for full reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pm25_to_aqi_class(pm25: np.ndarray) -> np.ndarray:
    """
    Map PM2.5 concentrations (ug/m^3) to 6 EPA-style AQI classes:
    0: Good (<=12), 1: Moderate (<=35.4), 2: USG (<=55.4),
    3: Unhealthy (<=150.4), 4: Very Unhealthy (<=250.4), 5: Hazardous (>250.4)
    """
    classes = np.zeros_like(pm25, dtype=np.int64)
    classes[pm25 > 12.0] = 1
    classes[pm25 > 35.4] = 2
    classes[pm25 > 55.4] = 3
    classes[pm25 > 150.4] = 4
    classes[pm25 > 250.4] = 5
    return classes


def generate_adjacency_matrix(num_stations: int, seed: int = 42) -> torch.Tensor:
    """
    Build a normalized distance-weighted station graph adjacency matrix (A_hat).
    Includes self-loops as required for GCN propagation.
    """
    rng = np.random.default_rng(seed)
    coords = rng.uniform(0, 10, size=(num_stations, 2))
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    adj = np.exp(-dist / 5.0)
    # Symmetric normalization: D^-1/2 * A * D^-1/2
    deg = np.sum(adj, axis=1)
    deg_inv_sqrt = np.diag(np.power(deg, -0.5))
    adj_norm = deg_inv_sqrt @ adj @ deg_inv_sqrt
    return torch.tensor(adj_norm, dtype=torch.float32)


def generate_synthetic_data(cfg: Dict) -> Dict[str, np.ndarray]:
    """
    Generate deterministic synthetic multi-source air quality data matching the
    proposal schema (Lahore/Islamabad-style winter smog patterns).
    """
    set_seed(cfg["project"]["seed"])
    rng = np.random.default_rng(cfg["project"]["seed"])

    t_steps = cfg["data"]["num_hours"]
    n_st = cfg["data"]["num_stations"]
    dims = cfg["data"]["features"]

    t = np.arange(t_steps)
    # Cyclic calendar features: sin/cos hour and sin/cos day
    hour_sin = np.sin(2 * np.pi * (t % 24) / 24.0)
    hour_cos = np.cos(2 * np.pi * (t % 24) / 24.0)
    day_sin = np.sin(2 * np.pi * (t / 24.0) / 365.0)
    day_cos = np.cos(2 * np.pi * (t / 24.0) / 365.0)
    calendar_base = np.stack([hour_sin, hour_cos, day_sin, day_cos], axis=-1)
    calendar = np.repeat(calendar_base[:, None, :], n_st, axis=1).astype(np.float32)

    # Meteorology: [u_wind, v_wind, temp, humidity, pressure, pbl_height]
    meteo = rng.normal(0, 1, size=(t_steps, n_st, dims["meteo_dim"])).astype(np.float32)

    # Fire activity: occasional spikes
    fire = rng.poisson(lam=1.5, size=(t_steps, n_st, dims["fire_dim"])).astype(np.float32)

    # Satellite: TROPOMI NO2, CO, MODIS AOD correlated with fire + noise
    satellite = (
        0.5 * fire
        + rng.normal(0.2, 0.5, size=(t_steps, n_st, dims["satellite_dim"]))
    ).astype(np.float32)

    # Ground pollutants: diurnal cycle + meteorology + fire influence
    diurnal = 25.0 * (1.0 + np.sin(2 * np.pi * (t[:, None] % 24) / 24.0))
    station_offset = rng.uniform(20.0, 60.0, size=(1, n_st))
    pm25_raw = (
        station_offset
        + diurnal
        + 18.0 * fire[:, :, 0]
        - 8.0 * meteo[:, :, 5]  # lower PBL height -> higher concentration
        + rng.normal(0, 10.0, size=(t_steps, n_st))
    )
    pm25_raw = np.clip(pm25_raw, 5.0, 450.0).astype(np.float32)

    pollutants = np.zeros((t_steps, n_st, dims["pollutant_dim"]), dtype=np.float32)
    pollutants[:, :, 0] = pm25_raw
    for j in range(1, dims["pollutant_dim"]):
        pollutants[:, :, j] = np.clip(
            pm25_raw * rng.uniform(0.5, 1.4) + rng.normal(0, 5.0, size=(t_steps, n_st)),
            1.0,
            600.0,
        )

    return {
        "pollutants": pollutants,
        "meteo": meteo,
        "satellite": satellite,
        "fire": fire,
        "calendar": calendar,
        "pm25_raw": pm25_raw,
    }


class MultiSourceAQDataset(Dataset):
    """Sliding-window PyTorch Dataset for multi-source, multi-horizon forecasting."""

    def __init__(
        self,
        data: Dict[str, np.ndarray],
        start_idx: int,
        end_idx: int,
        lookback: int,
        horizons: list,
    ) -> None:
        self.data = data
        self.lookback = lookback
        self.horizons = horizons
        self.max_h = max(horizons)
        self.indices = list(range(start_idx, end_idx - lookback - self.max_h))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, torch.Tensor], torch.Tensor, torch.Tensor]:
        t0 = self.indices[idx]
        t_in_end = t0 + self.lookback

        inputs = {
            key: torch.tensor(self.data[key][t0:t_in_end], dtype=torch.float32)
            for key in ["pollutants", "meteo", "satellite", "fire", "calendar"]
        }

        target_indices = [t_in_end + h - 1 for h in self.horizons]
        # Shape: (num_stations, num_horizons)
        y_pm25 = self.data["pm25_raw"][target_indices].T.copy()
        y_cls = pm25_to_aqi_class(y_pm25)

        return (
            inputs,
            torch.tensor(y_pm25, dtype=torch.float32),
            torch.tensor(y_cls, dtype=torch.long),
        )


def build_dataloaders(cfg: Dict) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """
    Create chronological 70/15/15 train/val/test DataLoaders with RobustScaler
    fit strictly on the training split to prevent data leakage.
    """
    raw = generate_synthetic_data(cfg)
    t_steps = cfg["data"]["num_hours"]
    train_end = int(t_steps * cfg["data"]["train_ratio"])
    val_end = int(t_steps * (cfg["data"]["train_ratio"] + cfg["data"]["val_ratio"]))

    # Fit RobustScaler on training split only for continuous features
    scaled = dict(raw)
    for key in ["pollutants", "meteo", "satellite", "fire"]:
        arr = raw[key]
        t_len, n_st, f_dim = arr.shape
        scaler = RobustScaler()
        scaler.fit(arr[:train_end].reshape(-1, f_dim))
        scaled[key] = scaler.transform(arr.reshape(-1, f_dim)).reshape(t_len, n_st, f_dim).astype(np.float32)

    lookback = cfg["data"]["lookback_hours"]
    horizons = cfg["data"]["horizons"]
    batch_size = cfg["training"]["batch_size"]

    train_ds = MultiSourceAQDataset(scaled, 0, train_end, lookback, horizons)
    val_ds = MultiSourceAQDataset(scaled, train_end, val_end, lookback, horizons)
    test_ds = MultiSourceAQDataset(scaled, val_end, t_steps, lookback, horizons)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    adj = generate_adjacency_matrix(cfg["data"]["num_stations"], cfg["project"]["seed"])
    return train_loader, val_loader, test_loader, adj
