"""Evaluate trained MS-STFN on the chronological test set."""

import os

import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.data_loader import build_dataloaders
from src.model import MSSTFN
from src.train import get_device, load_config


def evaluate(cfg_path: str = "configs/config.yaml") -> None:
    cfg = load_config(cfg_path)
    device = get_device(cfg["project"]["device"])

    _, _, test_loader, adj = build_dataloaders(cfg)
    adj = adj.to(device)

    model = MSSTFN(cfg).to(device)
    ckpt_path = os.path.join(cfg["training"]["checkpoint_dir"], "best_msstfn.pth")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}. Run `python -m src.train` first.")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    y_true_all, q_pred_all, c_pred_all, c_true_all = [], [], [], []
    with torch.no_grad():
        for inputs, y_pm25, y_cls in test_loader:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            q_preds, c_logits = model(inputs, adj)
            y_true_all.append(y_pm25.numpy())
            q_pred_all.append(q_preds.cpu().numpy())
            c_pred_all.append(torch.argmax(c_logits, dim=-1).cpu().numpy())
            c_true_all.append(y_cls.numpy())

    y_true = np.concatenate(y_true_all, axis=0)
    q_pred = np.concatenate(q_pred_all, axis=0)
    c_pred = np.concatenate(c_pred_all, axis=0)
    c_true = np.concatenate(c_true_all, axis=0)

    # Median (50th percentile) regression metrics
    y_med = q_pred[..., 1]
    rmse = np.sqrt(mean_squared_error(y_true.ravel(), y_med.ravel()))
    mae = mean_absolute_error(y_true.ravel(), y_med.ravel())
    r2 = r2_score(y_true.ravel(), y_med.ravel())

    # Prediction interval coverage (10th to 90th percentile)
    coverage = np.mean((y_true >= q_pred[..., 0]) & (y_true <= q_pred[..., 2]))

    # Alert recall for Unhealthy-or-worse (class >= 3)
    unhealthy_true = c_true >= 3
    unhealthy_pred = c_pred >= 3
    recall = (
        np.sum(unhealthy_true & unhealthy_pred) / max(np.sum(unhealthy_true), 1)
    )

    print("=== Test Set Evaluation (All Horizons) ===")
    print(f"RMSE (median):               {rmse:.2f} ug/m^3")
    print(f"MAE  (median):               {mae:.2f} ug/m^3")
    print(f"R^2  (median):               {r2:.4f}")
    print(f"10-90% Interval Coverage:    {coverage * 100:.1f}%")
    print(f"Unhealthy+ Alert Recall:     {recall * 100:.1f}%")


if __name__ == "__main__":
    evaluate()
