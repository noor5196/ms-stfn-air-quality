"""Training pipeline for MS-STFN with AdamW, Cosine Annealing, and checkpointing."""

import os
from typing import Dict

import torch
import yaml

from src.data_loader import build_dataloaders, set_seed
from src.losses import MSSTFNLoss
from src.model import MSSTFN


def get_device(pref: str) -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def load_config(path: str = "configs/config.yaml") -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def train(cfg_path: str = "configs/config.yaml") -> None:
    cfg = load_config(cfg_path)
    set_seed(cfg["project"]["seed"])
    device = get_device(cfg["project"]["device"])

    train_loader, val_loader, _, adj = build_dataloaders(cfg)
    adj = adj.to(device)

    model = MSSTFN(cfg).to(device)
    criterion = MSSTFNLoss(
        quantiles=cfg["model"]["quantiles"],
        cls_weight=cfg["training"]["cls_loss_weight"],
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    epochs = cfg["training"]["epochs"]
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    ckpt_dir = cfg["training"]["checkpoint_dir"]
    os.makedirs(ckpt_dir, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for inputs, y_pm25, y_cls in train_loader:
            inputs = {k: v.to(device) for k, v in inputs.items()}
            y_pm25, y_cls = y_pm25.to(device), y_cls.to(device)

            optimizer.zero_grad()
            q_preds, c_logits = model(inputs, adj)
            loss = criterion(q_preds, c_logits, y_pm25, y_cls)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["grad_clip"])
            optimizer.step()
            train_loss += loss.item()

        scheduler.step()
        train_loss /= max(len(train_loader), 1)

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, y_pm25, y_cls in val_loader:
                inputs = {k: v.to(device) for k, v in inputs.items()}
                y_pm25, y_cls = y_pm25.to(device), y_cls.to(device)
                q_preds, c_logits = model(inputs, adj)
                val_loss += criterion(q_preds, c_logits, y_pm25, y_cls).item()
        val_loss /= max(len(val_loader), 1)

        print(f"Epoch [{epoch:02d}/{epochs}] | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "best_msstfn.pth"))

    print(f"Training complete. Best Val Loss: {best_val_loss:.4f}")


if __name__ == "__main__":
    train()
