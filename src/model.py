"""MS-STFN architecture: Bi-LSTM encoders, Cross-Attention fusion, GCN, and dual heads."""

from typing import Dict, Tuple

import torch
import torch.nn as nn


class SourceBiLSTMEncoder(nn.Module):
    """Per-source Bi-LSTM temporal encoder."""

    def __init__(self, input_dim: int, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim // 2,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B * N, T, F)
        out, _ = self.lstm(x)
        # Take last timestep representation: (B * N, hidden_dim)
        return self.drop(self.norm(out[:, -1, :]))


class GraphConvLayer(nn.Module):
    """Simple Graph Convolutional Network (GCN) layer over station adjacency."""

    def __init__(self, hidden_dim: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_dim, hidden_dim)
        self.act = nn.GELU()
        self.norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # h: (B, N, D), adj: (N, N)
        agg = torch.einsum("ij,bjd->bid", adj, h)
        out = self.act(self.linear(agg))
        return self.norm(h + self.drop(out))


class MSSTFN(nn.Module):
    """
    Multi-Source Spatio-Temporal Fusion Network (MS-STFN).
    Outputs:
      - quantiles: (B, N, H, Q) for 10th, 50th, 90th percentiles
      - cls_logits: (B, N, H, C) for AQI alert classes
    """

    def __init__(self, cfg: Dict) -> None:
        super().__init__()
        f_cfg = cfg["data"]["features"]
        m_cfg = cfg["model"]
        h_dim = m_cfg["hidden_dim"]
        drop = m_cfg["dropout"]
        self.num_horizons = len(cfg["data"]["horizons"])
        self.num_quantiles = len(m_cfg["quantiles"])
        self.num_classes = m_cfg["num_aqi_classes"]

        # 1. Per-source temporal encoders
        self.enc_poll = SourceBiLSTMEncoder(f_cfg["pollutant_dim"], h_dim, drop)
        self.enc_meteo = SourceBiLSTMEncoder(f_cfg["meteo_dim"], h_dim, drop)
        self.enc_sat = SourceBiLSTMEncoder(f_cfg["satellite_dim"], h_dim, drop)
        self.enc_fire = SourceBiLSTMEncoder(f_cfg["fire_dim"], h_dim, drop)
        self.enc_cal = SourceBiLSTMEncoder(f_cfg["calendar_dim"], h_dim, drop)

        # 2. Cross-Attention Fusion (pollutant queries other sources)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=h_dim,
            num_heads=m_cfg["num_heads"],
            dropout=drop,
            batch_first=True,
        )
        self.fusion_norm = nn.LayerNorm(h_dim)

        # 3. Spatial GCN module
        self.gcn = GraphConvLayer(h_dim, drop)

        # 4. Multi-horizon output heads
        self.quantile_head = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(h_dim, self.num_horizons * self.num_quantiles),
        )
        self.cls_head = nn.Sequential(
            nn.Linear(h_dim, h_dim),
            nn.GELU(),
            nn.Dropout(drop),
            nn.Linear(h_dim, self.num_horizons * self.num_classes),
        )

    def forward(
        self, inputs: Dict[str, torch.Tensor], adj: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # Each input tensor shape: (B, T, N, F)
        b, t, n, _ = inputs["pollutants"].shape

        def encode(key: str, encoder: nn.Module) -> torch.Tensor:
            x = inputs[key].permute(0, 2, 1, 3).reshape(b * n, t, -1)
            return encoder(x)

        h_poll = encode("pollutants", self.enc_poll)   # (B*N, D)
        h_meteo = encode("meteo", self.enc_meteo)
        h_sat = encode("satellite", self.enc_sat)
        h_fire = encode("fire", self.enc_fire)
        h_cal = encode("calendar", self.enc_cal)

        # Cross-attention: Q = pollutant, K/V = [meteo, sat, fire, cal]
        q = h_poll.unsqueeze(1)  # (B*N, 1, D)
        kv = torch.stack([h_meteo, h_sat, h_fire, h_cal], dim=1)  # (B*N, 4, D)
        attn_out, _ = self.cross_attn(q, kv, kv)
        fused = self.fusion_norm(h_poll + attn_out.squeeze(1))  # (B*N, D)

        # Spatial propagation across stations
        h_spatial = self.gcn(fused.view(b, n, -1), adj)  # (B, N, D)

        # Multi-horizon heads
        q_out = self.quantile_head(h_spatial).view(b, n, self.num_horizons, self.num_quantiles)
        c_out = self.cls_head(h_spatial).view(b, n, self.num_horizons, self.num_classes)
        return q_out, c_out
