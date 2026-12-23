# Changelog

All notable changes to this project will be documented in this file.

## [1.0.0] - 2026-12-23
### Added
- Initial modular codebase for **MS-STFN Air Quality Forecasting**.
- `configs/config.yaml` for centralized, reproducible hyperparameter and feature configuration.
- `src/data_loader.py` with chronological 70/15/15 split, sliding-window dataset, robust scaling, and synthetic multi-source fallback generator.
- `src/model.py` implementing Bi-LSTM temporal encoders, Multi-Head Cross-Attention fusion, GCN spatial layer, Quantile regression head, and AQI classification head.
- `src/losses.py` combining Pinball (quantile) loss and class-weighted Cross-Entropy loss.
- `src/train.py` with AdamW, cosine annealing scheduler, gradient clipping, early stopping, and checkpointing.
- `src/evaluate.py` reporting RMSE, MAE, R², Pinball loss, 10–90% interval coverage, and hazardous-event recall.
- `src/api.py` FastAPI service for real-time forecast and alert serving.
- Unit tests in `tests/test_model.py`.
