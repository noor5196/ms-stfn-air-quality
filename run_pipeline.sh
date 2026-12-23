#!/usr/bin/env bash
set -e

echo "Running unit tests..."
pytest tests/

echo "Training MS-STFN model..."
python -m src.train

echo "Evaluating model on test set..."
python -m src.evaluate

echo "Pipeline complete!"
