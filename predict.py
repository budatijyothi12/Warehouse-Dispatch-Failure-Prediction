"""Predict dispatch-miss labels from a CSV using the frozen model pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from dispatch_mlops.data import IDENTIFIER_COLUMN, INPUT_COLUMNS
from dispatch_mlops.training import MODEL_PATH


def validate_inference_frame(frame: pd.DataFrame) -> None:
    required = {IDENTIFIER_COLUMN, *INPUT_COLUMNS}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("Input CSV must contain at least one record.")
    if frame[IDENTIFIER_COLUMN].isna().any():
        raise ValueError("record_id cannot be empty.")
    ranges = {
        "open_orders": (10, 500),
        "items_per_order": (1, 18),
        "robot_availability": (40, 100),
        "picker_availability": (40, 100),
        "packing_queue": (0, 180),
        "minutes_to_cutoff": (20, 240),
        "aisle_congestion": (0, 100),
        "priority_batch": (0, 1),
    }
    for column, (minimum, maximum) in ranges.items():
        if not pd.to_numeric(frame[column], errors="coerce").between(minimum, maximum).all():
            raise ValueError(f"{column} must contain values from {minimum} to {maximum}.")


def predict_csv(input_path: Path, output_path: Path, model_path: Path = MODEL_PATH) -> pd.DataFrame:
    frame = pd.read_csv(input_path)
    validate_inference_frame(frame)
    if not model_path.exists():
        raise FileNotFoundError(f"Fitted model not found: {model_path}; train the model first.")
    model = joblib.load(model_path)
    predictions = model.predict(frame.loc[:, INPUT_COLUMNS]).astype(int)
    result = pd.DataFrame(
        {IDENTIFIER_COLUMN: frame[IDENTIFIER_COLUMN], "prediction": predictions}
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Input records CSV path.")
    parser.add_argument("--output", required=True, type=Path, help="Output predictions CSV path.")
    args = parser.parse_args()
    predictions = predict_csv(args.input, args.output)
    print(f"Wrote {len(predictions)} predictions to {args.output}")


if __name__ == "__main__":
    main()
