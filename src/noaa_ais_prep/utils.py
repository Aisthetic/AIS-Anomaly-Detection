from __future__ import annotations

import json
import logging
import math
import random
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Iterator

import numpy as np

STANDARD_COLUMNS = [
    "MMSI",
    "BaseDateTime",
    "LAT",
    "LON",
    "SOG",
    "COG",
    "Heading",
    "VesselName",
    "IMO",
    "CallSign",
    "VesselType",
    "Status",
    "Length",
    "Width",
    "Draft",
    "Cargo",
    "TransceiverClass",
]

FINAL_TRAJECTORY_COLUMNS = [
    "trajectory_id",
    "MMSI",
    "BaseDateTime",
    "LAT",
    "LON",
    "SOG",
    "COG",
    "Heading",
    "VesselName",
    "VesselType",
    "Status",
    "Length",
    "Width",
    "Draft",
    "is_interpolated",
    "time_gap_minutes_before",
    "source_date",
]

SEQUENCE_FEATURES = ["LON", "LAT", "SOG", "COG"]
TRAJECTORY_TYPE_GROUPS = [
    "Cargo",
    "Tanker",
    "Passenger",
    "Tug / Towing",
    "Service / Support",
    "Fishing",
    "Leisure / Sailing",
    "High-Speed Craft",
    "Special Ops",
    "Other",
    "Unknown",
]


def configure_logging(level: str = "INFO") -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        force=True,
    )


def daterange(start_date: date, end_date: date) -> Iterator[date]:
    current = start_date
    while current <= end_date:
        yield current
        current += timedelta(days=1)


def ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_directory(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def format_date(value: date) -> str:
    return value.isoformat()


def classify_vessel_type_group(vessel_type: float | int | None) -> str:
    if vessel_type is None:
        return "Unknown"
    try:
        if math.isnan(float(vessel_type)):
            return "Unknown"
    except (TypeError, ValueError):
        return "Unknown"

    code = int(vessel_type)
    if code == 30:
        return "Fishing"
    if code in {31, 32}:
        return "Tug / Towing"
    if code in {33, 34, 35}:
        return "Special Ops"
    if code in {36, 37}:
        return "Leisure / Sailing"
    if 40 <= code < 50:
        return "High-Speed Craft"
    if 50 <= code < 60:
        return "Service / Support"
    if 60 <= code < 70:
        return "Passenger"
    if 70 <= code < 80:
        return "Cargo"
    if 80 <= code < 90:
        return "Tanker"
    if 90 <= code < 100:
        return "Other"
    return "Unknown"


def circular_abs_diff_degrees(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def minmax_normalize(values: np.ndarray, min_value: float, max_value: float) -> np.ndarray:
    scale = max_value - min_value
    if scale == 0:
        return np.zeros_like(values, dtype=float)
    return (values - min_value) / scale


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
