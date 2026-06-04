from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

import requests

from noaa_ais_prep.config import BBox
from noaa_ais_prep.utils import ensure_directory

LOGGER = logging.getLogger(__name__)


@dataclass
class LandMaskConfig:
    source_url: str
    cache_path: Path


def _import_shapely():
    try:
        from shapely import crosses, linestrings, within
        from shapely.geometry import LineString, shape, box
        from shapely.ops import unary_union
    except ImportError as exc:
        raise ImportError("Shapely is required for coastline-aware trajectory filtering.") from exc
    return LineString, shape, box, unary_union, linestrings, crosses, within


def download_land_mask_if_needed(config: LandMaskConfig) -> Path:
    ensure_directory(config.cache_path.parent)
    if config.cache_path.exists():
        return config.cache_path

    response = requests.get(
        config.source_url,
        timeout=(20, 120),
        headers={"User-Agent": "noaa-ais-prep/0.1 (land-mask download)"},
    )
    response.raise_for_status()
    config.cache_path.write_bytes(response.content)
    LOGGER.info("Downloaded land mask to %s", config.cache_path)
    return config.cache_path


class LandCrossingChecker:
    def __init__(self, bbox: BBox, config: LandMaskConfig, margin_degrees: float = 0.05) -> None:
        LineString, shape, box, unary_union, linestrings, crosses, within = _import_shapely()
        self._line_string = LineString
        self._linestrings = linestrings
        self._crosses = crosses
        self._within = within
        land_mask_path = download_land_mask_if_needed(config)
        payload = json.loads(land_mask_path.read_text(encoding="utf-8"))
        clip_box = box(
            bbox.min_lon - margin_degrees,
            bbox.min_lat - margin_degrees,
            bbox.max_lon + margin_degrees,
            bbox.max_lat + margin_degrees,
        )
        geometries = []
        for feature in payload.get("features", []):
            geometry = shape(feature["geometry"])
            if geometry.is_empty or not geometry.intersects(clip_box):
                continue
            geometries.append(geometry.intersection(clip_box))
        if not geometries:
            raise ValueError("No land geometries intersect the configured region.")
        self.land = unary_union(geometries)

    def segment_crosses_land(
        self,
        start_lon: float,
        start_lat: float,
        end_lon: float,
        end_lat: float,
    ) -> bool:
        line = self._line_string([(float(start_lon), float(start_lat)), (float(end_lon), float(end_lat))])
        return bool(line.crosses(self.land) or line.within(self.land))

    def segments_cross_land(
        self,
        start_lon: list[float] | tuple[float, ...] | object,
        start_lat: list[float] | tuple[float, ...] | object,
        end_lon: list[float] | tuple[float, ...] | object,
        end_lat: list[float] | tuple[float, ...] | object,
    ):
        import numpy as np

        coords = np.stack(
            [
                np.column_stack([np.asarray(start_lon, dtype=float), np.asarray(start_lat, dtype=float)]),
                np.column_stack([np.asarray(end_lon, dtype=float), np.asarray(end_lat, dtype=float)]),
            ],
            axis=1,
        )
        lines = self._linestrings(coords)
        return self._crosses(lines, self.land) | self._within(lines, self.land)
