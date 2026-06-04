from __future__ import annotations

import argparse
import io
import logging
import math
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import requests
from PIL import Image

from noaa_ais_prep.config import BBox, PipelineConfig, load_pipeline_config
from noaa_ais_prep.utils import classify_vessel_type_group, configure_logging, ensure_directory

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

LOGGER = logging.getLogger(__name__)

TILE_URL = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
TILE_SIZE = 256
DEFAULT_TILE_ZOOM = 12

TRAJECTORY_TYPE_ORDER = [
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

TRAJECTORY_TYPE_COLORS = {
    "Cargo": "#d95f02",
    "Tanker": "#1b9e77",
    "Passenger": "#7570b3",
    "Tug / Towing": "#66a61e",
    "Service / Support": "#e6ab02",
    "Fishing": "#a6761d",
    "Leisure / Sailing": "#e7298a",
    "High-Speed Craft": "#1f78b4",
    "Special Ops": "#666666",
    "Other": "#8c8c8c",
    "Unknown": "#252525",
}


def _apply_bbox(ax: plt.Axes, bbox: BBox) -> None:
    ax.set_xlim(bbox.min_lon, bbox.max_lon)
    ax.set_ylim(bbox.min_lat, bbox.max_lat)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.set_aspect(1.0 / np.cos(np.deg2rad((bbox.min_lat + bbox.max_lat) / 2.0)))
    ax.grid(False)


def _pad_bbox(bbox: BBox, padding_fraction: float = 0.03) -> BBox:
    lon_padding = (bbox.max_lon - bbox.min_lon) * padding_fraction
    lat_padding = (bbox.max_lat - bbox.min_lat) * padding_fraction
    return BBox(
        min_lon=bbox.min_lon - lon_padding,
        max_lon=bbox.max_lon + lon_padding,
        min_lat=bbox.min_lat - lat_padding,
        max_lat=bbox.max_lat + lat_padding,
    )


def _trajectory_type_lookup(frame: pd.DataFrame) -> dict[str, str]:
    vessel_types = frame.groupby("trajectory_id", sort=False)["VesselType"].first()
    return {trajectory_id: classify_vessel_type_group(vessel_type) for trajectory_id, vessel_type in vessel_types.items()}


def _tile_xy(lon: float, lat: float, zoom: int) -> tuple[float, float]:
    clipped_lat = min(max(lat, -85.05112878), 85.05112878)
    lat_rad = math.radians(clipped_lat)
    n = 2**zoom
    x = (lon + 180.0) / 360.0 * n
    y = (1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n
    return x, y


def _tile_bounds(x_tile: int, y_tile: int, zoom: int) -> tuple[float, float, float, float]:
    n = 2**zoom
    west = x_tile / n * 360.0 - 180.0
    east = (x_tile + 1) / n * 360.0 - 180.0
    north = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * y_tile / n))))
    south = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (y_tile + 1) / n))))
    return west, south, east, north


def _fetch_tile(cache_dir: Path, zoom: int, x_tile: int, y_tile: int) -> Image.Image:
    ensure_directory(cache_dir)
    tile_path = cache_dir / f"{zoom}_{x_tile}_{y_tile}.png"
    if tile_path.exists():
        return Image.open(tile_path).convert("RGB")

    url = TILE_URL.format(z=zoom, x=x_tile, y=y_tile)
    response = requests.get(
        url,
        timeout=(10, 30),
        headers={"User-Agent": "noaa-ais-prep/0.1 (research plotting)"},
    )
    response.raise_for_status()
    image = Image.open(io.BytesIO(response.content)).convert("RGB")
    image.save(tile_path)
    return image


def _load_basemap_image(
    bbox: BBox,
    cache_dir: Path,
    zoom: int = DEFAULT_TILE_ZOOM,
) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
    try:
        west_x, north_y = _tile_xy(bbox.min_lon, bbox.max_lat, zoom)
        east_x, south_y = _tile_xy(bbox.max_lon, bbox.min_lat, zoom)
        x_min = int(math.floor(west_x))
        x_max = int(math.floor(east_x))
        y_min = int(math.floor(north_y))
        y_max = int(math.floor(south_y))

        image = Image.new("RGB", ((x_max - x_min + 1) * TILE_SIZE, (y_max - y_min + 1) * TILE_SIZE))
        for x_tile in range(x_min, x_max + 1):
            for y_tile in range(y_min, y_max + 1):
                tile = _fetch_tile(cache_dir=cache_dir, zoom=zoom, x_tile=x_tile, y_tile=y_tile)
                image.paste(tile, ((x_tile - x_min) * TILE_SIZE, (y_tile - y_min) * TILE_SIZE))

        west, _, _, north = _tile_bounds(x_min, y_min, zoom)
        _, south, east, _ = _tile_bounds(x_max, y_max, zoom)
        basemap = np.asarray(image).astype(np.float32)
        basemap = np.clip(basemap * 0.72 + 255.0 * 0.28, 0, 255).astype(np.uint8)
        return basemap, (west, east, south, north)
    except requests.RequestException as exc:
        LOGGER.warning("Unable to download basemap tiles: %s", exc)
        return None


def _draw_basemap(ax: plt.Axes, bbox: BBox, cache_dir: Path, zoom: int = DEFAULT_TILE_ZOOM) -> None:
    basemap = _load_basemap_image(bbox=bbox, cache_dir=cache_dir, zoom=zoom)
    if basemap is None:
        ax.set_facecolor("#edf3f7")
        return

    image, extent = basemap
    ax.imshow(image, extent=extent, origin="upper", zorder=0)
    ax.text(
        0.995,
        0.01,
        "© OpenStreetMap contributors",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=7,
        color="#1f1f1f",
        bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none", "pad": 1.5},
        zorder=5,
    )


def _add_type_legend(ax: plt.Axes, present_types: set[str]) -> None:
    handles = [
        Line2D([0], [0], color=TRAJECTORY_TYPE_COLORS[trajectory_type], lw=2.5, label=trajectory_type)
        for trajectory_type in TRAJECTORY_TYPE_ORDER
        if trajectory_type in present_types
    ]
    if not handles:
        return
    legend = ax.legend(
        handles=handles,
        loc="upper left",
        fontsize=8,
        frameon=True,
        framealpha=0.92,
        title="Trajectory type",
        title_fontsize=9,
    )
    legend.get_frame().set_edgecolor("#cccccc")


def plot_all_trajectories(frame: pd.DataFrame, bbox: BBox, output_path: Path, tile_cache_dir: Path, tile_zoom: int = DEFAULT_TILE_ZOOM) -> None:
    padded_bbox = _pad_bbox(bbox)
    fig, ax = plt.subplots(figsize=(11, 9))
    _draw_basemap(ax=ax, bbox=padded_bbox, cache_dir=tile_cache_dir, zoom=tile_zoom)
    trajectory_type_lookup = _trajectory_type_lookup(frame)
    present_types: set[str] = set()
    for trajectory_id, group in frame.groupby("trajectory_id", sort=False):
        trajectory_type = trajectory_type_lookup.get(trajectory_id, "Unknown")
        present_types.add(trajectory_type)
        ax.plot(
            group["LON"],
            group["LAT"],
            color=TRAJECTORY_TYPE_COLORS[trajectory_type],
            alpha=0.10,
            linewidth=0.55,
            zorder=2,
        )
    ax.set_title("All cleaned trajectories on harbor basemap")
    _apply_bbox(ax, padded_bbox)
    _add_type_legend(ax, present_types)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_random_trajectories(
    frame: pd.DataFrame,
    bbox: BBox,
    output_path: Path,
    tile_cache_dir: Path,
    tile_zoom: int = DEFAULT_TILE_ZOOM,
    sample_size: int = 50,
) -> None:
    rng = np.random.default_rng(42)
    trajectory_ids = frame["trajectory_id"].drop_duplicates().to_numpy()
    sample_size = min(sample_size, trajectory_ids.size)
    sample_ids = rng.choice(trajectory_ids, size=sample_size, replace=False) if sample_size else np.array([])
    subset = frame.loc[frame["trajectory_id"].isin(sample_ids)].copy()
    trajectory_type_lookup = _trajectory_type_lookup(subset)
    present_types: set[str] = set()

    padded_bbox = _pad_bbox(bbox)
    fig, ax = plt.subplots(figsize=(11, 9))
    _draw_basemap(ax=ax, bbox=padded_bbox, cache_dir=tile_cache_dir, zoom=tile_zoom)
    for trajectory_id, group in subset.groupby("trajectory_id", sort=False):
        trajectory_type = trajectory_type_lookup.get(trajectory_id, "Unknown")
        present_types.add(trajectory_type)
        ax.plot(
            group["LON"],
            group["LAT"],
            alpha=0.9,
            linewidth=1.3,
            color=TRAJECTORY_TYPE_COLORS[trajectory_type],
            zorder=3,
        )
    ax.set_title("Random 50 trajectories on harbor basemap")
    _apply_bbox(ax, padded_bbox)
    _add_type_legend(ax, present_types)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_interpolation_example(example_path: Path, output_path: Path, tile_cache_dir: Path, tile_zoom: int = DEFAULT_TILE_ZOOM) -> None:
    if not example_path.exists():
        LOGGER.warning("Interpolation example not found at %s", example_path)
        return

    example = pd.read_parquet(example_path)
    if example.empty:
        LOGGER.warning("Interpolation example file is empty: %s", example_path)
        return

    before = example.loc[example["stage"] == "before"].copy()
    after = example.loc[example["stage"] == "after"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=False, sharey=False)
    combined_bbox = BBox(
        min_lon=float(example["LON"].min()),
        max_lon=float(example["LON"].max()),
        min_lat=float(example["LAT"].min()),
        max_lat=float(example["LAT"].max()),
    )
    combined_bbox = _pad_bbox(combined_bbox, padding_fraction=0.15)
    for ax in axes:
        _draw_basemap(ax=ax, bbox=combined_bbox, cache_dir=tile_cache_dir, zoom=max(tile_zoom, 13))
        _apply_bbox(ax, combined_bbox)

    axes[0].plot(before["LON"], before["LAT"], "-o", linewidth=1.4, markersize=3.5, color="#3c3c3c", zorder=3)
    axes[0].set_title("Before interpolation")

    axes[1].plot(after["LON"], after["LAT"], linewidth=1.4, color="#2b7bba", label="Trajectory", zorder=3)
    interpolated_points = after.loc[after["is_interpolated"]]
    if not interpolated_points.empty:
        axes[1].scatter(
            interpolated_points["LON"],
            interpolated_points["LAT"],
            s=10,
            color="#d7301f",
            label="Interpolated points",
            zorder=4,
        )
    axes[1].set_title("After interpolation")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def generate_validation_figures(
    processed_dir: Path,
    figures_dir: Path,
    bbox: BBox,
    tile_zoom: int = DEFAULT_TILE_ZOOM,
) -> dict[str, Path]:
    ensure_directory(figures_dir)
    trajectories_path = processed_dir / "trajectories_clean.parquet"
    if not trajectories_path.exists():
        raise FileNotFoundError(f"Processed trajectories not found: {trajectories_path}")

    tile_cache_dir = figures_dir / ".tile_cache"
    frame = pd.read_parquet(trajectories_path, columns=["trajectory_id", "LON", "LAT", "VesselType", "is_interpolated"])
    all_path = figures_dir / "all_cleaned_trajectories.png"
    random_path = figures_dir / "random_50_trajectories.png"
    interpolation_path = figures_dir / "interpolation_example.png"

    plot_all_trajectories(
        frame=frame,
        bbox=bbox,
        output_path=all_path,
        tile_cache_dir=tile_cache_dir,
        tile_zoom=tile_zoom,
    )
    plot_random_trajectories(
        frame=frame,
        bbox=bbox,
        output_path=random_path,
        tile_cache_dir=tile_cache_dir,
        tile_zoom=tile_zoom,
        sample_size=50,
    )
    plot_interpolation_example(
        processed_dir / "interpolation_example.parquet",
        interpolation_path,
        tile_cache_dir=tile_cache_dir,
        tile_zoom=tile_zoom,
    )
    LOGGER.info("Saved validation figures to %s", figures_dir)
    return {
        "all_trajectories": all_path,
        "random_trajectories": random_path,
        "interpolation_example": interpolation_path,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Plot validation figures for processed AIS trajectories.")
    parser.add_argument("--config", type=Path, help="Path to YAML configuration file.")
    parser.add_argument("--processed-dir", type=Path, help="Processed data directory.")
    parser.add_argument("--figures-dir", type=Path, help="Directory for output figures.")
    parser.add_argument("--min-lon", type=float, help="Minimum longitude override.")
    parser.add_argument("--max-lon", type=float, help="Maximum longitude override.")
    parser.add_argument("--min-lat", type=float, help="Minimum latitude override.")
    parser.add_argument("--max-lat", type=float, help="Maximum latitude override.")
    parser.add_argument("--tile-zoom", type=int, default=DEFAULT_TILE_ZOOM, help="Basemap tile zoom level.")
    parser.add_argument("--log-level", type=str, default="INFO", help="Logging level.")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    configure_logging(args.log_level)
    config: PipelineConfig | None = load_pipeline_config(args.config) if args.config else None
    processed_dir = args.processed_dir or (config.paths.processed_dir if config else Path("data/processed"))
    figures_dir = args.figures_dir or (config.paths.figures_dir if config else Path("reports/figures"))
    if config:
        bbox = BBox(
            min_lon=args.min_lon if args.min_lon is not None else config.bbox.min_lon,
            max_lon=args.max_lon if args.max_lon is not None else config.bbox.max_lon,
            min_lat=args.min_lat if args.min_lat is not None else config.bbox.min_lat,
            max_lat=args.max_lat if args.max_lat is not None else config.bbox.max_lat,
        )
    else:
        bbox = BBox(
            min_lon=args.min_lon if args.min_lon is not None else -74.18,
            max_lon=args.max_lon if args.max_lon is not None else -73.88,
            min_lat=args.min_lat if args.min_lat is not None else 40.48,
            max_lat=args.max_lat if args.max_lat is not None else 40.72,
        )
    generate_validation_figures(processed_dir=processed_dir, figures_dir=figures_dir, bbox=bbox, tile_zoom=args.tile_zoom)
    return 0
