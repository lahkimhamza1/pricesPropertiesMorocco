"""Price-map visualization for the Morocco property prices project.

Foundation layout (built to be extended later):

  load_price_points()  ->  aggregate_hex()  ->  build_map()

Pure-data functions (load/aggregate) are independent of the renderer so the
future extrapolation step can reuse them: it only needs the table of known
hexagons (median price/m2 per H3 cell) as input and can fill empty cells
with interpolated estimates. Empty hexagons are simply absent from the
aggregate table, which makes "known" vs "unknown" areas well defined.

Usage:
    python -m src.map                          # all cities, default settings
    python -m src.map --city Casablanca --resolution 10
"""

from __future__ import annotations

import argparse
from pathlib import Path

import folium
import folium.plugins
import h3
import pandas as pd
from branca.colormap import LinearColormap

try:  # package import (python -m src.map) or script import (python src/map.py)
    from .db import DEFAULT_DB_PATH, get_connection
except ImportError:
    from db import DEFAULT_DB_PATH, get_connection

# H3 average hexagon edge length (approx, km) per resolution, for logging.
H3_EDGE_KM = {6: 14.0, 7: 5.4, 8: 2.0, 9: 0.75, 10: 0.28, 11: 0.10}

# Quality filters for turning raw listings into usable price/m2 observations.
MIN_SURFACE_M2 = 20.0        # tiny "surfaces" are data errors
MIN_PRICE_MAD = 100_000      # below this the price is surely wrong/missing
PRICE_PER_M2_RANGE = (1_000, 40_000)  # MAD/m2 sanity band for Morocco

# Color scale: cheap (light yellow) -> expensive (dark red).
PRICE_COLORS = ["#ffffcc", "#ffeda0", "#fed976", "#feb24c",
                "#fd8d3c", "#fc4e2a", "#e31a1c", "#800026"]

# Basemap tiles. OSM's volunteer servers 403 locally-generated folium maps
# (tile usage policy / missing Referer), so we use Esri's public tiles:
# free for personal use, no API key, no referer restrictions.
BASE_TILES = {
    "Esri Topo": (
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/"
        "MapServer/tile/{z}/{y}/{x}"
    ),
    "Esri Street": (
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/"
        "MapServer/tile/{z}/{y}/{x}"
    ),
}
BASE_TILES_ATTR = "Tiles © Esri — Sources: Esri, USGS, NOAA, NatGeo"


def load_price_points(db_path: str | Path | None = None, *, city: str | None = None,
                      keep_duplicates: bool = False) -> pd.DataFrame:
    """Load geolocated sale listings with a usable price/m2 as a DataFrame.

    Columns: latitude, longitude, price_mad, surface_m2, price_per_m2,
             title, property_type, city, neighborhood.
    Duplicate re-listings (flagged by src/dedup.py) are excluded unless
    keep_duplicates=True, so hexagon medians don't double-count them.
    """
    conn = get_connection(db_path)
    try:
        query = """
            SELECT p.property_id, p.title, p.property_type, p.price_mad, p.surface_m2,
                   l.latitude, l.longitude,
                   c.name AS city, n.name AS neighborhood
            FROM property p
            JOIN property_location l ON l.property_id = p.property_id
            LEFT JOIN city c          ON c.city_id = p.city_id
            LEFT JOIN neighborhood n  ON n.neighborhood_id = p.neighborhood_id
            WHERE p.transaction_type = 'sale'
              AND p.price_mad IS NOT NULL
              AND p.surface_m2 IS NOT NULL
              AND l.latitude IS NOT NULL AND l.longitude IS NOT NULL
              AND l.latitude BETWEEN -90 AND 90
              AND l.longitude BETWEEN -180 AND 180
        """
        params: list = []
        if not keep_duplicates:
            query += " AND p.is_duplicate = 0"
        if city:
            query += " AND c.name = ? COLLATE NOCASE"
            params.append(city)
        df = pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()

    if df.empty:
        return df

    df = df[df["surface_m2"] >= MIN_SURFACE_M2]
    df = df[df["price_mad"] >= MIN_PRICE_MAD]
    df["price_per_m2"] = df["price_mad"] / df["surface_m2"]
    lo, hi = PRICE_PER_M2_RANGE
    df = df[df["price_per_m2"].between(lo, hi)]
    # Exact duplicate observations (e.g. same ad from multiple sources).
    df = df.drop_duplicates(subset=["latitude", "longitude", "price_per_m2"],
                            keep="last")
    return df.reset_index(drop=True)


def aggregate_hex(df: pd.DataFrame, *, resolution: int = 9,
                  min_count: int = 2) -> pd.DataFrame:
    """Aggregate price/m2 points into H3 hexagons.

    Returns one row per hexagon with: hex_id, center (lat, lng), boundary
    (list of (lat, lng)), median_price_m2, mean_price_m2, count. Median is
    used as the hexagon's representative price (robust to outliers) and is
    the value the future extrapolation step should propagate.
    """
    if df.empty:
        return pd.DataFrame(columns=["hex_id", "center", "boundary",
                                     "median_price_m2", "mean_price_m2", "count"])

    cells = [h3.latlng_to_cell(row.latitude, row.longitude, resolution)
             for row in df.itertuples()]
    df = df.assign(hex_id=cells)
    grouped = df.groupby("hex_id")["price_per_m2"].agg(
        median_price_m2="median", mean_price_m2="mean", count="size"
    )
    grouped = grouped[grouped["count"] >= min_count]

    out = grouped.reset_index()
    out["center"] = [h3.cell_to_latlng(h) for h in out["hex_id"]]
    out["boundary"] = [h3.cell_to_boundary(h) for h in out["hex_id"]]
    return out


def _popup_html(median: float, count: int, mean: float) -> str:
    return (
        "<b>Prix médian : {:,.0f} MAD/m²</b><br>"
        "Annonces : {}<br>"
        "Moyenne : {:,.0f} MAD/m²"
    ).format(median, count, mean)


def build_map(hexes: pd.DataFrame, points: pd.DataFrame, *,
              colormap: LinearColormap | None = None) -> folium.Map:
    """Render the interactive price map (hexagons + heat layer + legend)."""
    if colormap is None:
        values = hexes["median_price_m2"] if not hexes.empty else [1, 2]
        colormap = LinearColormap(
            colors=PRICE_COLORS,
            vmin=float(values.min()), vmax=float(values.max()),
            caption="Prix median (MAD/m²)",
        )

    center = [float(points["latitude"].median()), float(points["longitude"].median())]
    m = folium.Map(location=center, zoom_start=12, tiles=None)

    # --- hexagon layer: one polygon per known hexagon -------------------
    hex_layer = folium.FeatureGroup(name="Hexagones (prix median)", show=True)
    for row in hexes.itertuples():
        color = colormap(row.median_price_m2)
        folium.Polygon(
            locations=[(lat, lng) for lat, lng in row.boundary],
            color=color,
            weight=1,
            fill=True,
            fill_color=color,
            fill_opacity=0.65,
            tooltip=f"{row.median_price_m2:,.0f} MAD/m² ({int(row.count)} annonces)",
            popup=folium.Popup(_popup_html(row.median_price_m2, int(row.count),
                                           row.mean_price_m2), max_width=250),
        ).add_to(hex_layer)
    hex_layer.add_to(m)

    # --- heat layer: raw points weighted by price/m2 ---------------------
    heat_points = [
        (row.latitude, row.longitude, float(row.price_per_m2))
        for row in points.itertuples()
    ]
    heat_layer = folium.FeatureGroup(name="Heatmap (points)", show=False)
    folium.plugins.HeatMap(
        heat_points,
        name="heat",
        radius=18,
        blur=15,
        max_zoom=13,
        gradient={0.2: "blue", 0.4: "lime", 0.6: "yellow", 0.8: "orange", 1.0: "red"},
    ).add_to(heat_layer)
    heat_layer.add_to(m)

    # --- basemap layers (toggleable; Esri, no API key needed) -----------
    for name, url in BASE_TILES.items():
        folium.TileLayer(
            tiles=url, attr=BASE_TILES_ATTR, name=name, overlay=False, control=True,
        ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    colormap.add_to(m)
    return m


def render(db_path: str | Path | None = None, *, city: str | None = None,
           resolution: int = 9, min_count: int = 2,
           keep_duplicates: bool = False,
           output: str | Path = "maps/prices.html") -> Path:
    """Load -> aggregate -> render. Returns the path of the written HTML."""
    points = load_price_points(db_path, city=city, keep_duplicates=keep_duplicates)
    if points.empty:
        raise SystemExit("No geolocated listings with usable price/m2 in the database.")
    hexes = aggregate_hex(points, resolution=resolution, min_count=min_count)
    edge = H3_EDGE_KM.get(resolution)
    print(f"[map] {len(points)} listings -> {len(hexes)} hexagons "
          f"(resolution {resolution}" + (f", ~{edge} km edge" if edge else "") + ")")
    if hexes.empty:
        raise SystemExit("No hexagons with enough listings; lower --min-count.")

    m = build_map(hexes, points)
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out_path))
    print(f"[map] wrote {out_path.resolve()}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the property price map.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH),
                        help="path to the SQLite database")
    parser.add_argument("--city", default=None,
                        help="only show one city (e.g. Casablanca)")
    parser.add_argument("--resolution", type=int, default=9,
                        help="H3 resolution 6-11 (9 ~ 0.75 km hexagons)")
    parser.add_argument("--min-count", type=int, default=2,
                        help="min listings per hexagon to draw it (default: 2)")
    parser.add_argument("--keep-duplicates", action="store_true",
                        help="include duplicate re-listings flagged by src/dedup.py")
    parser.add_argument("--output", default="maps/prices.html",
                        help="output HTML path (default: maps/prices.html)")
    args = parser.parse_args()
    render(args.db, city=args.city, resolution=args.resolution,
           min_count=args.min_count, keep_duplicates=args.keep_duplicates,
           output=args.output)


if __name__ == "__main__":
    main()