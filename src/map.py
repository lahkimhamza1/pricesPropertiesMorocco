"""Price-map visualization for the Morocco property prices project.

Foundation layout (built to be extended later):

  load_price_points()  ->  aggregate_hex()  ->  build_map()

Coordinate selection (--source):
  auto      (default) the property pin when it is valid (present and inside
            the Morocco bounding box), specific (not one of Mubawab's shared
            placeholder pins -- see PIN_BLOB_MIN_LISTINGS) AND within
            --max-deviation-km of its neighborhood centroid (src/geocode.py);
            otherwise the listing is re-centered on the centroid. Each row
            carries the provenance column location_source = 'pin' | 'centroid'.
  pin       original Mubawab detail-page pins only (baseline / comparison).
  centroid  neighborhood centroids only (smoothed, neighborhood-level view).

At high H3 resolutions (> CENTROID_HEX_MAX_RESOLUTION) the centroid-re-centered
listings are kept OUT of the main hexagon grid: re-centering many listings on
one neighborhood centroid creates an artificial spike in a single small H3
cell. They instead feed a coarse approximation layer (resolution 8) rendered
with the same map. Force inclusion with --include-centroid-hex.

Pure-data functions (load/aggregate) are independent of the renderer so the
future extrapolation step can reuse them: it only needs the table of known
hexagons (median price/m2 per H3 cell) as input and can fill empty cells
with interpolated estimates. Empty hexagons are simply absent from the
aggregate table, which makes "known" vs "unknown" areas well defined.
--export-parquet / --export-geojson dump that table for the ML pipeline.

Usage:
    python -m src.map                          # all cities, auto coordinates
    python -m src.map --city Casablanca --resolution 10
    python -m src.map --source centroid        # neighborhood-level view
    python -m src.map --property-type appartement --property-type villa
    python -m src.map --export-geojson maps/hexes.geojson --export-parquet maps/hexes.parquet
"""

from __future__ import annotations

import argparse
import html
import json
import logging
from pathlib import Path

import folium
import folium.plugins
import h3
import numpy as np
import pandas as pd
from branca.colormap import LinearColormap

try:  # package import (python -m src.map) or script import (python src/map.py)
    from .db import DEFAULT_DB_PATH, get_connection
    from .geocode import MOROCCO_BBOX
except ImportError:
    from db import DEFAULT_DB_PATH, get_connection
    from geocode import MOROCCO_BBOX

logger = logging.getLogger(__name__)

# H3 average hexagon edge length (approx, km) per resolution, for logging.
H3_EDGE_KM = {6: 14.0, 7: 5.4, 8: 2.0, 9: 0.75, 10: 0.28, 11: 0.10}

# Quality filters for turning raw listings into usable price/m2 observations.
# These are applied in SQL (WHERE clause) so junk rows never reach pandas.
MIN_SURFACE_M2 = 20.0        # tiny "surfaces" are data errors
MIN_PRICE_MAD = 100_000      # below this the price is surely wrong/missing
PRICE_PER_M2_RANGE = (1_000, 40_000)  # MAD/m2 sanity band for Morocco

# Coordinate selection (see module docstring): in 'auto' mode a pin farther
# than this from its neighborhood centroid is treated as unreliable (bad
# scraper placeholder or wrong-city match) and re-centered on the centroid.
DEFAULT_MAX_DEVIATION_KM = 10.0

# Placeholder-pin detection. Mubawab gives one placeholder pin to every
# listing in a town that lacks a precise address, so a single coordinate can
# be shared by dozens of listings. Pins are rounded to PIN_DECIMALS before
# grouping so float-formatting jitter cannot split a blob. A pin is
# non-specific when EITHER:
#   - it is shared by >= PIN_BLOB_MIN_LISTINGS listings spanning
#     >= PIN_BLOB_MIN_NEIGHBORHOODS neighborhoods, OR
#   - it is shared by >= SINGLE_HOOD_BLOB_MIN_LISTINGS listings with
#     >= SINGLE_HOOD_BLOB_MIN_TITLES distinct titles (a single-neighborhood
#     placeholder blob would otherwise pass the neighborhood test).
PIN_DECIMALS = 5
PIN_BLOB_MIN_LISTINGS = 5
PIN_BLOB_MIN_NEIGHBORHOODS = 2
SINGLE_HOOD_BLOB_MIN_LISTINGS = 15
SINGLE_HOOD_BLOB_MIN_TITLES = 5

# Centroid-re-centered listings only feed hexagons at this resolution or
# coarser (see module docstring); finer grids use pins only.
CENTROID_HEX_MAX_RESOLUTION = 8

# Color scale: cheap (light yellow) -> expensive (dark red).
PRICE_COLORS = ["#ffffcc", "#ffeda0", "#fed976", "#feb24c",
                "#fd8d3c", "#fc4e2a", "#e31a1c", "#800026"]

# Coarse approximation layer (neighborhood centroids at low resolution).
COARSE_COLOR = "#4c78a8"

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


def _haversine_km(lat1, lng1, lat2, lng2) -> np.ndarray:
    """Great-circle distance in km between coordinate arrays (NaN-safe)."""
    r = 6371.0088
    lat1, lng1, lat2, lng2 = (np.radians(x) for x in (lat1, lng1, lat2, lng2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lng2 - lng1) / 2) ** 2)
    # Floating-point drift can push `a` slightly outside [0, 1] -> NaN.
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _pin_is_valid(latitude: pd.Series, longitude: pd.Series) -> pd.Series:
    """True where a pin is present and inside the Morocco bounding box."""
    lat_min, lat_max, lng_min, lng_max = MOROCCO_BBOX
    return (latitude.notna() & longitude.notna()
            & latitude.between(lat_min, lat_max)
            & longitude.between(lng_min, lng_max))


def _pin_non_specific(df: pd.DataFrame) -> pd.Series:
    """True for pins that are shared placeholders rather than real addresses.

    Pins are rounded to PIN_DECIMALS before grouping (portal coordinates can
    differ by ~1e-7 degrees for the "same" pin). Two blob patterns are
    detected (see the constants' comment): multi-neighborhood blobs and
    single-neighborhood blobs with many distinct listing titles.
    """
    pin_lat = df["pin_latitude"].round(PIN_DECIMALS)
    pin_lng = df["pin_longitude"].round(PIN_DECIMALS)
    pin_group = df.groupby([pin_lat, pin_lng])
    # transform() keeps the result aligned to df's index (no merge, no row
    # changes); rows with NaN pins get NaN stats -> False below.
    size = pin_group["property_id"].transform("size")
    n_hoods = pin_group["neighborhood_id"].transform("nunique")
    n_titles = pin_group["title"].transform("nunique")
    multi_hood = ((size >= PIN_BLOB_MIN_LISTINGS)
                  & (n_hoods >= PIN_BLOB_MIN_NEIGHBORHOODS))
    single_hood = ((size >= SINGLE_HOOD_BLOB_MIN_LISTINGS)
                   & (n_titles >= SINGLE_HOOD_BLOB_MIN_TITLES))
    return multi_hood | single_hood


def _resolve_coordinates(df: pd.DataFrame, *, source: str,
                         max_deviation_km: float) -> pd.DataFrame:
    """Pick (latitude, longitude, location_source) per listing.

    'auto': pin when valid (Morocco bbox), specific (not a placeholder blob,
    see _pin_non_specific) and within max_deviation_km of the neighborhood
    centroid (or when no centroid exists to compare against); otherwise the
    centroid. 'pin'/'centroid': force one source. Listings with no usable
    coordinate are dropped. Logs the provenance breakdown.
    """
    pin_lat, pin_lng = df["pin_latitude"], df["pin_longitude"]
    hood_lat, hood_lng = df["hood_latitude"], df["hood_longitude"]

    pin_valid = _pin_is_valid(pin_lat, pin_lng)
    hood_valid = hood_lat.notna() & hood_lng.notna()
    distance_km = np.where(pin_valid & hood_valid,
                           _haversine_km(pin_lat, pin_lng, hood_lat, hood_lng),
                           np.nan)

    pin_non_specific = _pin_non_specific(df)

    if source == "pin":
        use_pin = pin_valid
        use_hood = pd.Series(False, index=df.index)
    elif source == "centroid":
        use_pin = pd.Series(False, index=df.index)
        use_hood = hood_valid
    else:  # auto
        # A blob pin is only overridden when a centroid exists to replace it.
        pin_trustworthy = pin_valid & (~pin_non_specific | ~hood_valid)
        use_pin = pin_trustworthy & (~hood_valid | (distance_km <= max_deviation_km))
        use_hood = ~use_pin & hood_valid

    df = df.assign(
        latitude=np.where(use_pin, pin_lat, np.where(use_hood, hood_lat, np.nan)),
        longitude=np.where(use_pin, pin_lng, np.where(use_hood, hood_lng, np.nan)),
        location_source=np.select([use_pin, use_hood], ["pin", "centroid"], default=""),
    )
    n_pin = int((df["location_source"] == "pin").sum())
    n_hood = int((df["location_source"] == "centroid").sum())
    n_dropped = int(df["latitude"].isna().sum())
    n_blob = int((pin_valid & pin_non_specific).sum())
    blob_note = (f" (dont {n_blob} épingles non spécifiques)"
                 if source == "auto" and n_blob else "")
    logger.info("coordonnées (%s) : %d épingles, %d recencrées sur le quartier%s, "
                "%d supprimées", source, n_pin, n_hood, blob_note, n_dropped)
    return df[df["latitude"].notna()].reset_index(drop=True)


def load_price_points(db_path: str | Path | None = None, *, city: str | None = None,
                      property_types: list[str] | None = None,
                      portal: str | None = None,
                      keep_duplicates: bool = False, source: str = "auto",
                      max_deviation_km: float = DEFAULT_MAX_DEVIATION_KM) -> pd.DataFrame:
    """Load geolocated sale listings with a usable price/m2 as a DataFrame.

    Columns: latitude, longitude, location_source, price_mad, surface_m2,
             price_per_m2, title, property_type, portal, city, neighborhood.

    All quality filters (surface, price, price/m2 band, city, portal,
    property type) are pushed into the SQL WHERE clause. Coordinates come
    from the property pin and/or the neighborhood centroid according to
    `source` (see module docstring); `location_source` records which one
    won per listing. Duplicate re-listings (flagged by src/dedup.py) are
    excluded unless keep_duplicates=True, so hexagon medians don't
    double-count them.
    """
    conn = get_connection(db_path)
    try:
        query = """
            SELECT p.property_id, p.neighborhood_id, p.title, p.property_type,
                   p.price_mad, p.surface_m2,
                   l.latitude  AS pin_latitude,  l.longitude  AS pin_longitude,
                   nl.latitude AS hood_latitude, nl.longitude AS hood_longitude,
                   s.name AS portal, c.name AS city, n.name AS neighborhood
            FROM property p
            LEFT JOIN property_location l      ON l.property_id = p.property_id
            LEFT JOIN neighborhood_location nl ON nl.neighborhood_id = p.neighborhood_id
            LEFT JOIN city c          ON c.city_id = p.city_id
            LEFT JOIN neighborhood n  ON n.neighborhood_id = p.neighborhood_id
            LEFT JOIN source s        ON s.source_id = p.source_id
            WHERE p.transaction_type = 'sale'
              AND p.price_mad IS NOT NULL
              AND p.surface_m2 IS NOT NULL
              AND p.surface_m2 >= ?
              AND p.price_mad >= ?
              AND p.price_mad / p.surface_m2 BETWEEN ? AND ?
        """
        params: list = [MIN_SURFACE_M2, MIN_PRICE_MAD, *PRICE_PER_M2_RANGE]
        if not keep_duplicates:
            query += " AND p.is_duplicate = 0"
        if city:
            query += " AND c.name = ? COLLATE NOCASE"
            params.append(city)
        if portal:
            query += " AND s.name = ? COLLATE NOCASE"
            params.append(portal)
        if property_types:
            query += " AND (" + " OR ".join(
                "p.property_type = ? COLLATE NOCASE" for _ in property_types) + ")"
            params.extend(property_types)
        df = pd.read_sql_query(query, conn, params=params)
    finally:
        conn.close()

    if df.empty:
        return df

    df = df.copy()  # never assign on a (possibly) sliced frame
    df["price_per_m2"] = df["price_mad"] / df["surface_m2"]
    df = _resolve_coordinates(df, source=source, max_deviation_km=max_deviation_km)

    # Exact duplicate observations (e.g. same ad from multiple sources):
    # only among pin-sourced rows, since true duplicates share the same pin.
    # Centroid fallbacks legitimately share coordinates (same neighborhood)
    # and must never be deduplicated against each other. The key includes
    # price/surface/type so distinct listings that happen to share a ratio
    # (e.g. 80 m2 @ 800k and 100 m2 @ 1M, both 10 000 MAD/m2) are kept.
    pin_rows = df[df["location_source"] == "pin"]
    other_rows = df[df["location_source"] != "pin"]
    df = pd.concat([
        pin_rows.drop_duplicates(
            subset=["latitude", "longitude", "price_mad", "surface_m2",
                    "property_type"], keep="last"),
        other_rows,
    ])
    return df.reset_index(drop=True)


def aggregate_hex(df: pd.DataFrame, *, resolution: int = 9,
                  min_count: int = 2) -> pd.DataFrame:
    """Aggregate price/m2 points into H3 hexagons.

    Returns one row per hexagon with: hex_id, center (lat, lng), boundary
    (list of (lat, lng)), median_price_m2, mean_price_m2, p25_price_m2,
    p75_price_m2, count, fallback_count, neighborhood (most common name).
    Median is the hexagon's representative price (robust to outliers) and
    the value the future extrapolation step should propagate; p25/p75 give
    the interquartile range shown in map popups.
    """
    if df.empty:
        return pd.DataFrame(columns=["hex_id", "center", "boundary",
                                     "median_price_m2", "mean_price_m2",
                                     "p25_price_m2", "p75_price_m2", "count",
                                     "fallback_count", "neighborhood"])

    cells = [h3.latlng_to_cell(row.latitude, row.longitude, resolution)
             for row in df.itertuples()]
    df = df.assign(hex_id=cells)
    grouped = df.groupby("hex_id").agg(
        median_price_m2=("price_per_m2", "median"),
        mean_price_m2=("price_per_m2", "mean"),
        p25_price_m2=("price_per_m2", lambda s: float(np.percentile(s, 25))),
        p75_price_m2=("price_per_m2", lambda s: float(np.percentile(s, 75))),
        count=("price_per_m2", "size"),
        # listings re-centered on their neighborhood centroid (blob pins)
        fallback_count=("location_source", lambda s: int((s == "centroid").sum())),
        neighborhood=("neighborhood",
                      lambda s: s.mode().iloc[0] if not s.mode().empty else None),
    )
    grouped = grouped[grouped["count"] >= min_count]

    out = grouped.reset_index()
    out["center"] = [h3.cell_to_latlng(h) for h in out["hex_id"]]
    out["boundary"] = [h3.cell_to_boundary(h) for h in out["hex_id"]]
    return out


def _build_colormap(values: pd.Series, vmin: float | None = None,
                    vmax: float | None = None) -> LinearColormap:
    """Build a percentile-clipped colormap resistant to extreme hex outliers.

    A single luxury hexagon would otherwise compress 90% of a city into pale
    yellow. Bounds default to the 5th-95th percentiles (or the --vmin/--vmax
    CLI flags, so maps of different cities can share an identical scale);
    quantile-spaced stops preserve visual contrast across the bulk of the
    data. Values are clamped by the caller before color lookup.
    """
    if values.empty:
        return LinearColormap(PRICE_COLORS, vmin=1, vmax=2,
                              caption="Prix médian (MAD/m²)")

    lo = float(np.percentile(values, 5)) if vmin is None else float(vmin)
    hi = float(np.percentile(values, 95)) if vmax is None else float(vmax)
    if hi <= lo:  # single-value edge case
        hi = lo + 1.0

    # Quantile stops preserve visual contrast across the bulk of the city.
    quantiles = np.quantile(values.clip(lo, hi), np.linspace(0, 1, len(PRICE_COLORS)))
    if len(np.unique(quantiles)) < len(PRICE_COLORS):
        index = np.linspace(lo, hi, len(PRICE_COLORS)).tolist()
    else:
        index = quantiles.tolist()

    return LinearColormap(
        colors=PRICE_COLORS,
        index=index,
        vmin=lo,
        vmax=hi,
        caption="Prix médian (MAD/m², échelle 5e–95e percentile)",
    )


def _hexes_to_geojson(hexes: pd.DataFrame) -> dict:
    """Convert an aggregated H3 DataFrame to a GeoJSON FeatureCollection."""
    features = []
    for row in hexes.itertuples():
        # h3.cell_to_boundary returns (lat, lng) pairs; GeoJSON requires
        # closed [lng, lat] rings (first point repeated at the end).
        ring = [[lng, lat] for lat, lng in row.boundary]
        ring.append(ring[0])
        features.append({
            "type": "Feature",
            "geometry": {"type": "Polygon", "coordinates": [ring]},
            "properties": {
                "hex_id": row.hex_id,
                "median": round(float(row.median_price_m2)),
                "mean": round(float(row.mean_price_m2)),
                "p25": round(float(row.p25_price_m2)),
                "p75": round(float(row.p75_price_m2)),
                "count": int(row.count),
                "fallback_count": int(row.fallback_count),
                "neighborhood": html.escape(str(row.neighborhood or "—")),
            },
        })
    return {"type": "FeatureCollection", "features": features}


def _count_opacity(count) -> float:
    """Fill opacity grows smoothly with listing count (2 -> ~0.51, 60 -> ~0.76)."""
    return float(min(0.78, 0.35 + 0.14 * np.log1p(count)))


def build_map(hexes: pd.DataFrame, points: pd.DataFrame, *,
              colormap: LinearColormap | None = None,
              show_fallback: bool = False,
              coarse_hexes: pd.DataFrame | None = None,
              coarse_resolution: int = CENTROID_HEX_MAX_RESOLUTION) -> folium.Map:
    """Render the interactive price map (single GeoJSON hex layer + legend).

    Hexagons are drawn as ONE GeoJson layer (prefer_canvas=True) instead of
    thousands of folium.Polygon objects: far smaller HTML and much smoother
    pan/zoom. Fill color uses the percentile-clipped colormap (values are
    clamped to its bounds) and fill opacity grows with the listing count.

    When show_fallback is True, listings whose coordinates were re-centered
    on their neighborhood centroid (location_source == 'centroid') get a
    toggleable QA layer with ONE marker per neighborhood centroid, radius
    scaled by listing count. When coarse_hexes is given (centroid-re-centered
    listings aggregated at a low H3 resolution), it is drawn as a separate
    approximation layer.
    """
    if colormap is None:
        values = hexes["median_price_m2"] if not hexes.empty else [1, 2]
        colormap = _build_colormap(pd.Series(values))

    # prefer_canvas=True keeps Leaflet fast as hexagon coverage expands.
    m = folium.Map(location=[0, 0], tiles=None, prefer_canvas=True)

    # --- hexagon layer: one GeoJSON FeatureCollection -------------------
    if not hexes.empty:
        def _hex_style(feature):
            props = feature["properties"]
            # Clamp before color lookup: outliers beyond the 5e-95e bounds
            # map to the end colors instead of breaking the scale.
            value = min(max(props["median"], colormap.vmin), colormap.vmax)
            return {
                "fillColor": colormap(value),
                "color": "#444444",
                "weight": 0.6,
                "fillOpacity": _count_opacity(props["count"]),
            }

        folium.GeoJson(
            _hexes_to_geojson(hexes),
            name="Hexagones (prix médian)",
            style_function=_hex_style,
            tooltip=folium.GeoJsonTooltip(
                fields=["neighborhood", "median", "p25", "p75", "count"],
                aliases=["Quartier :", "Médiane (MAD/m²) :", "Q1 (MAD/m²) :",
                         "Q3 (MAD/m²) :", "Annonces :"],
                localize=True,
            ),
            popup=folium.GeoJsonPopup(
                fields=["neighborhood", "median", "p25", "p75", "count",
                        "mean", "fallback_count"],
                aliases=["Quartier :", "Prix médian (MAD/m²) :",
                         "Q1 (MAD/m²) :", "Q3 (MAD/m²) :", "Annonces :",
                         "Moyenne (MAD/m²) :", "dont recencrées :"],
                localize=True,
                max_width=280,
            ),
        ).add_to(m)

        # Auto-fit the viewport to the 2nd-98th percentiles of hexagon
        # centers so multi-city views frame the data without being thrown
        # off by a stray outlier (a fixed zoom_start=12 broke that).
        lats = np.array([c[0] for c in hexes["center"]])
        lngs = np.array([c[1] for c in hexes["center"]])
        bounds = ([[float(np.percentile(lats, 2)), float(np.percentile(lngs, 2))],
                   [float(np.percentile(lats, 98)), float(np.percentile(lngs, 98))]])
        try:
            m.fit_bounds(bounds)
        except ValueError:  # degenerate bounds (e.g. a single point)
            m.location = [float(lats.median()), float(lngs.median())]
            m.zoom_start = 12

    # --- coarse approximation layer (neighborhood centroids) ------------
    if coarse_hexes is not None and not coarse_hexes.empty:
        def _coarse_style(feature):
            return {
                "fillColor": COARSE_COLOR,
                "color": COARSE_COLOR,
                "weight": 0.6,
                "fillOpacity": _count_opacity(feature["properties"]["count"]),
            }

        folium.GeoJson(
            _hexes_to_geojson(coarse_hexes),
            name=f"Quartiers approximatifs (rés. {coarse_resolution})",
            style_function=_coarse_style,
            tooltip=folium.GeoJsonTooltip(
                fields=["neighborhood", "median", "count"],
                aliases=["Quartier (approx.) :", "Médiane (MAD/m²) :",
                         "Annonces :"],
                localize=True,
            ),
        ).add_to(m)

    # --- density layer: raw points, unweighted ---------------------------
    # folium's HeatMap SUMS weights per pixel, so weighting by price/m2
    # would make ten cheap listings look "hotter" than one luxury listing.
    # Unweighted, this layer honestly shows listing density.
    heat_points = [[row.latitude, row.longitude] for row in points.itertuples()]
    heat_layer = folium.FeatureGroup(name="Densité d'annonces (points)", show=False)
    folium.plugins.HeatMap(
        heat_points,
        name="heat",
        radius=18,
        blur=15,
        max_zoom=13,
        gradient={0.2: "blue", 0.4: "lime", 0.6: "yellow", 0.8: "orange", 1.0: "red"},
    ).add_to(heat_layer)
    heat_layer.add_to(m)

    # --- QA layer: listings re-centered on their neighborhood centroid ----
    # ONE marker per neighborhood centroid (stacked identical dots are
    # useless), radius scaled by listing count.
    if show_fallback and "location_source" in points.columns:
        fallback = points[points["location_source"] == "centroid"]
        if not fallback.empty:
            grouped = fallback.groupby(["city", "neighborhood", "latitude",
                                        "longitude"], dropna=False).size()
            fallback_layer = folium.FeatureGroup(
                name="Recentrés sur le quartier", show=True)
            for (city, neighborhood, lat, lng), count in grouped.items():
                folium.CircleMarker(
                    location=(lat, lng),
                    radius=float(min(12, 3 + 1.5 * np.log1p(count))),
                    color="#1f77b4",
                    weight=1.5,
                    fill=True,
                    fill_color="#1f77b4",
                    fill_opacity=0.6,
                    tooltip=html.escape(
                        f"{neighborhood or '?'}, {city or '?'} — "
                        f"{int(count)} annonces recentrées sur le centre du quartier"),
                ).add_to(fallback_layer)
            fallback_layer.add_to(m)

    # --- basemap layers (toggleable; Esri, no API key needed) -----------
    for name, url in BASE_TILES.items():
        folium.TileLayer(
            tiles=url, attr=BASE_TILES_ATTR, name=name, overlay=False, control=True,
        ).add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    colormap.add_to(m)
    return m


def export_hexagons(hexes: pd.DataFrame, *, resolution: int,
                    parquet_path: str | Path | None = None,
                    geojson_path: str | Path | None = None) -> list[Path]:
    """Dump the aggregated hexagon table for the ML pipeline / web frontend.

    Parquet: one flat row per hexagon (hex_id, center_lat/lng, median, mean,
    p25, p75, count, fallback_count, neighborhood, resolution) -- ready to
    join Overture/OSM features on hex_id without re-querying SQLite.
    GeoJSON: the same features as the map's hexagon layer, ready for
    tippecanoe/PMTiles or a MapLibre/Deck.gl frontend.
    """
    written: list[Path] = []
    if parquet_path:
        out = hexes.drop(columns=["boundary"]).copy()
        out["center_lat"] = [c[0] for c in out["center"]]
        out["center_lng"] = [c[1] for c in out["center"]]
        out = out.drop(columns=["center"])
        out.insert(0, "resolution", resolution)
        path = Path(parquet_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(path, index=False)
        logger.info("export parquet : %s (%d hexagones)", path.resolve(), len(out))
        written.append(path)
    if geojson_path:
        path = Path(geojson_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(_hexes_to_geojson(hexes), ensure_ascii=False),
                        encoding="utf-8")
        logger.info("export geojson : %s (%d hexagones)", path.resolve(), len(hexes))
        written.append(path)
    return written


def render(db_path: str | Path | None = None, *, city: str | None = None,
           property_types: list[str] | None = None, portal: str | None = None,
           resolution: int = 9, min_count: int = 2,
           keep_duplicates: bool = False, source: str = "auto",
           max_deviation_km: float = DEFAULT_MAX_DEVIATION_KM,
           vmin: float | None = None, vmax: float | None = None,
           include_centroid_hex: bool = False,
           show_fallback: bool | None = None,
           export_parquet: str | Path | None = None,
           export_geojson: str | Path | None = None,
           output: str | Path = "maps/prices.html") -> Path:
    """Load -> aggregate -> render. Returns the path of the written HTML.

    show_fallback=None (default) shows the QA marker layer only in 'auto'
    mode when at least one listing was re-centered on its centroid.

    At resolution > CENTROID_HEX_MAX_RESOLUTION (auto mode, unless
    include_centroid_hex), centroid-re-centered listings are excluded from
    the main hex grid and aggregated separately at CENTROID_HEX_MAX_RESOLUTION
    into a coarse approximation layer (see module docstring).
    """
    points = load_price_points(db_path, city=city, property_types=property_types,
                               portal=portal, keep_duplicates=keep_duplicates,
                               source=source, max_deviation_km=max_deviation_km)
    if points.empty:
        raise SystemExit("No geolocated listings with usable price/m2 in the database.")

    # Split off centroid rows when the main grid is finer than the centroid
    # layer: many re-centered listings on one centroid would create an
    # artificial spike inside a single small H3 cell.
    coarse_hexes = None
    centroid_rows = (points[points["location_source"] == "centroid"]
                     if "location_source" in points.columns else points.iloc[:0])
    if (source == "auto" and not include_centroid_hex
            and resolution > CENTROID_HEX_MAX_RESOLUTION and not centroid_rows.empty):
        pin_points = points[points["location_source"] != "centroid"]
        logger.info("%d annonces recencrées exclues des hexagones rés. %d "
                    "-> couche approximative rés. %d",
                    len(centroid_rows), resolution, CENTROID_HEX_MAX_RESOLUTION)
        coarse_hexes = aggregate_hex(centroid_rows,
                                     resolution=CENTROID_HEX_MAX_RESOLUTION,
                                     min_count=3)
        points = pin_points

    hexes = aggregate_hex(points, resolution=resolution, min_count=min_count)
    edge = H3_EDGE_KM.get(resolution)
    logger.info("%d listings -> %d hexagons (résolution %d%s)", len(points),
                len(hexes), resolution, f", ~{edge} km d'arête" if edge else "")
    if hexes.empty:
        raise SystemExit("No hexagons with enough listings; lower --min-count.")

    if show_fallback is None:
        show_fallback = (source == "auto"
                         and "location_source" in points.columns
                         and bool((points["location_source"] == "centroid").any()))
    colormap = _build_colormap(hexes["median_price_m2"], vmin=vmin, vmax=vmax)
    m = build_map(hexes, points, colormap=colormap, show_fallback=show_fallback,
                  coarse_hexes=coarse_hexes)
    out_path = Path(output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    m.save(str(out_path))
    logger.info("wrote %s", out_path.resolve())

    if export_parquet or export_geojson:
        export_hexagons(hexes, resolution=resolution,
                        parquet_path=export_parquet, geojson_path=export_geojson)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the property price map.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH),
                        help="path to the SQLite database")
    parser.add_argument("--city", default=None,
                        help="only show one city (e.g. Casablanca)")
    parser.add_argument("--property-type", action="append", default=None,
                        dest="property_types", metavar="TYPE",
                        help="only this property type, repeatable "
                             "(e.g. --property-type appartement --property-type villa); "
                             "default: all types (land/villas skew the median)")
    parser.add_argument("--portal", default=None,
                        help="only listings from one source portal (e.g. mubawab, avito)")
    parser.add_argument("--resolution", type=int, default=9,
                        help="H3 resolution 6-11 (9 ~ 0.75 km hexagons)")
    parser.add_argument("--min-count", type=int, default=2,
                        help="min listings per hexagon to draw it (default: 2)")
    parser.add_argument("--keep-duplicates", action="store_true",
                        help="include duplicate re-listings flagged by src/dedup.py")
    parser.add_argument("--source", choices=["auto", "pin", "centroid"], default="auto",
                        help="coordinate source: auto = pin when valid and within "
                             "--max-deviation-km of its neighborhood centroid, else "
                             "centroid; pin/centroid force a single source")
    parser.add_argument("--max-deviation-km", type=float,
                        default=DEFAULT_MAX_DEVIATION_KM,
                        help="auto mode: a pin farther than this from its "
                             "neighborhood centroid is re-centered (default: 10)")
    parser.add_argument("--vmin", type=float, default=None,
                        help="color scale lower bound (default: 5th percentile of "
                             "hexagon medians)")
    parser.add_argument("--vmax", type=float, default=None,
                        help="color scale upper bound (default: 95th percentile); "
                             "share the same bounds across cities to compare maps")
    parser.add_argument("--include-centroid-hex", action="store_true",
                        help=f"include centroid-re-centered listings in the main "
                             f"hex grid even above resolution "
                             f"{CENTROID_HEX_MAX_RESOLUTION} (creates artificial "
                             f"spikes; default: coarse approximation layer instead)")
    parser.add_argument("--show-fallback", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="QA layer marking centroid-re-centered listings "
                             "(default: on in auto mode when needed)")
    parser.add_argument("--export-parquet", default=None, metavar="PATH",
                        help="also write the aggregated hexagons to this .parquet "
                             "file (ML training table)")
    parser.add_argument("--export-geojson", default=None, metavar="PATH",
                        help="also write the hexagon layer to this .geojson file "
                             "(tippecanoe/PMTiles, MapLibre/Deck.gl frontend)")
    parser.add_argument("--output", default="maps/prices.html",
                        help="output HTML path (default: maps/prices.html)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="[map] %(message)s")
    render(args.db, city=args.city, property_types=args.property_types,
           portal=args.portal, resolution=args.resolution,
           min_count=args.min_count, keep_duplicates=args.keep_duplicates,
           source=args.source, max_deviation_km=args.max_deviation_km,
           vmin=args.vmin, vmax=args.vmax,
           include_centroid_hex=args.include_centroid_hex,
           show_fallback=args.show_fallback,
           export_parquet=args.export_parquet, export_geojson=args.export_geojson,
           output=args.output)


if __name__ == "__main__":
    main()