"""Duplicate-listing detection for the Morocco property prices project.

Agencies often re-list the same property (same title/surface, slightly
tweaked price, same map pin). Those re-listings would skew hexagon medians,
so src/dedup.py flags them: the NEWER listing of a pair gets
is_duplicate=1 and duplicate_of=<original property_id>.

Matching rules (all must pass for a flagged pair):
  - same city (hard requirement, applied by grouping)
  - normalized title similarity >= TITLE_SIM_THRESHOLD
  - surface within SURFACE_TOLERANCE (when both known)
  - price within PRICE_TOLERANCE (when both known)
  - rooms/bedrooms/bathrooms: any mismatch disqualifies (when both known)
  - property_type: mismatch disqualifies (when both known)
  - GPS distance <= MAX_DISTANCE_M (duplicates pin together; approximate
    pins make this the main guard against false positives)

Within a city, listings are processed oldest-first and greedily clustered:
each listing is compared against already-accepted "originals" only, so a
chain A->B->C collapses to A as the single original. Flags are recomputed
from scratch on every run (idempotent).

Usage:
    python -m src.dedup            # dry-run: print the report, change nothing
    python -m src.dedup --apply    # write flags to the database
"""

from __future__ import annotations

import argparse
import math
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import pandas as pd

try:  # package import (python -m src.dedup) or script import (python src/dedup.py)
    from .db import DEFAULT_DB_PATH, get_connection
except ImportError:
    from db import DEFAULT_DB_PATH, get_connection

TITLE_SIM_THRESHOLD = 0.85
SURFACE_TOLERANCE = 0.05    # ±5%
PRICE_TOLERANCE = 0.15      # ±15%
MAX_DISTANCE_M = 300.0

_QUERY = """
    SELECT p.property_id, p.external_id, p.title, p.price_mad, p.surface_m2,
           p.rooms, p.bedrooms, p.bathrooms, p.property_type, p.first_seen_at,
           l.latitude, l.longitude, c.name AS city
    FROM property p
    JOIN property_location l ON l.property_id = p.property_id
    LEFT JOIN city c ON c.city_id = p.city_id
    WHERE l.latitude IS NOT NULL AND l.longitude IS NOT NULL
      AND l.latitude BETWEEN -90 AND 90 AND l.longitude BETWEEN -180 AND 180
"""


def normalize_text(text: str | None) -> str:
    """Lowercase, strip accents/punctuation so 'Villa à Vendre!' == 'villa a vendre'."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = text.lower()
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def haversine_m(lat1: float, lng1: float, lat2: float, lng2: float) -> float:
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lng2 - lng1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def match_pair(a: pd.Series, b: pd.Series) -> tuple[bool, dict]:
    """Decide whether listing b is a re-listing of listing a. Returns (flag, factors)."""
    factors: dict = {}

    title_sim = SequenceMatcher(None, normalize_text(a["title"]),
                                normalize_text(b["title"])).ratio()
    factors["title_sim"] = round(title_sim, 3)
    if title_sim < TITLE_SIM_THRESHOLD:
        return False, factors

    if a["surface_m2"] and b["surface_m2"]:
        surface_diff = abs(a["surface_m2"] - b["surface_m2"]) / max(a["surface_m2"], b["surface_m2"])
        factors["surface_diff"] = round(surface_diff, 3)
        if surface_diff > SURFACE_TOLERANCE:
            return False, factors

    if a["price_mad"] and b["price_mad"]:
        price_diff = abs(a["price_mad"] - b["price_mad"]) / max(a["price_mad"], b["price_mad"])
        factors["price_diff"] = round(price_diff, 3)
        if price_diff > PRICE_TOLERANCE:
            return False, factors

    for field in ("rooms", "bedrooms", "bathrooms"):
        va, vb = a[field], b[field]
        if va is not None and vb is not None and va != vb:
            factors[f"{field}_mismatch"] = f"{va}!={vb}"
            return False, factors

    if a["property_type"] and b["property_type"] and a["property_type"] != b["property_type"]:
        factors["type_mismatch"] = f"{a['property_type']}!={b['property_type']}"
        return False, factors

    distance_m = haversine_m(a["latitude"], a["longitude"], b["latitude"], b["longitude"])
    factors["distance_m"] = round(distance_m)
    if distance_m > MAX_DISTANCE_M:
        return False, factors

    return True, factors


def find_duplicates(df: pd.DataFrame) -> list[tuple[pd.Series, pd.Series, dict]]:
    """Greedy per-city clustering; returns (original, duplicate, factors) triples."""
    duplicates: list[tuple[pd.Series, pd.Series, dict]] = []
    for city, group in df.groupby("city", dropna=False):
        # Oldest first -> the first sighting of a property becomes its original.
        group = group.sort_values(["first_seen_at", "property_id"])
        originals: list[pd.Series] = []
        for _, listing in group.iterrows():
            for original in originals:
                is_dup, factors = match_pair(original, listing)
                if is_dup:
                    duplicates.append((original, listing, factors))
                    break
            else:
                originals.append(listing)  # not a duplicate of anything -> new original
    return duplicates


def run(db_path: str | Path | None = None, *, apply_flags: bool = False) -> None:
    conn = get_connection(db_path)
    try:
        df = pd.read_sql_query(_QUERY, conn)
        print(f"[dedup] {len(df)} geolocated listings to compare")
        duplicates = find_duplicates(df)
        print(f"[dedup] {len(duplicates)} duplicate listings detected")

        for original, dup, factors in duplicates:
            print(f"  ad {original['external_id']} (property {original['property_id']}) "
                  f"<- duplicate ad {dup['external_id']} (property {dup['property_id']}) "
                  f"| {factors}")

        if not apply_flags:
            print("[dedup] dry-run: no changes written (use --apply to flag duplicates)")
            return

        # Recompute from scratch: clear old flags, then write the new ones.
        conn.execute("UPDATE property SET is_duplicate = 0, duplicate_of = NULL")
        for original, dup, _ in duplicates:
            conn.execute(
                "UPDATE property SET is_duplicate = 1, duplicate_of = ? "
                "WHERE property_id = ?",
                (int(original["property_id"]), int(dup["property_id"])),
            )
        conn.commit()
        print(f"[dedup] flagged {len(duplicates)} listings as duplicates in the database")
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Flag duplicate listings in the database.")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH),
                        help="path to the SQLite database")
    parser.add_argument("--apply", action="store_true",
                        help="write flags to the database (default: dry-run report)")
    args = parser.parse_args()
    run(args.db, apply_flags=args.apply)


if __name__ == "__main__":
    main()