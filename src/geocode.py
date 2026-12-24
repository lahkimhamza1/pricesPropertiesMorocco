"""Neighborhood geocoding via Google Places API (New) for the Morocco project.

Infers an approximate GPS location for each (city, neighborhood) pair from
the listing database, following the cost-optimized pattern of the Places API
(New) guide (resources/placeAPIGoogle.md):

  Step 1: Text Search with X-Goog-FieldMask "places.id"   -> IDs-only tier (free)
  Step 2: Place Details with "...,location,formattedAddress" -> Essentials tier

Centroids are cached in the neighborhood_location table (see src/db.py).
Google's storage policy is respected: only place_id is stored permanently,
and cached lat/lng are refreshed after CACHE_DAYS (30 days max). Listings'
own property_location pins (from Mubawab detail pages) are never modified;
this table is a parallel neighborhood-level approximation.

Usage:
    python -m src.geocode                 # resolve all missing/stale neighborhoods
    python -m src.geocode --city Casablanca --limit 5
    python -m src.geocode --report        # resolution report, no API calls
    python -m src.geocode --force         # re-resolve even fresh cache entries
"""

from __future__ import annotations

import argparse
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

try:  # package import (python -m src.geocode) or script import (python src/geocode.py)
    from .db import (DEFAULT_DB_PATH, get_connection, get_neighborhood_location,
                     upsert_neighborhood_location)
except ImportError:
    from db import (DEFAULT_DB_PATH, get_connection, get_neighborhood_location,
                    upsert_neighborhood_location)

BASE_URL = "https://places.googleapis.com/v1"

# Google policy: cached lat/lng may not be kept beyond 30 days.
CACHE_DAYS = 30

# Morocco bounding box (~26.8-35.9 N, ~13.2 W-0.9 E): rejects wrong-country
# matches when a neighborhood label is ambiguous.
MOROCCO_BBOX = (26.8, 35.9, -13.2, -0.9)  # (lat_min, lat_max, lng_min, lng_max)

# Politeness between API calls (seconds).
DELAY_RANGE = (0.5, 1.2)

_LANG = "fr"
_REGION = "ma"


def load_api_key(env_path: str | Path | None = None) -> str:
    """API key from GOOGLE_MAPS_API_KEY / googlePlaceAPIkey env var or .env file.

    python-dotenv is not a project dependency, so the .env file is parsed
    with a minimal key=value reader (comments and blank lines ignored).
    """
    for var in ("GOOGLE_MAPS_API_KEY", "googlePlaceAPIkey"):
        value = os.environ.get(var)
        if value:
            return value.strip()

    path = Path(env_path) if env_path else Path(__file__).resolve().parent.parent / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            if key.strip() in ("GOOGLE_MAPS_API_KEY", "googlePlaceAPIkey"):
                value = value.strip().strip("'\"")
                if value:
                    return value

    raise SystemExit(
        "No Google Maps API key found. Set GOOGLE_MAPS_API_KEY in the environment "
        "or googlePlaceAPIkey=... in the .env file at the project root."
    )


def _request(session: requests.Session, method: str, url: str, *,
             headers: dict, json_body: dict | None = None,
             retries: int = 3) -> dict:
    """Shared HTTP wrapper: timeout, retries with backoff, Google error surfacing."""
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            resp = session.request(method, url, headers=headers, json=json_body, timeout=15)
            if resp.status_code == 429:  # quota/rate limit: back off harder
                time.sleep(5 * (attempt + 1))
                last_error = requests.HTTPError(f"429 Too Many Requests: {url}")
                continue
            if not resp.ok:
                try:
                    message = resp.json().get("error", {}).get("message", resp.text)
                except ValueError:
                    message = resp.text
                raise requests.HTTPError(f"{resp.status_code} {url}: {message}")
            return resp.json()
        except (requests.ConnectionError, requests.Timeout) as exc:
            last_error = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"request failed after {retries} attempts: {last_error}")


def search_place_id(session: requests.Session, api_key: str, text_query: str) -> str | None:
    """Step 1: free IDs-only Text Search. Returns the first place_id or None."""
    body = _request(
        session, "POST", f"{BASE_URL}/places:searchText",
        headers={
            "Content-Type": "application/json",
            "X-Goog-Api-Key": api_key,
            "X-Goog-FieldMask": "places.id",
        },
        json_body={"textQuery": text_query, "languageCode": _LANG, "regionCode": _REGION},
    )
    places = body.get("places") or []
    return places[0].get("id") if places else None


def fetch_place_details(session: requests.Session, api_key: str, place_id: str) -> dict | None:
    """Step 2: Essentials-tier Place Details. Returns location + formatted address."""
    body = _request(
        session, "GET", f"{BASE_URL}/places/{place_id}",
        headers={
            "X-Goog-Api-Key": api_key,
            "X-Goog-FieldMask": "id,formattedAddress,location",
        },
    )
    location = body.get("location")
    if not location or "latitude" not in location or "longitude" not in location:
        return None
    return {
        "place_id": body.get("id", place_id),
        "formatted_address": body.get("formattedAddress"),
        "latitude": location["latitude"],
        "longitude": location["longitude"],
    }


def build_query_variants(neighborhood: str, city: str | None) -> list[str]:
    """Fallback ladder of Text Search queries, most specific first."""
    queries = []
    if city:
        queries.append(f"{neighborhood}, {city}, Maroc")
        queries.append(f"{neighborhood} {city}")
    queries.append(f"{neighborhood}, Maroc")
    return queries


def _in_morocco(latitude: float, longitude: float) -> bool:
    lat_min, lat_max, lng_min, lng_max = MOROCCO_BBOX
    return lat_min <= latitude <= lat_max and lng_min <= longitude <= lng_max


def _cache_is_fresh(row, *, force: bool = False) -> bool:
    if force or row is None or row["latitude"] is None:
        return False
    resolved_at = datetime.fromisoformat(row["resolved_at"])
    return datetime.now(timezone.utc) - resolved_at < timedelta(days=CACHE_DAYS)


def geocode_neighborhood(conn, api_key: str, session: requests.Session,
                         neighborhood_id: int, *, force: bool = False):
    """Resolve one neighborhood to (lat, lng), using/refreshing the cache.

    Returns the coordinates, or None if no query variant produced a usable
    (in-Morocco) result. Writes to neighborhood_location on success.
    """
    row = get_neighborhood_location(conn, neighborhood_id)
    if _cache_is_fresh(row, force=force):
        return row["latitude"], row["longitude"]

    rec = conn.execute(
        """
        SELECT n.neighborhood_id, n.name, c.name AS city
        FROM neighborhood n
        LEFT JOIN city c ON c.city_id = n.city_id
        WHERE n.neighborhood_id = ?
        """,
        (neighborhood_id,),
    ).fetchone()
    if rec is None:
        print(f"[geocode] unknown neighborhood_id {neighborhood_id}")
        return None

    for query in build_query_variants(rec["name"], rec["city"]):
        place_id = search_place_id(session, api_key, query)
        time.sleep(0.2)
        if not place_id:
            continue
        details = fetch_place_details(session, api_key, place_id)
        if not details:
            continue
        lat, lng = details["latitude"], details["longitude"]
        if not _in_morocco(lat, lng):
            print(f"[geocode] '{rec['name']}' -> ({lat:.4f}, {lng:.4f}) outside Morocco "
                  f"via '{query}' - trying next variant")
            continue
        upsert_neighborhood_location(
            conn, neighborhood_id,
            place_id=details["place_id"],
            formatted_address=details["formatted_address"],
            latitude=lat, longitude=lng,
        )
        conn.commit()
        return lat, lng
    return None


def _pending_neighborhoods(conn, *, city: str | None = None, limit: int | None = None,
                           force: bool = False) -> list:
    """Neighborhoods needing resolution: no cache row, stale, or forced."""
    where_city = "WHERE c.name = ? COLLATE NOCASE AND " if city else "WHERE "
    rows = conn.execute(
        f"""
        SELECT n.neighborhood_id, n.name, c.name AS city,
               COUNT(p.property_id) AS listings,
               l.resolved_at, l.latitude
        FROM neighborhood n
        LEFT JOIN city c ON c.city_id = n.city_id
        LEFT JOIN property p ON p.neighborhood_id = n.neighborhood_id
        LEFT JOIN neighborhood_location l ON l.neighborhood_id = n.neighborhood_id
        {where_city}l.neighborhood_id IS NULL OR l.latitude IS NULL
        GROUP BY n.neighborhood_id, n.name, c.name, l.resolved_at, l.latitude
        ORDER BY listings DESC, n.neighborhood_id
        """,
        (city,) if city else (),
    ).fetchall()
    pending = [r for r in rows if not _cache_is_fresh(r, force=force)]
    return pending[:limit] if limit else pending


def resolve_all(conn, api_key: str, *, city: str | None = None, limit: int | None = None,
                force: bool = False) -> dict:
    """Resolve all missing/stale neighborhoods. Resumable; prints progress."""
    pending = _pending_neighborhoods(conn, city=city, limit=limit, force=force)
    print(f"[geocode] {len(pending)} neighborhoods to resolve "
          f"(cache valid {CACHE_DAYS} days{', force-refresh' if force else ''})")

    session = requests.Session()
    resolved, failed = 0, []
    for i, rec in enumerate(pending, start=1):
        label = rec["name"] + (f", {rec['city']}" if rec["city"] else "")
        coords = geocode_neighborhood(conn, api_key, session, rec["neighborhood_id"],
                                      force=force)
        if coords:
            resolved += 1
            print(f"[geocode] {i}/{len(pending)}: {label} -> "
                  f"({coords[0]:.5f}, {coords[1]:.5f})")
        else:
            failed.append(label)
            print(f"[geocode] {i}/{len(pending)}: {label} -> UNRESOLVED")
        time.sleep(0.5)

    print(f"[geocode] done: {resolved} resolved, {len(failed)} unresolved")
    if failed:
        print("[geocode] unresolved: " + "; ".join(failed))
    return {"resolved": resolved, "failed": failed}


def report(conn) -> pd.DataFrame:
    """Resolution report: one row per neighborhood with cache status and listing count."""
    df = pd.read_sql_query(
        """
        SELECT c.name AS city, n.name AS neighborhood,
               COUNT(p.property_id) AS listings,
               l.latitude, l.longitude, l.formatted_address, l.resolved_at,
               CASE WHEN l.latitude IS NULL THEN 'missing'
                    WHEN l.resolved_at < datetime('now', '-30 days') THEN 'stale'
                    ELSE 'fresh' END AS cache_status
        FROM neighborhood n
        LEFT JOIN city c ON c.city_id = n.city_id
        LEFT JOIN property p ON p.neighborhood_id = n.neighborhood_id
        LEFT JOIN neighborhood_location l ON l.neighborhood_id = n.neighborhood_id
        GROUP BY n.neighborhood_id
        ORDER BY c.name, n.name
        """,
        conn,
    )
    print(f"[geocode] {len(df)} neighborhoods, "
          f"{(df['cache_status'] == 'fresh').sum()} fresh, "
          f"{(df['cache_status'] == 'stale').sum()} stale, "
          f"{(df['cache_status'] == 'missing').sum()} missing")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Geocode listing neighborhoods via Google Places API (New).")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH),
                        help="path to the SQLite database")
    parser.add_argument("--city", default=None,
                        help="only resolve neighborhoods of one city (e.g. Casablanca)")
    parser.add_argument("--limit", type=int, default=None,
                        help="max neighborhoods to resolve (smoke tests: 1-3)")
    parser.add_argument("--force", action="store_true",
                        help="re-resolve even fresh cache entries")
    parser.add_argument("--report", action="store_true",
                        help="print the resolution report and make no API calls")
    args = parser.parse_args()

    conn = get_connection(args.db)
    try:
        if args.report:
            report(conn).to_csv("data/neighborhood_geocoding_report.csv", index=False)
            print("[geocode] wrote data/neighborhood_geocoding_report.csv")
            return
        api_key = load_api_key()
        resolve_all(conn, api_key, city=args.city, limit=args.limit, force=args.force)
    finally:
        conn.close()


if __name__ == "__main__":
    main()