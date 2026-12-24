"""SQLite storage layer for the Morocco property prices project.

The schema is designed to hold listings from multiple sources (Mubawab,
Avito, ...) without duplication between sources: each source keeps its own
record keyed by (source_id, external_id). Cross-source deduplication (same
flat listed on two sites) is a later cleaning step.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "properties.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS source (
    source_id INTEGER PRIMARY KEY AUTOINCREMENT,
    name      TEXT NOT NULL UNIQUE
);

CREATE TABLE IF NOT EXISTS city (
    city_id    INTEGER PRIMARY KEY AUTOINCREMENT,
    name       TEXT NOT NULL UNIQUE,
    region     TEXT,
    is_coastal INTEGER,             -- 0/1, nullable until metadata step
    population INTEGER,
    area_km2   REAL,
    extra      TEXT                 -- JSON blob for future metadata
);

CREATE TABLE IF NOT EXISTS neighborhood (
    neighborhood_id INTEGER PRIMARY KEY AUTOINCREMENT,
    city_id         INTEGER NOT NULL REFERENCES city(city_id),
    name            TEXT NOT NULL,
    UNIQUE (city_id, name)
);

CREATE TABLE IF NOT EXISTS property (
    property_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    source_id        INTEGER NOT NULL REFERENCES source(source_id),
    external_id      TEXT NOT NULL,              -- ad id on the source site
    listing_url      TEXT,
    title            TEXT,
    transaction_type TEXT DEFAULT 'sale',        -- 'sale' | 'rent'
    property_type    TEXT,                       -- appartement, villa, ...
    price_mad        REAL,
    currency         TEXT DEFAULT 'MAD',
    surface_m2       REAL,
    rooms            INTEGER,
    bedrooms         INTEGER,
    bathrooms        INTEGER,
    description      TEXT,
    is_active        INTEGER DEFAULT 1,
    first_seen_at    TEXT NOT NULL,
    last_seen_at     TEXT NOT NULL,
    city_id          INTEGER REFERENCES city(city_id),
    neighborhood_id  INTEGER REFERENCES neighborhood(neighborhood_id),
    UNIQUE (source_id, external_id)
);

CREATE TABLE IF NOT EXISTS property_location (
    property_id   INTEGER PRIMARY KEY REFERENCES property(property_id),
    latitude      REAL,
    longitude     REAL,
    location_type TEXT DEFAULT 'approx'          -- 'approx' | 'exact'
);

-- Neighborhood centroids resolved via Google Places API (see src/geocode.py).
-- Google storage policy: only place_id may be stored permanently; latitude/
-- longitude are a cache that must be refreshed after 30 days (resolved_at).
CREATE TABLE IF NOT EXISTS neighborhood_location (
    neighborhood_id   INTEGER PRIMARY KEY REFERENCES neighborhood(neighborhood_id),
    place_id          TEXT NOT NULL,
    formatted_address TEXT,
    latitude          REAL,
    longitude         REAL,
    resolved_at       TEXT NOT NULL,             -- ISO UTC timestamp
    location_type     TEXT DEFAULT 'approx'      -- 'approx' | 'exact'
);

CREATE INDEX IF NOT EXISTS idx_property_city         ON property(city_id);
CREATE INDEX IF NOT EXISTS idx_property_price        ON property(price_mad);
CREATE INDEX IF NOT EXISTS idx_property_neighborhood ON property(neighborhood_id);
"""

# Columns added after the initial schema, applied idempotently by _migrate().
_MIGRATIONS = [
    # Duplicate detection (see src/dedup.py): flagged listings are excluded
    # from price statistics; duplicate_of points at the original listing.
    ("property", "is_duplicate", "INTEGER DEFAULT 0"),
    ("property", "duplicate_of", "INTEGER REFERENCES property(property_id)"),
]


def _migrate(conn: sqlite3.Connection) -> None:
    """Add missing columns from _MIGRATIONS (safe to run on every startup)."""
    existing = {row[1] for row in conn.execute("PRAGMA table_info(property)")}
    for table, column, ddl in _MIGRATIONS:
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {ddl}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open (and initialize if needed) the SQLite database."""
    path = Path(db_path) if db_path else DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(_SCHEMA)
    _migrate(conn)
    return conn

def get_or_create_neighborhood(conn: sqlite3.Connection, city_id: int, name: str) -> int:
    conn.execute(
        "INSERT INTO neighborhood(city_id, name) VALUES(?, ?) "
        "ON CONFLICT(city_id, name) DO NOTHING",
        (city_id, name),
    )
    row = conn.execute(
        "SELECT neighborhood_id FROM neighborhood WHERE city_id = ? AND name = ?",
        (city_id, name),
    ).fetchone()
    return row["neighborhood_id"]


def upsert_property(conn: sqlite3.Connection, *, source_id: int, external_id: str,
                    city_id: int | None = None, neighborhood_id: int | None = None,
                    **fields) -> int:
    """Insert or update a listing. Re-scrapes refresh price/last_seen_at, never duplicate."""
    now = _utc_now()
    columns = {
        "listing_url": None, "title": None, "transaction_type": "sale",
        "property_type": None, "price_mad": None, "currency": "MAD",
        "surface_m2": None, "rooms": None, "bedrooms": None, "bathrooms": None,
        "description": None,
    }
    columns.update({k: v for k, v in fields.items() if k in columns})

    conn.execute(
        """
        INSERT INTO property (source_id, external_id, listing_url, title, transaction_type,
                              property_type, price_mad, currency, surface_m2, rooms, bedrooms,
                              bathrooms, description, is_active, first_seen_at, last_seen_at,
                              city_id, neighborhood_id)
        VALUES (:source_id, :external_id, :listing_url, :title, :transaction_type,
                :property_type, :price_mad, :currency, :surface_m2, :rooms, :bedrooms,
                :bathrooms, :description, 1, :now, :now, :city_id, :neighborhood_id)
        ON CONFLICT (source_id, external_id) DO UPDATE SET
            listing_url     = excluded.listing_url,
            title           = excluded.title,
            property_type   = COALESCE(excluded.property_type, property.property_type),
            price_mad       = excluded.price_mad,
            surface_m2      = COALESCE(excluded.surface_m2, property.surface_m2),
            rooms           = COALESCE(excluded.rooms, property.rooms),
            bedrooms        = COALESCE(excluded.bedrooms, property.bedrooms),
            bathrooms       = COALESCE(excluded.bathrooms, property.bathrooms),
            description     = COALESCE(excluded.description, property.description),
            neighborhood_id = COALESCE(excluded.neighborhood_id, property.neighborhood_id),
            city_id         = COALESCE(excluded.city_id, property.city_id),
            is_active       = 1,
            last_seen_at    = excluded.last_seen_at
        """,
        {**columns, "source_id": source_id, "external_id": external_id,
         "city_id": city_id, "neighborhood_id": neighborhood_id, "now": now},
    )
    row = conn.execute(
        "SELECT property_id FROM property WHERE source_id = ? AND external_id = ?",
        (source_id, external_id),
    ).fetchone()
    return row["property_id"]


def upsert_location(conn: sqlite3.Connection, property_id: int,
                    latitude: float, longitude: float,
                    location_type: str = "approx") -> None:
    conn.execute(
        """
        INSERT INTO property_location (property_id, latitude, longitude, location_type)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(property_id) DO UPDATE SET
            latitude = excluded.latitude,
            longitude = excluded.longitude,
            location_type = excluded.location_type
        """,
        (property_id, latitude, longitude, location_type),
    )


def has_location(conn: sqlite3.Connection, property_id: int) -> bool:
    row = conn.execute(
        "SELECT 1 FROM property_location WHERE property_id = ? AND latitude IS NOT NULL",
        (property_id,),
    ).fetchone()
    return row is not None


def get_neighborhood_location(conn: sqlite3.Connection, neighborhood_id: int) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM neighborhood_location WHERE neighborhood_id = ?",
        (neighborhood_id,),
    ).fetchone()


def upsert_neighborhood_location(conn: sqlite3.Connection, neighborhood_id: int, *,
                                 place_id: str, formatted_address: str | None,
                                 latitude: float, longitude: float) -> None:
    conn.execute(
        """
        INSERT INTO neighborhood_location
            (neighborhood_id, place_id, formatted_address, latitude, longitude,
             resolved_at, location_type)
        VALUES (?, ?, ?, ?, ?, ?, 'approx')
        ON CONFLICT(neighborhood_id) DO UPDATE SET
            place_id = excluded.place_id,
            formatted_address = excluded.formatted_address,
            latitude = excluded.latitude,
            longitude = excluded.longitude,
            resolved_at = excluded.resolved_at
        """,
        (neighborhood_id, place_id, formatted_address, latitude, longitude, _utc_now()),
    )


def save_listings(conn: sqlite3.Connection, rows: list[dict], *,
                  source_name: str, city_name: str) -> int:
    """Persist a batch of scraped rows. Returns the number of listings saved."""
    source_id = upsert_source(conn, source_name)
    city_id = get_or_create_city(conn, city_name)
    for row in rows:
        neighborhood_name = row.get("neighborhood")
        neighborhood_id = None
        if neighborhood_name:
            neighborhood_id = get_or_create_neighborhood(conn, city_id, neighborhood_name)
        upsert_property(
            conn,
            source_id=source_id,
            external_id=row["external_id"],
            city_id=city_id,
            neighborhood_id=neighborhood_id,
            listing_url=row.get("listing_url"),
            title=row.get("title"),
            transaction_type=row.get("transaction_type", "sale"),
            property_type=row.get("property_type"),
            price_mad=row.get("price_mad"),
            surface_m2=row.get("surface_m2"),
            rooms=row.get("rooms"),
            bedrooms=row.get("bedrooms"),
            bathrooms=row.get("bathrooms"),
            description=row.get("description"),
        )
    conn.commit()
    return len(rows)

def upsert_source(conn: sqlite3.Connection, name: str) -> int:
    conn.execute("INSERT INTO source(name) VALUES(?) ON CONFLICT(name) DO NOTHING", (name,))
    row = conn.execute("SELECT source_id FROM source WHERE name = ?", (name,)).fetchone()
    return row["source_id"]


def get_or_create_city(conn: sqlite3.Connection, name: str) -> int:
    conn.execute("INSERT INTO city(name) VALUES(?) ON CONFLICT(name) DO NOTHING", (name,))
    row = conn.execute("SELECT city_id FROM city WHERE name = ?", (name,)).fetchone()
    return row["city_id"]