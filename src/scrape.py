"""Scraper for Mubawab.ma property listings.

Two-phase scraping:
  Phase 1: iterate search-result pages and parse listing cards.
  Phase 2: visit each ad detail page to extract GPS coordinates
           (hidden inputs #latField / #lngField, fallback #mapOpen attrs).

Results are upserted into the SQLite database (see src/db.py) so re-runs
never duplicate listings and GPS enrichment is resumable.
"""

from __future__ import annotations

import argparse
import random
import re
import time
from datetime import date

import pandas as pd
import requests
from bs4 import BeautifulSoup

try:  # package import (python -m src.scrape) or script import (python src/scrape.py)
    from .db import get_connection, has_location, save_listings, upsert_location
except ImportError:
    from db import get_connection, has_location, save_listings, upsert_location

SOURCE_NAME = "mubawab"

CITY_URLS = {
    "casablanca": "https://www.mubawab.ma/fr/ct/casablanca/immobilier-a-vendre",
    "mohammedia": "https://www.mubawab.ma/fr/ct/mohammedia/immobilier-a-vendre",
    "rabat": "https://www.mubawab.ma/fr/ct/rabat/immobilier-a-vendre",
    "skhirat": "https://www.mubawab.ma/fr/ct/skhirat/immobilier-a-vendre",
    "temara": "https://www.mubawab.ma/fr/ct/temara/immobilier-a-vendre",
    "bouznika": "https://www.mubawab.ma/fr/ct/bouznika/immobilier-a-vendre",
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "fr-FR,fr;q=0.9,en;q=0.8",
}

# Search cards expose features as <div class="adDetailFeature"><i class="icon-*">...
FEATURE_ICONS = {
    "icon-triangle": "surface_m2",     # 83m²
    "icon-house-boxes": "rooms",       # 3 Pièces
    "icon-bed": "bedrooms",            # 2 Chambres
    "icon-bath": "bathrooms",          # 2 Salles de bains
}

# French keywords found in listing titles -> normalized property type.
# Order matters: longest/most specific first ("appartements" before "appartement").
PROPERTY_TYPE_KEYWORDS = [
    ("appartements", "appartement"),
    ("appartement", "appartement"),
    ("studios", "studio"),
    ("studio", "studio"),
    ("duplex", "duplex"),
    ("villas", "villa"),
    ("villa", "villa"),
    ("riads", "riad"),
    ("riad", "riad"),
    ("maisons", "maison"),
    ("maison", "maison"),
    ("terrains", "terrain"),
    ("terrain", "terrain"),
    ("bureaux", "bureau"),
    ("bureau", "bureau"),
    ("entresol", "entresol"),
    ("immeuble", "immeuble"),
    ("palace", "palace"),
    ("hotels", "hôtel"),
    ("hôtel", "hôtel"),
    ("hotel", "hôtel"),
    ("lofts", "loft"),
    ("loft", "loft"),
]

RENT_KEYWORDS = re.compile(r"\b(location|louer|loue|à louer|a louer)\b", re.IGNORECASE)


def detect_property_type(text: str | None) -> str | None:
    """Detect property type from French keywords in a title/slug."""
    if not text:
        return None
    haystack = " " + text.lower() + " "
    for keyword, normalized in PROPERTY_TYPE_KEYWORDS:
        if re.search(rf"\b{keyword}\b", haystack):
            return normalized
    return None


def clean_number(text: str | None) -> int | None:
    """'1 520 000 DH' -> 1520000. Strips spaces (incl. narrow nbsp), letters, symbols."""
    if not text:
        return None
    digits = re.sub(r"[^\d]", "", text)
    return int(digits) if digits else None


class Scrape:
    """Generic scraper base class."""

    def __init__(self, url: str):
        self.url = url

    def scrape(self) -> list[dict]:
        raise NotImplementedError

    @staticmethod
    def _fetch(url: str, retries: int = 3) -> str:
        last_error: Exception | None = None
        for attempt in range(retries):
            try:
                resp = requests.get(url, headers=HEADERS, timeout=20)
                resp.raise_for_status()
                return resp.text
            except requests.RequestException as exc:
                last_error = exc
                if attempt < retries - 1:
                    time.sleep(2 * (attempt + 1))
        raise last_error  # type: ignore[misc]

    @staticmethod
    def _polite_delay(delay_range: tuple[float, float] = (2.5, 5.0)) -> None:
        time.sleep(random.uniform(*delay_range))


class Mubawab(Scrape):
    """Mubawab.ma search + detail scraper.

    Search cards are <div class="listingBox" linkRef="..."> elements with
    hidden <input class="adId">, a .priceTag price, .listingTit title,
    .listingH3 neighborhood and .adDetailFeature icon spans for
    surface/rooms/bedrooms/bathrooms. GPS coordinates only exist on the
    ad detail pages (#latField / #lngField hidden inputs).
    """

    def __init__(self, url: str, city: str, max_pages: int = 3,
                 delay_range: tuple[float, float] = (2.5, 5.0)):
        super().__init__(url)
        self.city = city
        self.max_pages = max_pages
        self.delay_range = delay_range

    # ---- phase 1: search pages -----------------------------------------

    def _page_url(self, page: int) -> str:
        # Page 1 is the base URL; later pages use the ":p:N" suffix.
        return self.url if page <= 1 else f"{self.url}:p:{page}"

    def _parse_card(self, card) -> dict | None:
        ad_id_el = card.find("input", class_="adId")
        if not ad_id_el or not (ad_id_el.get("value") or "").strip():
            return None  # "Projet" (new-development) cards have no ad id

        external_id = ad_id_el["value"].strip()
        # bs4 lowercases attribute names, so linkRef is exposed as linkref;
        # fall back to the <a href> inside the title if missing.
        listing_url = card.get("linkref")

        title_el = card.find(["h2", "h3"], class_=re.compile(r"listingTit"))
        title = None
        if title_el:
            anchor = title_el.find("a")
            if anchor:
                title = anchor.get_text(strip=True)
                listing_url = listing_url or anchor.get("href")
            else:
                title = title_el.get_text(strip=True) or None

        price_el = card.find("span", class_=re.compile(r"priceTag"))
        price_mad = clean_number(price_el.get_text(" ", strip=True)) if price_el else None

        loc_el = card.find(["h3", "span"], class_=re.compile(r"listingH3"))
        neighborhood = loc_el.get_text(" ", strip=True) if loc_el else None
        if neighborhood:
            # "Palmier, Casablanca" -> "Palmier"
            neighborhood = neighborhood.split(",")[0].strip() or None

        # Structured features (icon-keyed) instead of whole-text regex,
        # because descriptions also mention m² / pièces.
        features: dict[str, int] = {}
        for feature in card.find_all("div", class_="adDetailFeature"):
            icon = feature.find("i")
            span = feature.find("span")
            if not icon or not span:
                continue
            for cls in icon.get("class", []):
                field = FEATURE_ICONS.get(cls)
                if field:
                    features[field] = clean_number(span.get_text(strip=True))

        desc_el = card.find("p", class_=re.compile(r"listingP"))
        description = desc_el.get_text(" ", strip=True) if desc_el else None

        # Transaction type: from the search URL (immobilier-a-vendre / -a-louer),
        # falling back to title keywords.
        transaction_type = "rent" if ("a-louer" in self.url or RENT_KEYWORDS.search(title or "")) else "sale"

        # Property type: keywords in the title, falling back to the URL slug.
        property_type = detect_property_type(title) or detect_property_type(
            listing_url.rsplit("/", 1)[-1].replace("-", " ") if listing_url else None
        )

        return {
            "external_id": external_id,
            "listing_url": listing_url,
            "title": title,
            "price_mad": price_mad,
            "neighborhood": neighborhood,
            "surface_m2": features.get("surface_m2"),
            "rooms": features.get("rooms"),
            "bedrooms": features.get("bedrooms"),
            "bathrooms": features.get("bathrooms"),
            "description": description,
            "transaction_type": transaction_type,
            "property_type": property_type,
        }

    def scrape(self) -> list[dict]:
        """Phase 1: collect listings from search-result pages."""
        rows: list[dict] = []
        seen: set[str] = set()
        for page in range(1, self.max_pages + 1):
            url = self._page_url(page)
            print(f"[mubawab] fetching page {page}: {url}")
            try:
                html = self._fetch(url)
            except requests.RequestException as exc:
                print(f"[mubawab] error on page {page}: {exc} - stopping")
                break

            soup = BeautifulSoup(html, "html.parser")
            page_rows = []
            for card in soup.find_all("div", class_=re.compile(r"listingBox")):
                row = self._parse_card(card)
                if row and row["external_id"] not in seen:
                    seen.add(row["external_id"])
                    page_rows.append(row)

            if not page_rows:
                print(f"[mubawab] no listings on page {page} - stopping")
                break
            rows.extend(page_rows)
            print(f"[mubawab] page {page}: {len(page_rows)} new listings ({len(rows)} total)")
            if page < self.max_pages:
                self._polite_delay(self.delay_range)
        return rows

    # ---- phase 2: GPS from ad detail pages -------------------------------

    @staticmethod
    def _parse_gps(html: str) -> tuple[float, float] | None:
        soup = BeautifulSoup(html, "html.parser")
        lat_el = soup.find("input", id="latField")
        lng_el = soup.find("input", id="lngField")
        if lat_el and lng_el:
            try:
                return float(lat_el["value"]), float(lng_el["value"])
            except (KeyError, ValueError, TypeError):
                pass
        map_el = soup.find(id="mapOpen")  # fallback: lat/lon attributes
        if map_el:
            try:
                return float(map_el["lat"]), float(map_el["lon"])
            except (KeyError, ValueError, TypeError):
                pass
        return None

    def fetch_gps(self, listing_url: str) -> tuple[float, float] | None:
        try:
            coords = self._parse_gps(self._fetch(listing_url))
        except requests.RequestException as exc:
            print(f"[mubawab] GPS fetch failed for {listing_url}: {exc}")
            return None
        if coords:
            lat, lng = coords
            if -90 <= lat <= 90 and -180 <= lng <= 180:
                return lat, lng
        return None

    # ---- export ----------------------------------------------------------

    def to_dataframe(self, rows: list[dict]) -> pd.DataFrame:
        df = pd.DataFrame(rows)
        if not df.empty:
            df.insert(0, "scrape_date", date.today().isoformat())
            df.insert(1, "city", self.city)
        return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape Mubawab.ma listings.")
    parser.add_argument("--city", nargs="+", default=["casablanca"], choices=sorted(CITY_URLS),
                        help="one or more cities to scrape (default: casablanca), "
                             "e.g. --city casablanca rabat temara")
    parser.add_argument("--max-pages", type=int, default=3,
                        help="number of search pages to fetch (default: 3)")
    parser.add_argument("--no-gps", action="store_true",
                        help="skip the GPS enrichment phase (detail pages)")
    parser.add_argument("--gps-limit", type=int, default=None,
                        help="max number of detail pages to fetch for GPS (default: all)")
    parser.add_argument("--parquet", action="store_true",
                        help="also export a parquet snapshot per city")
    args = parser.parse_args()

    conn = get_connection()
    try:
        scraped_any = False
        for city in args.city:
            scraper = Mubawab(url=CITY_URLS[city], city=city, max_pages=args.max_pages)
            rows = scraper.scrape()
            if not rows:
                print(f"[{city}] no listings scraped; skipping")
                continue
            scraped_any = True
            saved = save_listings(conn, rows, source_name=SOURCE_NAME, city_name=city.capitalize())
            print(f"[db] {city}: upserted {saved} listings into the database")

            if args.parquet:
                df = scraper.to_dataframe(rows)
                path = f"mubawab_{city}_{date.today().isoformat()}.parquet"
                df.to_parquet(path, index=False)
                print(f"[export] wrote {path}")

        if not scraped_any:
            print("No listings scraped; nothing to do.")
            return

        if not args.no_gps:
            # Resumable: only fetch GPS for listings that don't have coords yet.
            pending = conn.execute(
                """
                SELECT p.property_id, p.listing_url
                FROM property p
                JOIN source s ON s.source_id = p.source_id
                LEFT JOIN property_location l ON l.property_id = p.property_id
                WHERE s.name = ? AND p.listing_url IS NOT NULL AND l.latitude IS NULL
                ORDER BY p.property_id
                """,
                (SOURCE_NAME,),
            ).fetchall()
            if args.gps_limit:
                pending = pending[: args.gps_limit]
            print(f"[gps] {len(pending)} listings without coordinates")
            enriched = 0
            for i, rec in enumerate(pending, start=1):
                print(f"[gps] {i}/{len(pending)}: {rec['listing_url']}")
                coords = scraper.fetch_gps(rec["listing_url"])
                if coords:
                    upsert_location(conn, rec["property_id"], coords[0], coords[1], "approx")
                    enriched += 1
                Scrape._polite_delay()
            conn.commit()
            print(f"[gps] enriched {enriched} listings with GPS coordinates")

        total = conn.execute("SELECT COUNT(*) AS n FROM property").fetchone()["n"]
        with_gps = conn.execute(
            "SELECT COUNT(*) AS n FROM property_location WHERE latitude IS NOT NULL"
        ).fetchone()["n"]
        print(f"[db] database now holds {total} properties, {with_gps} with GPS")
    finally:
        conn.close()


if __name__ == "__main__":
    main()

