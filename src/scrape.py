"""Scrapers for Moroccan property listings (Mubawab.ma and Avito.ma).

Mubawab: two-phase scraping -- search-result cards, then ad detail pages
for GPS coordinates (hidden inputs #latField / #lngField).

Avito: a Next.js (SSR) app behind Cloudflare. Both search and detail pages
embed their full structured payload in the <script id="__NEXT_DATA__"> JSON
tag, which is parsed instead of the HTML (see resources/avito.md). Requires
curl_cffi for browser TLS impersonation.

Results are upserted into the SQLite database (see src/db.py) so re-runs
never duplicate listings and GPS enrichment is resumable.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from datetime import date

import pandas as pd
import requests
from bs4 import BeautifulSoup

try:  # curl_cffi is only needed for Avito (Cloudflare TLS impersonation)
    from curl_cffi import requests as cffi_requests
except ImportError:  # pragma: no cover
    cffi_requests = None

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

# ---- Avito.ma ------------------------------------------------------------

AVITO_SOURCE_NAME = "avito"

# Same cities as Mubawab's CITY_URLS; slugs verified live on avito.ma
# (fr/{city}/{category} URLs return 200 with __NEXT_DATA__ for all six).
AVITO_CITIES = ("casablanca", "mohammedia", "rabat", "skhirat", "temara", "bouznika")

# Search slugs per category; pagination is appended as ?o={page}.
# Only inhabitable buildings: land ("terrains_et_fermes") was removed on
# purpose -- the project tracks houses, not plots (see also
# AVITO_REJECTED_SECTION_IDS below).
AVITO_CATEGORIES = {
    "appartements": "appartements_%C3%A0_vendre",
    "maisons_et_villas": "maisons_et_villas_%C3%A0_vendre",
}

# Avito search feeds are NOT guaranteed to be category-pure: live audits of
# the "maisons_et_villas_à_vendre" feed found up to ~75% of the ads were
# actually home *services* (garage doors, gate motors), decoration,
# electronics, etc. Every genuine real-estate ad carries the section id
# "1200" ("Ventes Immobilières") somewhere in its category.parent chain,
# while foreign ads never do (verified on the live site), so an ad is kept
# only when that id appears in its chain.
AVITO_REAL_ESTATE_SECTION_ID = "1200"

# Real-estate subcategories that are NOT inhabitable buildings and must be
# rejected even when they leak into a building feed: "1080" = "Terrains et
# fermes" (land/farms). Mixed feeds make this necessary -- the same random
# contamination that injects services also injects land ads.
AVITO_REJECTED_SECTION_IDS = frozenset({"1080"})

AVITO_HEADERS = {
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "fr-MA,fr;q=0.9,en;q=0.8",
    "Referer": "https://www.avito.ma/",
}

# Avito structured params -> DB fields. NOTE: Avito's "rooms" param is
# labelled "Chambres" (bedrooms) -- verified as 100% of occurrences across
# live Casablanca ads, never "Pièces" -- unlike Mubawab's "Pièces" (total
# rooms incl. salon, ~bedrooms+1). So it maps to bedrooms and the "rooms"
# column stays NULL for Avito; compare sources via "bedrooms", which is
# semantically identical in both.
AVITO_PARAM_FIELDS = {
    "size": "surface_m2",
    "rooms": "bedrooms",
    "bathrooms": "bathrooms",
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

    def to_dataframe(self, rows: list[dict]) -> pd.DataFrame:
        """Attach scrape_date/city columns and return a DataFrame snapshot."""
        df = pd.DataFrame(rows)
        if not df.empty:
            df.insert(0, "scrape_date", date.today().isoformat())
            df.insert(1, "city", self.city)
        return df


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

class Avito(Scrape):
    """Avito.ma search + detail scraper.

    Avito is a Next.js (SSR) app behind Cloudflare: CSS classes are hashed
    and plain `requests` is TLS-blocked, so listings are parsed from the
    JSON payload embedded in the <script id="__NEXT_DATA__"> tag instead of
    the HTML (see resources/avito.md). Requires curl_cffi for Chrome
    impersonation.

    Search pages expose full ad cards under props.pageProps.componentProps
    .ads.ads (title, price, description, params, location, href); detail
    pages carry optional GPS pins under componentProps.adInfo.location
    .coordinates -- frequently null when the seller did not pin the ad.
    """

    def __init__(self, url: str, city: str, category: str, max_pages: int = 3,
                 delay_range: tuple[float, float] = (2.5, 5.5)):
        super().__init__(url)
        self.city = city
        self.category = category  # URL slug, e.g. "appartements_%C3%A0_vendre"
        self.max_pages = max_pages
        self.delay_range = delay_range

    # ---- networking ------------------------------------------------------

    def _page_url(self, page: int) -> str:
        # Page 1 is the base URL; later pages use the "?o={page}" param.
        return self.url if page <= 1 else f"{self.url}?o={page}"

    @staticmethod
    def _parse_next_data(html: str) -> dict | None:
        """Extract the __NEXT_DATA__ JSON payload; None if missing/invalid."""
        soup = BeautifulSoup(html, "html.parser")
        script = soup.find("script", id="__NEXT_DATA__")
        if not script or not script.string:
            return None
        try:
            return json.loads(script.string)
        except ValueError:
            return None

    @staticmethod
    def _fetch_next_data(url: str, max_retries: int = 3) -> dict | None:
        """Fetch a page's __NEXT_DATA__ via curl_cffi, with Cloudflare backoff.

        HTTP 403/429/503 or a missing __NEXT_DATA__ tag means a challenge or
        rate limit: back off exponentially (30s -> 60s -> 120s) and abort
        cleanly after `max_retries` consecutive failures (guide section 4).
        """
        if cffi_requests is None:
            raise RuntimeError(
                "curl_cffi is required for Avito scraping: pip install curl_cffi")
        backoff = 30
        for attempt in range(1, max_retries + 1):
            try:
                resp = cffi_requests.get(url, impersonate="chrome",
                                         headers=AVITO_HEADERS, timeout=25)
                if resp.status_code in (403, 429, 503):
                    print(f"[avito] HTTP {resp.status_code} on {url} "
                          f"(attempt {attempt}/{max_retries}); sleeping {backoff}s")
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                resp.raise_for_status()
                data = Avito._parse_next_data(resp.text)
                if data is None:
                    print(f"[avito] missing __NEXT_DATA__ on {url} "
                          f"(attempt {attempt}/{max_retries}); sleeping {backoff}s")
                    time.sleep(backoff)
                    backoff *= 2
                    continue
                return data
            except Exception as exc:  # noqa: BLE001 - retry on any transport error
                print(f"[avito] {exc} on {url} "
                      f"(attempt {attempt}/{max_retries}); sleeping {backoff}s")
                time.sleep(backoff)
                backoff *= 2
        print(f"[avito] giving up on {url} after {max_retries} attempts")
        return None

    # ---- phase 1: search pages -------------------------------------------

    @staticmethod
    def _extract_ads(data: dict) -> list[dict]:
        """Ad cards live at props.pageProps.componentProps.ads.ads."""
        ads = (data.get("props", {}).get("pageProps", {})
               .get("componentProps", {}).get("ads", {}))
        ads = ads.get("ads") if isinstance(ads, dict) else None
        return ads if isinstance(ads, list) else []

    @staticmethod
    def _is_real_estate(ad: dict) -> bool:
        """True only when the ad's category chain passes through the
        "Ventes Immobilières" section (id 1200) AND none of its ancestors
        is a rejected section (e.g. 1080 "Terrains et fermes"). Avito mixes
        service, equipment and land ads into building feeds; everything
        else is dropped."""
        node = ad.get("category")
        accepted = False
        while isinstance(node, dict):
            node_id = str(node.get("id"))
            if node_id in AVITO_REJECTED_SECTION_IDS:
                return False
            if node_id == AVITO_REAL_ESTATE_SECTION_ID:
                accepted = True
            node = node.get("parent")
        return accepted

    @staticmethod
    def _flatten_params(ad: dict) -> dict:
        """Flatten the params.primary/secondary lists into {key: value}."""
        flat: dict = {}
        params = ad.get("params") or {}
        for group in ("primary", "secondary"):
            for item in params.get(group) or []:
                if isinstance(item, dict) and item.get("key"):
                    flat[item["key"]] = item.get("value")
        return flat

    def _parse_ad(self, ad: dict) -> dict | None:
        external_id = str(ad.get("listId") or ad.get("id") or "").strip()
        if not external_id:
            return None

        price = ad.get("price")
        if isinstance(price, dict):
            price = price.get("value")
        price_mad = clean_number(str(price)) if price is not None else None

        # "Casablanca, Aïn Borja" -> "Aïn Borja"; city-only -> None.
        neighborhood = None
        location = ad.get("location")
        if isinstance(location, str) and "," in location:
            neighborhood = location.rsplit(",", 1)[-1].strip() or None
            if neighborhood and neighborhood.lower() == self.city.lower():
                neighborhood = None

        params = self._flatten_params(ad)
        features: dict[str, int] = {}
        for param_key, field in AVITO_PARAM_FIELDS.items():
            if params.get(param_key) is not None:
                features[field] = clean_number(str(params[param_key]))

        title = ad.get("subject")

        # Transaction type: category slug (URL-encoded, e.g.
        # "appartements_%C3%A0_louer"), falling back to the ad's adType.
        transaction_type = "rent" if (
            "louer" in self.category.lower()
            or (ad.get("adType") or {}).get("key") == "RENT"
        ) else "sale"

        # Property type: keywords in the title, falling back to the category
        # slug (underscores are word characters, so they must become spaces
        # for the \b-based keyword detection to match).
        property_type = (detect_property_type(title)
                         or detect_property_type(self.category.replace("_", " ")))

        return {
            "external_id": external_id,
            "listing_url": ad.get("href"),
            "title": title,
            "price_mad": price_mad,
            "neighborhood": neighborhood,
            "surface_m2": features.get("surface_m2"),
            "rooms": features.get("rooms"),
            "bedrooms": features.get("bedrooms"),
            "bathrooms": features.get("bathrooms"),
            "description": ad.get("description") or None,
            "transaction_type": transaction_type,
            "property_type": property_type,
        }

    def scrape(self) -> list[dict]:
        """Phase 1: collect listings from search-result pages."""
        rows: list[dict] = []
        seen: set[str] = set()
        for page in range(1, self.max_pages + 1):
            url = self._page_url(page)
            print(f"[avito] fetching {self.city}/{self.category} page {page}: {url}")
            data = self._fetch_next_data(url)
            if data is None:
                print(f"[avito] failed to fetch {url} - stopping")
                break
            ads = self._extract_ads(data)
            if not ads:
                print(f"[avito] no listings on page {page} - stopping")
                break
            page_rows = []
            skipped = 0
            for ad in ads:
                if not self._is_real_estate(ad):
                    # Foreign category (services, decoration, electronics...):
                    # never let it reach the database.
                    skipped += 1
                    continue
                row = self._parse_ad(ad)
                if row and row["external_id"] not in seen:
                    seen.add(row["external_id"])
                    page_rows.append(row)
            if skipped:
                print(f"[avito] page {page}: filtered out {skipped} "
                      f"non-real-estate ads")
            if page_rows:
                rows.extend(page_rows)
            print(f"[avito] page {page}: {len(page_rows)} new listings ({len(rows)} total)")
            if not page_rows and not skipped:
                # Promoted ads repeat across pages: 0 new ids = pagination
                # end. An all-foreign page is NOT an end signal (the feeds
                # mix randomly), so pagination continues instead.
                print(f"[avito] 0 new listings on page {page} - stopping")
                break
            if page < self.max_pages:
                self._polite_delay(self.delay_range)
        return rows

    # ---- phase 2: GPS from ad detail pages -------------------------------

    @staticmethod
    def _parse_gps(data: dict | None) -> tuple[float, float] | None:
        """Read componentProps.adInfo.location.coordinates; None when unpinned."""
        if not data:
            return None
        try:
            coords = (data["props"]["pageProps"]["componentProps"]
                      ["adInfo"]["location"]["coordinates"])
            lat, lng = float(coords["latitude"]), float(coords["longitude"])
        except (KeyError, TypeError, ValueError):
            return None
        if -90 <= lat <= 90 and -180 <= lng <= 180:
            return lat, lng
        return None

    def fetch_gps(self, listing_url: str) -> tuple[float, float] | None:
        try:
            return self._parse_gps(self._fetch_next_data(listing_url))
        except Exception as exc:  # noqa: BLE001
            print(f"[avito] GPS fetch failed for {listing_url}: {exc}")
            return None


def build_scrapers(source: str, city: str, max_pages: int):
    """Yield one scraper instance per search query for (source, city)."""
    if source == SOURCE_NAME:
        yield Mubawab(url=CITY_URLS[city], city=city, max_pages=max_pages)
    else:
        for category_key, category_slug in AVITO_CATEGORIES.items():
            yield Avito(url=f"https://www.avito.ma/fr/{city}/{category_slug}",
                        city=city, category=category_key, max_pages=max_pages)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape Mubawab.ma / Avito.ma listings.")
    parser.add_argument("--source", default="mubawab", choices=["mubawab", "avito"],
                        help="website to scrape (default: mubawab)")
    parser.add_argument("--city", nargs="+", default=["casablanca"],
                        help="one or more cities to scrape (default: casablanca), "
                             "e.g. --city casablanca rabat temara")
    parser.add_argument("--max-pages", type=int, default=3,
                        help="number of search pages to fetch per query (default: 3)")
    parser.add_argument("--no-gps", action="store_true",
                        help="skip the GPS enrichment phase (detail pages)")
    parser.add_argument("--gps-limit", type=int, default=None,
                        help="max number of detail pages to fetch for GPS (default: all)")
    parser.add_argument("--parquet", action="store_true",
                        help="also export a parquet snapshot per city")
    args = parser.parse_args()

    valid_cities = sorted(CITY_URLS) if args.source == SOURCE_NAME else list(AVITO_CITIES)
    unknown = [c for c in args.city if c not in valid_cities]
    if unknown:
        parser.error(f"unknown city for source {args.source!r}: {', '.join(unknown)} "
                     f"(choose from {', '.join(valid_cities)})")
    source_name = AVITO_SOURCE_NAME if args.source == "avito" else SOURCE_NAME

    conn = get_connection()
    try:
        scraped_any = False
        scraper = None
        for city in args.city:
            rows: list[dict] = []
            seen: set[str] = set()
            for scraper in build_scrapers(args.source, city, args.max_pages):
                for row in scraper.scrape():
                    if row["external_id"] not in seen:
                        seen.add(row["external_id"])
                        rows.append(row)
            if not rows:
                print(f"[{city}] no listings scraped; skipping")
                continue
            scraped_any = True
            saved = save_listings(conn, rows, source_name=source_name, city_name=city.capitalize())
            print(f"[db] {city}: upserted {saved} listings into the database")

            if args.parquet:
                df = scraper.to_dataframe(rows)
                path = f"{source_name}_{city}_{date.today().isoformat()}.parquet"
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
                (source_name,),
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

