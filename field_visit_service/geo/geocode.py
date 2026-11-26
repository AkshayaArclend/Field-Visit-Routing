# -*- coding: utf-8 -*-
"""Privacy-preserving address geocoding for Model 4 routing (rule-based + fuzzy).

Resolves a borrower's locality from the free-text address against an OFFLINE GeoNames India
gazetteer - no borrower address or PII leaves the machine. Two jobs:

  resolve_from_text(address, state)   - TEXT-ONLY geocoding for customers who have NO pincode point
                                        (geo_level == 'none'). Turns "not routable" into
                                        "route to the locality". exact token match first, then a
                                        FUZZY fallback (rapidfuzz, prefix-blocked) for typos /
                                        transliteration. Chosen over a language model after a
                                        measured bake-off (see geo/address_match_eval.py): fuzzy
                                        matches an e5 model's accuracy here at a fraction of the
                                        cost, is deterministic, and never hallucinates.
  geocode(...)                        - REFINE an existing pincode point to a nearer named place
                                        (kept, but OFF by default: measured not to improve precision
                                        beyond the pincode centroid).

Accuracy ceiling (both jobs): a gazetteer place is a village/town CENTROID, so this reaches
locality precision (~10-20 km), never the door. True door precision needs a street geocoder
(set MODEL4_GEOCODER_URL to a self-hosted Nominatim/Photon) or app GPS.
"""
from __future__ import annotations

import math
import os
import re

import numpy as np
import pandas as pd

try:
    from rapidfuzz import process, fuzz
    _HAS_FUZZ = True
except Exception:
    _HAS_FUZZ = False

HERE = os.path.dirname(os.path.abspath(__file__))
GAZ = os.path.join(HERE, "geonames_in_places.parquet")
MAX_KM = 60.0            # a refined place must be within this of the pincode point
MIN_TOKEN = 4
FUZZ_CUTOFF = 85        # rapidfuzz ratio cut-off for a fuzzy name match
TEXT_GEOCODE_UNC_KM = 15.0   # uncertainty we record for a text-resolved locality

PII_PREFIX = re.compile(r"\b(s/o|w/o|d/o|c/o|h/o|son of|wife of|daughter of)\b.*?(?=,|$)", re.I)
STOP = {"road", "ward", "house", "near", "colony", "post", "dist", "district", "state", "india",
        "gram", "village", "town", "city", "no", "hno", "flat", "floor", "opp", "behind", "main",
        "new", "old", "the", "and", "block", "sector", "phase", "line", "gali", "mohalla", "mohlla",
        "chowk", "bazar", "market", "school", "hospital", "temple", "mandir", "masjid", "church",
        "nagar", "pradesh"}


def _hav(a, b, c, d):
    r = 6371.0
    p1, p2 = math.radians(a), math.radians(c)
    dp, dl = math.radians(c - a), math.radians(d - b)
    x = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(x))


class Geocoder:
    def __init__(self, gaz_path: str = GAZ):
        g = pd.read_parquet(gaz_path)
        g["state"] = g["state"].fillna("").str.lower()
        name_col = "asciiname" if "asciiname" in g.columns else "name"
        g["_nm"] = g[name_col].fillna("").str.lower().str.strip()
        g = g[g["_nm"].str.len() >= MIN_TOKEN]
        # state -> {name: (lat, lon)} (first/most-prominent homonym) + per-state prefix index for fuzzy
        self.by_state: dict = {}
        self.pref: dict = {}
        for st, sub in g.groupby("state"):
            d = {}
            for nm, lat, lon in zip(sub["_nm"], sub["lat"], sub["lon"]):
                if nm not in d:
                    d[nm] = (float(lat), float(lon))
            self.by_state[st] = d
            idx = {}
            for nm in d:
                idx.setdefault(nm[:3], []).append(nm)
            self.pref[st] = idx
        self.url = os.environ.get("MODEL4_GEOCODER_URL", "").strip()

    @staticmethod
    def _tokens(addr: str):
        a = PII_PREFIX.sub(" ", str(addr).lower())
        a = re.sub(r"[0-9]+", " ", a)
        words = [w for w in re.split(r"[^a-z]+", a) if len(w) >= MIN_TOKEN and w not in STOP]
        toks = set(words)
        toks |= {words[i] + " " + words[i + 1] for i in range(len(words) - 1)}  # bigrams
        return toks

    def _fuzzy_names(self, state_names_prefix, token):
        """Fuzzy-match one token to the state's names, scanning only same-prefix names (fast)."""
        if not _HAS_FUZZ:
            return None
        block = state_names_prefix.get(token[:3], [])
        if len(token) >= 4:
            block = block + state_names_prefix.get(token[1:4], [])
        if not block:
            return None
        hit = process.extractOne(token, block, scorer=fuzz.ratio, score_cutoff=FUZZ_CUTOFF)
        return hit[0] if hit else None

    # ---------------------------------------------------------------- TEXT-ONLY resolve (fallback)
    def resolve_from_text(self, address: str, state: str, near=None):
        """Resolve a locality coordinate from address text alone (no pincode needed).

        exact token match first; fuzzy fallback for typos. `near` = (lat,lon) optional hint to
        disambiguate same-named places (e.g. a district centroid). Returns (lat, lon, source) or None.
        """
        st = str(state).lower().strip()
        names = self.by_state.get(st)
        if not names or not isinstance(address, str):
            return None
        toks = self._tokens(address)
        cands, src = [], None
        for t in toks:                       # 1) exact
            if t in names:
                cands.append(names[t]); src = "text-exact"
        if not cands and _HAS_FUZZ:          # 2) fuzzy fallback
            pidx = self.pref.get(st, {})
            for t in toks:
                nm = self._fuzzy_names(pidx, t)
                if nm:
                    cands.append(names[nm]); src = "text-fuzzy"
        if not cands:
            return None
        if near and near[0] is not None and not (isinstance(near[0], float) and np.isnan(near[0])):
            lat, lon = min(cands, key=lambda p: _hav(float(near[0]), float(near[1]), p[0], p[1]))
        else:
            lat, lon = cands[0]
        return lat, lon, src

    # ---------------------------------------------------------------- REFINE an existing point (off by default)
    def geocode(self, address: str, state: str, base_lat, base_lon):
        """Refine (base_lat, base_lon) to a nearer named place. Returns (lat, lon, source) or None."""
        st = str(state).lower().strip()
        names = self.by_state.get(st)
        if not names or not isinstance(address, str):
            return None
        bl = pd.to_numeric(base_lat, errors="coerce"); bo = pd.to_numeric(base_lon, errors="coerce")
        cands = [(nm, names[nm]) for nm in self._tokens(address) if nm in names]
        if not cands:
            return None
        if pd.notna(bl) and pd.notna(bo):
            best, bestd = None, 1e9
            for nm, (la, lo) in cands:
                dkm = _hav(float(bl), float(bo), la, lo)
                if dkm < bestd:
                    best, bestd = (nm, la, lo), dkm
            if best and bestd <= MAX_KM and bestd > 0.3:
                return best[1], best[2], "geonames:%s" % best[0]
            return None
        nm, (la, lo) = cands[0]
        return la, lo, "geonames:%s" % nm


def fill_missing_coords(df: pd.DataFrame, geocoder: "Geocoder | None" = None) -> pd.DataFrame:
    """Rule+fuzzy TEXT geocoding for customers with no pincode point (geo_level=='none' or no
    best_lat/lon). Fills best_lat/best_lon/geo_level/geo_uncertainty_km/position_source in place for
    those rows only; everything already located is untouched. Returns df with an added
    'text_geocoded' bool. Safe no-op if the gazetteer / rapidfuzz are unavailable.
    """
    df = df.copy()
    df["text_geocoded"] = False
    # make the columns we write accept the right types (parquet/CSV staging can store these as str)
    for c in ("best_lat", "best_lon", "geo_uncertainty_km"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    for c in ("geo_level", "position_source"):
        if c in df.columns:
            df[c] = df[c].astype("object")
    lat = pd.to_numeric(df.get("best_lat"), errors="coerce")
    lon = pd.to_numeric(df.get("best_lon"), errors="coerce")
    lvl = df.get("geo_level", pd.Series("none", index=df.index)).astype(str)
    need = (lvl == "none") | lat.isna() | lon.isna()
    cand = need & df.get("address_raw", pd.Series("", index=df.index)).notna() \
                & df.get("state", pd.Series("", index=df.index)).notna()
    if not cand.any():
        return df
    try:
        gc = geocoder or Geocoder()
    except Exception:
        return df      # no gazetteer -> leave as-is (still call-only, as before)
    # district centroid hint from the rows we DO have, to disambiguate same-named places
    ok = df[lat.notna() & lon.notna()].copy()
    cen = None
    if len(ok) and "district" in ok.columns:
        ok["_bl"] = pd.to_numeric(ok["best_lat"], errors="coerce")
        ok["_bo"] = pd.to_numeric(ok["best_lon"], errors="coerce")
        cen = ok.groupby([ok["state"].str.lower(), ok["district"].str.lower()])[["_bl", "_bo"]].mean()
    n = 0
    for i in df.index[cand]:
        st = df.at[i, "state"]; dist = str(df.at[i, "district"]).lower() if "district" in df.columns else ""
        near = None
        if cen is not None:
            try:
                r = cen.loc[(str(st).lower(), dist)]; near = (float(r["_bl"]), float(r["_bo"]))
            except (KeyError, TypeError):
                near = None
        res = gc.resolve_from_text(df.at[i, "address_raw"], st, near=near)
        if res:
            df.at[i, "best_lat"], df.at[i, "best_lon"] = res[0], res[1]
            df.at[i, "geo_level"] = "locality"
            df.at[i, "geo_uncertainty_km"] = TEXT_GEOCODE_UNC_KM
            if "position_source" in df.columns:
                df.at[i, "position_source"] = "text geocoded (%s)" % res[2]
            df.at[i, "text_geocoded"] = True
            n += 1
    df.attrs["text_geocoded_count"] = n
    return df


def geocode_frame(df: pd.DataFrame, addr_col="address_raw", state_col="state",
                  lat_col="best_lat", lon_col="best_lon") -> pd.DataFrame:
    """Add geo_lat/geo_lon/geo_source refined columns; falls back to the base coord."""
    gc = Geocoder()
    out = {"geo_lat": [], "geo_lon": [], "geo_source": []}
    for _, r in df.iterrows():
        res = gc.geocode(r.get(addr_col), r.get(state_col), r.get(lat_col), r.get(lon_col))
        if res:
            out["geo_lat"].append(res[0]); out["geo_lon"].append(res[1]); out["geo_source"].append(res[2])
        else:
            out["geo_lat"].append(pd.to_numeric(r.get(lat_col), errors="coerce"))
            out["geo_lon"].append(pd.to_numeric(r.get(lon_col), errors="coerce"))
            out["geo_source"].append("post-office centroid")
    for k, v in out.items():
        df[k] = v
    return df


# ------------------------------------------------------------------ landmark (POI) geocoding
# "near Hanuman Mandir" -> a coordinate, via a self-hosted OSM geocoder (Nominatim/Photon) reached
# at MODEL4_GEOCODER_URL. Entirely optional and FAIL-SAFE: with no URL, no `requests`, or any
# error/timeout these return None and the caller falls back to the offline village/pincode centroid.
# Honest limit: resolves only landmarks the OSM data actually has, and common names (many "Hanuman
# Mandir") are disambiguated by nearest-to-the-pincode-centroid - still locality precision, not the door.
LANDMARK_HINTS = {"mandir", "temple", "masjid", "mosque", "church", "gurudwara", "school", "college",
                  "hospital", "clinic", "bank", "chowk", "chauraha", "bazar", "bazaar", "market",
                  "station", "depot", "pump", "office", "panchayat", "dharamshala", "stadium",
                  "ground", "park", "tower", "gate", "crossing", "morh", "more", "tola", "thana"}


def extract_landmarks(address: str):
    """Pull landmark phrases from a free-text address: a hint word (mandir/school/bank/...) plus the
    1-2 meaningful words before it -> e.g. 'hanuman mandir', 'sbi bank'. De-duplicated list."""
    if not isinstance(address, str):
        return []
    a = PII_PREFIX.sub(" ", address.lower())
    a = re.sub(r"[^a-z ]+", " ", a)
    w = [t for t in a.split() if t]
    out = []
    for i, t in enumerate(w):
        if t in LANDMARK_HINTS:
            prev = [x for x in w[max(0, i - 2):i] if len(x) >= 3 and x not in STOP]
            if prev:
                out.append((" ".join(prev[-2:])).strip() + " " + t)
                out.append(prev[-1] + " " + t)
    return list(dict.fromkeys(out))


def remote_search(url: str, q: str, near=None, radius_km: float = 15.0, timeout: float = 4.0):
    """One query to a self-hosted Nominatim/Photon `/search`. Returns (lat, lon) or None.
    `near`=(lat,lon) constrains the search to a box around that anchor (viewbox+bounded) AND keeps
    only a result within radius_km of it - this disambiguates a common name (many 'Hanuman Mandir')
    to the one near the customer's locality. Fail-safe: missing `requests`, network error, or an
    unexpected shape all return None."""
    if not url or not q:
        return None
    try:
        import requests
    except Exception:
        return None
    params = {"q": q, "format": "jsonv2", "limit": 10, "countrycodes": "in"}
    if near and near[0] is not None:
        d = 0.35                                     # ~35 km box around the anchor
        params["viewbox"] = "%f,%f,%f,%f" % (near[1] - d, near[0] - d, near[1] + d, near[0] + d)
        params["bounded"] = 1
    try:
        r = requests.get(url.rstrip("/") + "/search", params=params,
                         headers={"User-Agent": "model4-visit-plan/1.0"}, timeout=timeout)
        rows = r.json()
    except Exception:
        return None
    if not isinstance(rows, list):
        return None
    best, bestd = None, 1e9
    for row in rows:
        try:
            la, lo = float(row["lat"]), float(row["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        if near and near[0] is not None:
            d = _hav(float(near[0]), float(near[1]), la, lo)
            if d <= radius_km and d < bestd:
                best, bestd = (la, lo), d
        else:
            return la, lo
    return best


def remote_landmark(url: str, address: str, near=None, locality: str = "", radius_km: float = 15.0):
    """Resolve the best landmark in an address to a coordinate via the OSM geocoder.
    Returns (lat, lon, 'landmark:<phrase>') or None. The query appends `locality` (district, state)
    and is boxed to `near` (the pincode centroid) so a common name resolves to the local one."""
    if not url:
        return None
    loc = (", " + locality.strip(" ,")) if locality else ""
    for phrase in extract_landmarks(address):
        hit = remote_search(url, phrase + loc, near=near, radius_km=radius_km)
        if hit:
            return hit[0], hit[1], "landmark:" + phrase
    return None
