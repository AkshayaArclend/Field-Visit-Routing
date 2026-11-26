# -*- coding: utf-8 -*-
"""All-India place resolver for Model 4 routing (offline, no API).

Turns a customer's (pincode, village/address, district, state) into a coordinate, finest-first:

    provided lat/lon  ->  VILLAGE matched WITHIN the pincode  ->  pincode centroid  ->  district

The village step matches the address's place name against ONLY the villages that belong to that
pincode (from the GeoNames India postal data, geo/pin_places.parquet: 155k places, 19,238 pincodes,
all states). Scoping to the pincode kills the homonym problem (no "wrong Kompally" far away) and the
district/state-name shadowing. Exact match first, then fuzzy (rapidfuzz) for typos.

Precision ceiling: a village/pincode point is a locality centre (~km), never the exact door — that
needs GPS at the visit. Coverage: ~155k named places; a place not in the data falls back to the
pincode centroid.
"""
from __future__ import annotations

import os
import re

import pandas as pd

try:
    from rapidfuzz import process, fuzz
    _HAS_FUZZ = True
except Exception:
    _HAS_FUZZ = False

HERE = os.path.dirname(os.path.abspath(__file__))
PLACES = os.path.join(HERE, "pin_places.parquet")
_RES = None
_LM_CACHE = {}   # (address[:120], pin) -> landmark (lat,lon,source) | None  (bounds remote calls)


def _landmark_on() -> bool:
    return os.environ.get("MODEL4_LANDMARK_GEOCODE", "true").strip().lower() not in ("0", "false", "no", "off")

MIN_TOK = 4
FUZZ_CUT = 82
PII = re.compile(r"\b(s/o|w/o|d/o|c/o|h/o|son of|wife of|daughter of)\b.*?(?=,|$)", re.I)
STOP = {"road", "ward", "house", "near", "colony", "post", "dist", "district", "state", "india",
        "gram", "village", "town", "city", "flat", "floor", "opp", "behind", "main", "new", "old",
        "block", "sector", "phase", "line", "gali", "mohalla", "chowk", "bazar", "market", "nagar",
        "school", "hospital", "temple", "mandir", "masjid", "church", "ward", "pin", "pincode"}


def _tokens(addr):
    a = PII.sub(" ", str(addr).lower())
    a = re.sub(r"[0-9]+", " ", a)
    words = [w for w in re.split(r"[^a-z]+", a) if len(w) >= MIN_TOK and w not in STOP]
    toks = list(dict.fromkeys(words + [words[i] + " " + words[i + 1] for i in range(len(words) - 1)]))
    return toks


class CentroidResolver:
    def __init__(self, path: str = PLACES):
        df = pd.read_parquet(path)
        # pincode -> list of (place_lower, lat, lon)
        self.pin_places = {}
        for pin, nm, la, lo in zip(df["pin"], df["place_l"], df["lat"], df["lon"]):
            self.pin_places.setdefault(str(pin), []).append((nm, float(la), float(lo)))
        # pincode centroid (mean of its places) and (state,district) centroid
        self.pin_cen = {p: (sum(x[1] for x in v) / len(v), sum(x[2] for x in v) / len(v))
                        for p, v in self.pin_places.items()}
        g = df.assign(sl=df["state"].astype(str).str.lower().str.strip(),
                      dl=df["district"].astype(str).str.lower().str.strip())
        dc = g.groupby(["sl", "dl"])[["lat", "lon"]].mean()
        self.dist_cen = {k: (float(r["lat"]), float(r["lon"])) for k, r in dc.iterrows()}

    def resolve(self, inputs: dict):
        """Return (lat, lon, source)."""
        # 1. provided coordinates
        bl, bo = inputs.get("best_lat"), inputs.get("best_lon")
        try:
            if bl is not None and bo is not None:
                return float(bl), float(bo), "provided"
        except (TypeError, ValueError):
            pass

        pin = str(inputs.get("pin") or "").strip()
        places = self.pin_places.get(pin)
        addr = inputs.get("address_raw") or inputs.get("address")

        # 1b. LANDMARK via the OSM geocoder (finest tier) - only when MODEL4_GEOCODER_URL is set.
        #     "near Hanuman Mandir" -> a POI coord, disambiguated near the pincode centroid.
        #     Fully optional + fail-safe: no URL / no network -> skipped, falls through to village.
        url = os.environ.get("MODEL4_GEOCODER_URL", "").strip()
        if url and addr and _landmark_on():
            key = (str(addr)[:120], pin)
            if key in _LM_CACHE:
                lm = _LM_CACHE[key]
            else:
                near = self.pin_cen.get(pin)
                locality = " ".join(str(inputs.get(x) or "").strip()
                                    for x in ("district", "state")).strip()
                try:
                    try:
                        from geo import geocode as _gc
                    except Exception:
                        import geocode as _gc
                    lm = _gc.remote_landmark(url, addr, near=near, locality=locality)
                except Exception:
                    lm = None
                _LM_CACHE[key] = lm
            if lm:
                return lm

        # 2. village matched WITHIN the pincode (from the address text)
        if places and addr:
            # don't let the customer's own district / state name match a village
            own = {str(inputs.get("district") or "").lower().strip(),
                   str(inputs.get("state") or "").lower().strip()}
            toks = [t for t in _tokens(addr) if t not in own]
            names = [p[0] for p in places]
            # exact place-in-pincode
            for t in toks:
                if t in names:
                    la, lo = next((p[1], p[2]) for p in places if p[0] == t)
                    return la, lo, "village:" + t
            # fuzzy (typos) within the pincode's small village list
            if _HAS_FUZZ and names:
                best, bscore = None, 0
                for t in toks:
                    hit = process.extractOne(t, names, scorer=fuzz.ratio, score_cutoff=FUZZ_CUT)
                    if hit and hit[1] > bscore:
                        best, bscore = hit[0], hit[1]
                if best:
                    la, lo = next((p[1], p[2]) for p in places if p[0] == best)
                    return la, lo, "village~" + best

        # 3. pincode centroid
        if pin in self.pin_cen:
            return self.pin_cen[pin][0], self.pin_cen[pin][1], "pin-centroid"

        # 4. district centroid
        key = (str(inputs.get("state") or "").lower().strip(),
               str(inputs.get("district") or "").lower().strip())
        if key in self.dist_cen:
            return self.dist_cen[key][0], self.dist_cen[key][1], "district-centroid"
        return None


def get_resolver() -> CentroidResolver:
    global _RES
    if _RES is None:
        _RES = CentroidResolver()
    return _RES
