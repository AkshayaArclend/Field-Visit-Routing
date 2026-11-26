# -*- coding: utf-8 -*-
"""Three-way bake-off: how well does each method geocode an address from TEXT ONLY?

The question (from the field team): for customers without a usable pincode, can we still place
them from the free-text address - and is a language model better than rules / fuzzy matching?

Fair test. We take customers who HAVE a trusted pincode point (geo_level in pin/office) as ground
truth, then HIDE the pincode and geocode from the address text + state + district only. Three
methods each pick a gazetteer place NAME from the text; the name -> coordinate step is shared
(disambiguate same-named places by nearest district centroid, computed from the data, NOT the
pincode). We then measure how close each lands vs the true pincode point.

  1. exact  - address tokens matched EXACTLY to a GeoNames place name (today's rule approach)
  2. fuzzy  - rapidfuzz token match (handles typos / transliteration, deterministic, CPU)
  3. embed  - multilingual-e5-small sentence embeddings, cosine match (a real language model)

Metrics per method: coverage (resolved %), median error km, % within 10/25/50 km of truth.
Also: of the 365 customers with NO location today (geo_level=none), how many each method rescues.

    python -m geo.address_match_eval --sample 1200 --states "uttar pradesh,bihar"
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import time

import numpy as np
import pandas as pd
from rapidfuzz import process, fuzz

HERE = os.path.dirname(os.path.abspath(__file__))
SVC = os.path.dirname(HERE)
BOOK = r"C:\Users\Akshaya\Downloads\field_visit_customers(in).csv"
GAZ = os.path.join(HERE, "geonames_in_places.parquet")
CACHE = os.environ.get("MODEL4_EMB_CACHE",
                       os.path.join(os.environ.get("TEMP", "/tmp"), "m4_name_emb"))
OUT = os.path.join(HERE, "address_match_eval.json")
E5 = "intfloat/multilingual-e5-small"

PII = re.compile(r"\b(s/o|w/o|d/o|c/o|h/o|son of|wife of|daughter of)\b.*?(?=,|$)", re.I)
STOP = {"road", "ward", "house", "near", "colony", "post", "dist", "district", "state", "india",
        "gram", "village", "town", "city", "no", "hno", "flat", "floor", "opp", "behind", "main",
        "new", "old", "the", "and", "block", "sector", "phase", "line", "gali", "mohalla",
        "chowk", "bazar", "market", "school", "hospital", "temple", "mandir", "masjid", "church",
        "nagar", "pur", "bihar", "pradesh", "uttar"}
MIN = 4


def hav(a, b, c, d):
    r = 6371.0
    p1, p2 = math.radians(a), math.radians(c)
    dp, dl = math.radians(c - a), math.radians(d - b)
    x = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(x))


def tokens(addr):
    a = PII.sub(" ", str(addr).lower())
    a = re.sub(r"[0-9]+", " ", a)
    w = [x for x in re.split(r"[^a-z]+", a) if len(x) >= MIN and x not in STOP]
    return list(dict.fromkeys(w + [w[i] + " " + w[i + 1] for i in range(len(w) - 1)]))


def corrupt(text, p, rng):
    """Inject realistic typos/transliteration noise: per alpha char, with prob p, substitute /
    delete / double it. Simulates the messy, hand-typed addresses rules choke on."""
    if p <= 0:
        return text
    out = []
    for ch in str(text):
        if ch.isalpha() and rng.random() < p:
            k = rng.random()
            if k < 0.45:
                out.append(chr(int(rng.integers(97, 123))))  # substitute
            elif k < 0.75:
                continue                                      # delete
            else:
                out.append(ch); out.append(ch)               # double
        else:
            out.append(ch)
    return "".join(out)


def nearest(cands, clat, clon):
    """cands: list of (lat,lon). Pick the one nearest the district centroid (clat,clon)."""
    if not cands:
        return None
    if clat is None or np.isnan(clat):
        return cands[0]
    return min(cands, key=lambda p: hav(clat, clon, p[0], p[1]))


def load():
    df = pd.read_csv(BOOK, dtype=str, low_memory=False)
    for c in ("best_lat", "best_lon"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["state_l"] = df["state"].fillna("").str.lower().str.strip()
    df["dist_l"] = df["district"].fillna("").str.lower().str.strip()
    g = pd.read_parquet(GAZ)
    g["state_l"] = g["state"].fillna("").str.lower().str.strip()
    g["nm"] = g["asciiname"].fillna("").str.lower().str.strip()
    g = g[g["nm"].str.len() >= MIN]
    return df, g


def district_centroids(ref):
    return (ref.dropna(subset=["best_lat", "best_lon"])
            .groupby(["state_l", "dist_l"])[["best_lat", "best_lon"]].mean()
            .rename(columns={"best_lat": "clat", "best_lon": "clon"}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=1200)
    ap.add_argument("--states", default="uttar pradesh,bihar")
    ap.add_argument("--noise", type=float, default=0.12)
    ap.add_argument("--no-embed", action="store_true")
    a = ap.parse_args()
    states = [s.strip().lower() for s in a.states.split(",")]
    t0 = time.time()

    df, g = load()
    ref = df[df["geo_level"].isin(["pin", "office"]) & df["address_raw"].notna()].copy()
    cen = district_centroids(ref)

    # common eval sample from the chosen (dominant) states, so all 3 run on identical rows
    pool = ref[ref["state_l"].isin(states)].copy()
    samp = pool.sample(min(a.sample, len(pool)), random_state=42).reset_index(drop=True)
    print("eval sample: %d customers from states=%s (of %d with ref there)" % (len(samp), states, len(pool)))

    # per-state gazetteer: names + coords
    gst = {s: g[g["state_l"] == s].copy() for s in states}
    uniq = {s: sorted(gst[s]["nm"].unique().tolist()) for s in states}
    # prefix index (first 3 chars) so fuzzy only scans same-prefix names, not the whole state
    pref = {}
    for s in states:
        d = {}
        for nm in uniq[s]:
            d.setdefault(nm[:3], []).append(nm)
        pref[s] = d
    for s in states:
        print("  %-16s gazetteer rows=%d unique-names=%d prefixes=%d"
              % (s, len(gst[s]), len(uniq[s]), len(pref[s])))

    # name -> list of (lat,lon) per state, for the shared disambiguation step
    name2pts = {}
    for s in states:
        d = {}
        for nm, la, lo in zip(gst[s]["nm"], gst[s]["lat"], gst[s]["lon"]):
            d.setdefault(nm, []).append((float(la), float(lo)))
        name2pts[s] = d

    def cen_of(row):
        try:
            c = cen.loc[(row["state_l"], row["dist_l"])]
            return float(c["clat"]), float(c["clon"])
        except KeyError:
            return (np.nan, np.nan)

    # ---------- method 1: EXACT ----------
    def m_exact(row, toks, addr):
        s = row["state_l"]; n2p = name2pts.get(s, {})
        cands = []
        for t in toks:
            if t in n2p:
                cands += n2p[t]
        clat, clon = cen_of(row)
        return nearest(cands, clat, clon)

    # ---------- method 2: FUZZY (prefix-blocked, so it is fast) ----------
    def m_fuzzy(row, toks, addr):
        s = row["state_l"]; n2p = name2pts.get(s, {}); pidx = pref.get(s, {})
        if not pidx:
            return None
        cands = []
        for t in toks:
            block = pidx.get(t[:3], [])
            if len(t) >= 4:
                block = block + pidx.get(t[1:4], [])
            if not block:
                continue
            hit = process.extractOne(t, block, scorer=fuzz.ratio, score_cutoff=85)
            if hit:
                cands += n2p.get(hit[0], [])
        clat, clon = cen_of(row)
        return nearest(cands, clat, clon)

    # ---------- method 3: EMBED (multilingual-e5-small, a real language model) ----------
    embed_fn = None
    if not a.no_embed:
        embed_fn = build_embedder(states, uniq)

    def m_embed(row, toks, addr):
        # FAIR use of the LLM: match each extracted token semantically (like fuzzy, but by meaning),
        # not the whole noisy address. Collect candidate names, disambiguate by district (shared).
        s = row["state_l"]
        names = embed_fn.match_tokens(s, toks)
        if not names:
            return None
        cands = []
        for nm in names:
            cands += name2pts[s].get(nm, [])
        clat, clon = cen_of(row)
        return nearest(cands, clat, clon)

    methods = [("exact", m_exact), ("fuzzy", m_fuzzy)]
    if embed_fn:
        methods.append(("embed", m_embed))

    rng = np.random.default_rng(7)
    conditions = [("clean", 0.0), ("noisy_typos", float(a.noise))]
    report = {"eval_customers": len(samp), "states": states,
              "reference": "pincode/post-office point (hidden from the methods)",
              "noise_level": a.noise, "conditions": {}}

    for cond, p in conditions:
        rows = []
        for i, row in samp.iterrows():
            addr = corrupt(row["address_raw"], p, rng)
            toks = tokens(addr)
            truth = (row["best_lat"], row["best_lon"])
            rec = {}
            for name, fn in methods:
                pt = fn(row, toks, addr)
                rec[name] = None if pt is None else hav(truth[0], truth[1], pt[0], pt[1])
            rows.append(rec)
        R = pd.DataFrame(rows)
        print("\n=== %s (noise p=%.2f) - text-only geocoding vs the true pincode point ===" % (cond, p))
        print("%-8s %9s %12s %10s %10s %10s" % ("method", "coverage", "median_km", "<=10km", "<=25km", "<=50km"))
        cres = {}
        for name, _ in methods:
            col = R[name].astype(float); resolved = col.notna(); err = col[resolved]
            med = float(err.median()) if len(err) else float("nan")
            w = {k: (float((err <= k).mean()) if len(err) else 0.0) for k in (10, 25, 50)}
            cres[name] = {"coverage": round(float(resolved.mean()), 3),
                          "median_err_km": round(med, 1), "within_10km": round(w[10], 3),
                          "within_25km": round(w[25], 3), "within_50km": round(w[50], 3)}
            print("%-8s %8.1f%% %11.1f %9.1f%% %9.1f%% %9.1f%%"
                  % (name, 100 * cres[name]["coverage"], med, 100 * w[10], 100 * w[25], 100 * w[50]))
        report["conditions"][cond] = cres

    # ---------- coverage on the REAL hard rows (geo_level=none): no ground truth, so coverage only ----------
    hard = df[(df["geo_level"] == "none") & df["address_raw"].notna() & df["state_l"].isin(states)].copy()
    if len(hard):
        cov = {n: 0 for n, _ in methods}
        for _, row in hard.iterrows():
            toks = tokens(row["address_raw"])
            for name, fn in methods:
                if fn(row, toks, row["address_raw"]) is not None:
                    cov[name] += 1
        report["hard_rows_geo_none"] = {"n": int(len(hard)),
                                        "resolved": {n: int(cov[n]) for n in cov},
                                        "resolved_pct": {n: round(cov[n] / len(hard), 3) for n in cov}}
        print("\n=== REAL no-location rows (geo_level=none, n=%d) - who can place them at all? ===" % len(hard))
        for n, _ in methods:
            print("  %-8s resolves %d/%d (%.1f%%)" % (n, cov[n], len(hard), 100 * cov[n] / len(hard)))

    json.dump(report, open(OUT, "w", encoding="utf-8"), indent=2)
    print("\nwrote", OUT, "| total %.0fs" % (time.time() - t0))


def build_embedder(states, uniq):
    """multilingual-e5-small: embed each state's unique names once (cached), cosine match a query."""
    import torch
    from transformers import AutoTokenizer, AutoModel
    torch.set_num_threads(max(1, os.cpu_count() or 4))
    os.makedirs(CACHE, exist_ok=True)
    print("loading", E5, "...")
    tok = AutoTokenizer.from_pretrained(E5)
    mdl = AutoModel.from_pretrained(E5); mdl.eval()

    def encode(texts, prefix, bs=128):
        out = []
        with torch.no_grad():
            for i in range(0, len(texts), bs):
                b = [prefix + t for t in texts[i:i + bs]]
                enc = tok(b, padding=True, truncation=True, max_length=48, return_tensors="pt")
                o = mdl(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                v = (o * m).sum(1) / m.sum(1).clamp(min=1e-9)          # mean pool
                v = torch.nn.functional.normalize(v, dim=1)
                out.append(v.cpu().numpy().astype("float32"))
        return np.vstack(out) if out else np.zeros((0, 384), "float32")

    bank = {}
    for s in states:
        f = os.path.join(CACHE, re.sub(r"\W+", "_", s) + ".npy")
        if os.path.exists(f):
            emb = np.load(f)
            print("  emb cache %s: %d names" % (s, len(emb)))
        else:
            print("  embedding %d names for %s ..." % (len(uniq[s]), s)); tt = time.time()
            emb = encode(uniq[s], "passage: ")
            np.save(f, emb); print("    done (%.0fs)" % (time.time() - tt))
        bank[s] = emb

    class Matcher:
        def match_tokens(self, state, toks, thresh=0.87):
            """For each address token, semantic-match to the state's place names; return the best
            name per token above the cosine threshold. This is the fair, token-level LLM use."""
            names = uniq.get(state); emb = bank.get(state)
            if not names or emb is None or len(emb) == 0 or not toks:
                return []
            q = encode(list(toks), "query: ")        # embed the tokens (batched)
            sims = emb @ q.T                           # (n_names, n_tokens)
            out = []
            for j in range(sims.shape[1]):
                i = int(sims[:, j].argmax())
                if sims[i, j] >= thresh:
                    out.append(names[i])
            return list(dict.fromkeys(out))

    return Matcher()


if __name__ == "__main__":
    main()
