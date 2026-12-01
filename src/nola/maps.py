"""Map v1: interactive H3 call-density map with filters (standalone HTML, deck.gl + MapLibre).

TODOs covered
- Prototype the map with sample hex data -> sample_points() + build_payload() + render()
- Map v1 with a call-density layer and filters (year, call category, time of day, district,
  count vs per-1,000-residents).

The HTML embeds pre-aggregated hex counts (never raw records), so it's safe to share.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .h3utils import assign_h3, modal_lookup

TEMPLATE = Path(__file__).parent / "templates" / "map_v1.html"


def tod_bucket(hour: pd.Series) -> pd.Series:
    b = config.params()["temporal"]["tod_buckets"]
    out = pd.Series(pd.NA, index=hour.index, dtype="string")
    for name, (lo, hi) in b.items():
        out[(hour >= lo) & (hour < hi)] = name
    return out


def sample_points(n: int = 60_000, seed: int = 7) -> pd.DataFrame:
    """Synthetic call records around real New Orleans neighborhoods - for building the UI only."""
    rng = np.random.default_rng(seed)
    centers = np.array([  # (lat, lon, weight)
        (29.958, -90.065, 4), (29.965, -90.040, 2), (29.930, -90.090, 2), (29.985, -90.030, 2),
        (29.990, -90.090, 1.5), (30.020, -89.970, 2), (30.040, -89.940, 1.5), (29.940, -90.030, 1),
        (29.920, -90.120, 1), (30.000, -90.060, 1.5), (29.960, -90.110, 1), (30.010, -90.010, 1)])
    w = centers[:, 2] / centers[:, 2].sum()
    idx = rng.choice(len(centers), size=n, p=w)
    lat = centers[idx, 0] + rng.normal(0, 0.012, n)
    lon = centers[idx, 1] + rng.normal(0, 0.015, n)
    cats = ["disturbance", "property", "traffic", "proactive", "violent", "alarm", "domestic",
            "medical_mental", "shots_fired", "admin", "other"]
    cp = np.array([22, 14, 13, 18, 6, 6, 5, 4, 2, 6, 4], float)
    df = pd.DataFrame({
        "lat": lat, "lon": lon,
        "year": rng.choice(config.years(), size=n),
        "category": rng.choice(cats, size=n, p=cp / cp.sum()),
        "hour": rng.choice(24, size=n, p=np.r_[np.full(6, 2), np.full(6, 3.5), np.full(6, 5), np.full(6, 6)] / 99),
    })
    df["police_district"] = pd.cut(df["lon"], [-91, -90.10, -90.075, -90.06, -90.045, -90.02, -89.99, -89.95, -89],
                                   labels=[6, 2, 1, 8, 5, 3, 4, 7]).astype(int)
    return df


def build_payload(df: pd.DataFrame, res: int = 8, pop: pd.DataFrame | None = None,
                  title: str = "New Orleans calls for service") -> dict:
    """Aggregate records -> compact arrays: hex x year x category x time-of-day counts."""
    cell = "h3_r{}".format(res)
    if cell not in df:
        df = assign_h3(df, resolutions=(res,))
    if "hour" not in df and "time_create" in df:
        df = df.assign(hour=pd.to_datetime(df["time_create"]).dt.hour)
    df = df.dropna(subset=[cell]).assign(tod=tod_bucket(df["hour"]))
    df["category"] = df["category"].fillna("other")
    g = df.groupby([cell, "year", "category", "tod"], observed=True).size().rename("n").reset_index()

    hexes = sorted(g[cell].unique())
    years = sorted(int(y) for y in g["year"].dropna().unique())
    cats = g.groupby("category")["n"].sum().sort_values(ascending=False).index.tolist()
    tods = list(config.params()["temporal"]["tod_buckets"])
    hi = {h: i for i, h in enumerate(hexes)}
    rows = np.column_stack([
        g[cell].map(hi), g["year"].map({y: i for i, y in enumerate(years)}),
        g["category"].map({c: i for i, c in enumerate(cats)}), g["tod"].map({t: i for i, t in enumerate(tods)}),
        g["n"],
    ]).astype(int).tolist()

    district = [None] * len(hexes)
    if "police_district" in df:
        lk = modal_lookup(df, cell, "police_district").set_index(cell)["police_district"]
        district = [None if pd.isna(lk.get(h)) else int(lk.get(h)) for h in hexes]
    popv = [None] * len(hexes)
    if pop is not None:
        pm = pop.set_index(cell)["pop"]
        popv = [None if pd.isna(pm.get(h)) else round(float(pm.get(h)), 1) for h in hexes]
    return {"title": title, "res": res, "hexes": hexes, "district": district, "pop": popv,
            "years": years, "cats": cats, "tods": tods, "rows": rows,
            "min_pop": config.params()["population"]["min_pop_per_hex"]}


def render(payload: dict, out_path: Path) -> Path:
    html = TEMPLATE.read_text().replace("/*__DATA__*/null", json.dumps(payload, separators=(",", ":")))
    html = html.replace("__TITLE__", payload["title"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    return out_path


# --------------------------------------------------------------------------- Map v2
TEMPLATE_V2 = Path(__file__).parent / "templates" / "map_v2.html"

# Layers/metrics that name individual areas as possible under-reporting. They stay out of the
# public build until District commanders have reviewed the watch list (docs/findings.md).
PRIVATE_LAYERS = {"underreport", "calls_per_shooting"}
PRIVATE_METRICS = {"underreport", "n_shootings", "calls_per_shooting", "eb_calls_per_shooting"}
SCORECARD_HREF = "../scorecards/district_{d}.html"


def pretty_block(addr) -> str:
    """'027XX Tulane Av' -> '2700 block of Tulane Av'; anything else is returned stripped."""
    if not isinstance(addr, str):
        return ""
    m = re.match(r"^0*(\d*)XX\s+(.+)$", addr.strip())
    if not m:
        return addr.strip()
    return "{} block of {}".format(int(m.group(1) or 0) * 100, m.group(2).strip())


FLAG_TEXT = {"flag_gun": "shootings drew fewer resident gunfire calls than expected (watch list)",
             "flag_burg": "few burglary reports start with a resident call (bottom 10%)",
             "flag_both": "low gunfire-call response and low resident burglary reporting"}


def district_outlines(lookup: pd.DataFrame, cell: str) -> tuple[dict, list]:
    """Dissolve hexes by modal police district -> GeoJSON outlines + label points."""
    import h3

    feats, labels = [], []
    for d, g in lookup.dropna(subset=["police_district"]).groupby("police_district"):
        cells = list(g[cell])
        geo = h3.h3shape_to_geo(h3.cells_to_h3shape(cells))
        feats.append({"type": "Feature", "properties": {"district": int(d)}, "geometry": geo})
        # label at the hex nearest the district's centroid
        ll = np.array([h3.cell_to_latlng(c) for c in cells])
        c = ll.mean(axis=0)
        k = int(np.argmin(((ll - c) ** 2).sum(axis=1)))
        labels.append({"d": int(d), "pos": [float(ll[k, 1]), float(ll[k, 0])]})
    return {"type": "FeatureCollection", "features": feats}, labels


def build_payload_v2(j: pd.DataFrame, hexm: pd.DataFrame, res: int = 8, pop: pd.DataFrame | None = None,
                     title: str = "New Orleans: calls → incidents → reports", public: bool = False,
                     scorecard_href: str | None = SCORECARD_HREF) -> dict:
    """v1 density payload + per-hex funnel / 311 / under-reporting / hotspot metrics.

    `hexm` has one row per hex (cell column h3_r{res}) with the metric columns used below.
    `public=True` drops the under-reporting watch-list layers and metrics (PRIVATE_LAYERS/METRICS).
    """
    cell = "h3_r{}".format(res)
    payload = build_payload(j, res=res, pop=pop, title=title)
    hexes = payload["hexes"]
    extra = sorted(set(hexm[cell].dropna()) - set(hexes))
    if extra:                       # hexes with metrics but no calls in the density table
        hexes = hexes + extra
        payload["hexes"] = hexes
        payload["district"] += [None] * len(extra)
        if pop is not None:
            pm = pop.set_index(cell)["pop"]
            payload["pop"] += [None if pd.isna(pm.get(h)) else round(float(pm.get(h)), 1) for h in extra]
        else:
            payload["pop"] += [None] * len(extra)
    m = hexm.drop_duplicates(cell).set_index(cell).reindex(hexes)
    metric_cols = ["eb_rate_confirmed", "eb_rate_call_to_report", "eb_rate_reported_given_confirmed",
                   "share_goa_unf", "share_self_initiated_all", "n_shootings", "calls_per_shooting",
                   "eb_calls_per_shooting", "streetlight_per_1k", "illegal_dumping_per_1k", "blight_per_1k",
                   "underreport", "gi_call_to_report"]

    def clean(v):
        if isinstance(v, str):
            return v
        return None if v is None or pd.isna(v) else round(float(v), 4)

    payload["metrics"] = {c: [clean(v) for v in m[c]] if c in m else [None] * len(hexes) for c in metric_cols}
    lab = j.dropna(subset=[cell, "block_address"]).groupby(cell)["block_address"].agg(lambda x: x.mode().iloc[0])
    payload["label"] = [pretty_block(lab.get(h, "")) for h in hexes]
    # district of hexes without calls
    if any(d is None for d in payload["district"]) and "police_district" in m:
        payload["district"] = [d if d is not None else (None if pd.isna(m["police_district"].iloc[i]) else int(m["police_district"].iloc[i]))
                               for i, d in enumerate(payload["district"])]
    lk = pd.DataFrame({cell: hexes, "police_district": payload["district"]})
    payload["district_outlines"], payload["district_labels"] = district_outlines(lk, cell)
    city = hexm.attrs.get("city", {})
    payload["city"] = {k: (None if v is None or pd.isna(v) else float(v)) for k, v in city.items()}
    payload["flag_text"] = FLAG_TEXT
    note_eb = "Empirical-Bayes smoothed; colors show distance from the citywide rate."
    payload["layers"] = [
        {"key": "density", "label": "Call density", "kind": "density", "fmt": "num",
         "about": "All calls for service (excluding void/duplicate/test). Use the filters to slice by year, category and time of day."},
        {"key": "eb_rate_call_to_report", "label": "Call → filed report", "kind": "diverging", "fmt": "pct",
         "city": city.get("eb_rate_call_to_report"), "note": note_eb,
         "about": "Share of resident calls in report-expected categories (violent, property, domestic, shootings) that were confirmed and have a police report on file (any EPR record, incident or supplemental). Low = calls that don't become reports. Months without published EPR data (most of 2025) are left out."},
        {"key": "eb_rate_reported_given_confirmed", "label": "Confirmed → filed report", "kind": "diverging", "fmt": "pct",
         "city": city.get("eb_rate_reported_given_confirmed"), "note": note_eb,
         "about": "Of confirmed report-expected incidents (disposition RTF/NAT), the share with a police report on file (any EPR record, incident or supplemental)."},
        {"key": "eb_rate_confirmed", "label": "Call → confirmed incident", "kind": "diverging", "fmt": "pct",
         "city": city.get("eb_rate_confirmed"), "note": note_eb,
         "about": "Share of resident calls closed as report-to-follow or necessary-action-taken (vs gone on arrival, unfounded, cancelled)."},
        {"key": "share_goa_unf", "label": "Gone on arrival / unfounded", "kind": "sequential", "fmt": "pct",
         "about": "Share of resident calls where officers found no one or found the call unfounded."},
        {"key": "streetlight_per_1k", "label": "311: streetlight outages per 1,000", "kind": "sequential", "fmt": "num",
         "about": "Non-duplicate 311 streetlight requests per 1,000 residents per year, 2019–2025."},
        {"key": "illegal_dumping_per_1k", "label": "311: illegal dumping per 1,000", "kind": "sequential", "fmt": "num",
         "about": "Non-duplicate 311 illegal-dumping requests per 1,000 residents per year."},
        {"key": "blight_per_1k", "label": "311: blight / property per 1,000", "kind": "sequential", "fmt": "num",
         "about": "Non-duplicate 311 blight / property-maintenance requests per 1,000 residents per year."},
        {"key": "calls_per_shooting", "label": "Gunfire calls per shooting", "kind": "sequential", "fmt": "num",
         "about": "Resident shots-fired / shooting calls near each confirmed shooting (same or adjacent hex, short window). Shown for hexes with at least 3 shootings."},
        {"key": "underreport", "label": "Under-reporting flags", "kind": "category", "fmt": "cat",
         "classes": [["flag_gun", "Low gunfire-call response (watch list)"], ["flag_burg", "Low resident burglary reporting"],
                     ["flag_both", "Both"], ["none", "Not flagged"]],
         "about": "Indirect signals for follow-up, not proof. Gunfire: hexes with 10+ confirmed shootings that drew unusually few resident gunfire calls (one-sided negative-binomial test, p < 0.05). Unless a scorecard says a hex is significant after multiple-testing correction, treat these as a watch list. Burglary: bottom 10% of areas by the share of burglary reports that began with a resident call."},
        {"key": "gi_call_to_report", "label": "Hot/cold spots: call → report", "kind": "category", "fmt": "cat",
         "classes": [["hot", "Hot spot (high, clustered)"], ["cold", "Cold spot (low, clustered)"], ["ns", "Not significant"]],
         "about": "Getis-Ord Gi* on the smoothed call→report rate using H3 neighbor rings (permutation p-values, FDR 5%)."},
    ]
    payload["public"] = public
    payload["scorecard_href"] = scorecard_href
    if public:
        payload["layers"] = [L for L in payload["layers"] if L["key"] not in PRIVATE_LAYERS]
        payload["metrics"] = {k: v for k, v in payload["metrics"].items() if k not in PRIVATE_METRICS}
        payload["flag_text"] = {}
    return payload


def sample_payload_v2(public: bool = False, res: int = 8, seed: int = 11) -> dict:
    """Map v2 on SYNTHETIC data - lets anyone work on the frontend without the full pipeline."""
    rng = np.random.default_rng(seed)
    pts = sample_points()
    streets = ["Tulane Av", "Canal St", "St Claude Av", "Chef Menteur Hwy", "Magazine St", "Broad St",
               "Claiborne Av", "Elysian Fields Av", "Gentilly Bd", "Read Bd", "Louisa St", "Esplanade Av"]
    pts["block_address"] = ["{:03d}XX {}".format(int(b), s) for b, s in
                            zip(rng.integers(1, 80, len(pts)), rng.choice(streets, len(pts)))]
    pts = assign_h3(pts, resolutions=(res,))
    cell = "h3_r{}".format(res)
    hexes = pts[cell].dropna().unique()
    n = len(hexes)
    city = {"eb_rate_confirmed": 0.75, "eb_rate_call_to_report": 0.66, "eb_rate_reported_given_confirmed": 0.97}
    # east of the Industrial Canal gets lower rates, like District 7 in the real data
    lon = np.array([__import__("h3").cell_to_latlng(h)[1] for h in hexes])
    east = (lon > -90.01).astype(float)
    hexm = pd.DataFrame({
        cell: hexes,
        "eb_rate_confirmed": np.clip(rng.normal(0.76 - 0.06 * east, 0.03), 0, 1),
        "eb_rate_call_to_report": np.clip(rng.normal(0.67 - 0.05 * east, 0.04), 0, 1),
        "eb_rate_reported_given_confirmed": np.clip(rng.normal(0.97, 0.01, n), 0, 1),
        "share_goa_unf": np.clip(rng.normal(0.24 + 0.06 * east, 0.03), 0, 1),
        "share_self_initiated_all": np.clip(rng.normal(0.35, 0.08, n), 0, 1),
        "n_shootings": rng.poisson(6, n),
        "calls_per_shooting": np.clip(rng.normal(0.5 - 0.15 * east, 0.1), 0, None),
        "streetlight_per_1k": rng.gamma(2, 2, n), "illegal_dumping_per_1k": rng.gamma(2, 1.5, n),
        "blight_per_1k": rng.gamma(2, 3, n),
        "underreport": rng.choice(["none", "flag_gun", "flag_burg", "flag_both"], n, p=[.9, .05, .04, .01]),
        "gi_call_to_report": rng.choice(["ns", "hot", "cold"], n, p=[.85, .07, .08]),
    })
    hexm.loc[hexm["n_shootings"] < 3, ["n_shootings", "calls_per_shooting"]] = np.nan
    hexm.attrs["city"] = city
    pop = pd.DataFrame({cell: hexes, "pop": rng.gamma(3, 400, n)})
    title = "Map v2 prototype - SYNTHETIC sample data" + (" (public view)" if public else "")
    return build_payload_v2(pts, hexm, res=res, pop=pop, title=title, public=public)


def render_v2(payload: dict, out_path: Path) -> Path:
    html = TEMPLATE_V2.read_text().replace("/*__DATA__*/null", json.dumps(payload, separators=(",", ":")))
    html = html.replace("__TITLE__", payload["title"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(html)
    return out_path
