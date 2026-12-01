"""Per-district scorecards: volume, funnel ratios vs citywide, under-reporting flags, top 311
conditions. One standalone HTML page per NOPD district + an index, and one CSV.

TODOs covered
- Design the district scorecard template -> TEMPLATE
- Draft the scorecards                   -> build_scorecards(), render_scorecards()
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from jinja2 import Template

from . import config
from .population import acs_vintage

METRICS = [
    # key, label, fmt, higher_is ("good"/"bad"/None) - None = descriptive only
    ("calls_per_year", "Calls per year, all (city column = average district)", "int", None),
    ("resident_calls_per_1k", "Resident calls per 1,000 residents per year", "1f", None),
    ("share_self_initiated", "Officer-initiated share of calls", "pct", None),
    ("rate_confirmed", "Resident calls confirmed (RTF/NAT)", "pct", None),
    ("share_goa_unf", "Resident calls gone-on-arrival / unfounded", "pct", None),
    ("rate_call_to_report", "Report-expected calls -> filed report", "pct", None),
    ("rate_reported_given_confirmed", "Confirmed report-expected incidents -> filed report", "pct", None),
    ("median_response_min", "Median response time, resident calls (min)", "1f", None),
    ("calls_per_shooting", "Gunfire calls per confirmed shooting", "2f", None),
    ("share_resident_burglary_reports", "Burglary reports that started with a resident call", "pct", None),
    ("streetlight_per_1k", "311 streetlight reports per 1,000 residents per year", "1f", None),
    ("illegal_dumping_per_1k", "311 illegal-dumping reports per 1,000 per year", "1f", None),
    ("blight_per_1k", "311 blight / property reports per 1,000 per year", "1f", None),
]


def _district_rollup(j: pd.DataFrame, s311: pd.DataFrame, pop9: pd.DataFrame, lk9: pd.DataFrame,
                     linked: pd.DataFrame | None, burg: pd.DataFrame | None) -> pd.DataFrame:
    years = j["year"].nunique()
    calls = j[j["stage_call"] & j["police_district"].between(1, 8).fillna(False)]
    res = calls[~calls["self_initiated"]]
    rep = res[res["report_expected"] & res["report_observed"]]     # months with EPR published
    pop9 = pop9.merge(lk9[["h3_r9", "police_district"]], on="h3_r9", how="inner")
    dpop = pop9.groupby("police_district")["pop"].sum()

    def by(df, f):
        return df.groupby("police_district").apply(f, include_groups=False)

    out = pd.DataFrame({
        "calls_per_year": calls.groupby("police_district").size() / years,
        "pop": dpop,
        "resident_calls_per_1k": res.groupby("police_district").size() / years / dpop * 1000,
        "share_self_initiated": calls.groupby("police_district")["self_initiated"].mean(),
        "rate_confirmed": res.groupby("police_district")["stage_confirmed"].mean(),
        "share_goa_unf": by(res, lambda g: (g["is_goa"] | g["is_unfounded"]).mean()),
        "rate_call_to_report": rep.groupby("police_district")["stage_confirmed_reported"].mean(),
        "rate_reported_given_confirmed": by(rep, lambda g: g.loc[g["stage_confirmed"], "stage_confirmed_reported"].mean()),
        "median_response_min": res.groupby("police_district")["response_min"].median(),
    })
    city = pd.Series({
        "calls_per_year": len(calls) / years / max(calls["police_district"].nunique(), 1), "pop": dpop.sum(),
        "resident_calls_per_1k": len(res) / years / dpop.sum() * 1000,
        "share_self_initiated": calls["self_initiated"].mean(),
        "rate_confirmed": res["stage_confirmed"].mean(),
        "share_goa_unf": (res["is_goa"] | res["is_unfounded"]).mean(),
        "rate_call_to_report": rep["stage_confirmed_reported"].mean(),
        "rate_reported_given_confirmed": rep.loc[rep["stage_confirmed"], "stage_confirmed_reported"].mean(),
        "median_response_min": res["response_min"].median(),
    })
    if linked is not None and len(linked):
        g = linked.groupby("police_district").agg(n=("item_id", "size"), c=("linked_calls", "sum"))
        out["calls_per_shooting"] = g["c"] / g["n"]
        out["n_shootings"] = g["n"]
        city["calls_per_shooting"] = g["c"].sum() / g["n"].sum()
        city["n_shootings"] = g["n"].sum()
    if burg is not None:
        b = burg.groupby("police_district")[["n_reports", "n_reports_resident"]].sum()
        out["share_resident_burglary_reports"] = b["n_reports_resident"] / b["n_reports"]
        city["share_resident_burglary_reports"] = _div(b["n_reports_resident"].sum(), b["n_reports"].sum())
    s = s311[s311["in_study_window"] & ~s311["is_duplicate"] & ~s311["is_invalid"]]
    s = s.merge(lk9[["h3_r9", "police_district"]], on="h3_r9", how="inner")
    sy = s["year"].nunique() or 1
    for c in ("streetlight", "illegal_dumping", "blight"):
        n = s[s["cond_" + c]].groupby("police_district").size()
        out[c + "_per_1k"] = n / sy / dpop * 1000
        city[c + "_per_1k"] = n.sum() / sy / dpop.sum() * 1000
    out.index = out.index.astype(int)
    return out, city


def build_scorecards(j, s311, pop9, lk9, hexflags8: pd.DataFrame | None = None, linked=None, burg=None,
                     hotspots9: pd.DataFrame | None = None) -> dict:
    """Everything the template needs, per district. Also returns a tidy CSV-ready table."""
    lk9 = lk9.copy()
    lk9["police_district"] = pd.to_numeric(lk9["police_district"], errors="coerce")
    if burg is not None and "police_district" not in burg:
        lk8 = j.dropna(subset=["h3_r8", "police_district"]).groupby("h3_r8")["police_district"].agg(
            lambda s: s.mode().iloc[0])
        burg = burg.assign(police_district=burg["h3_r8"].map(lk8))
    dist, city = _district_rollup(j, s311, pop9, lk9, linked, burg)
    ranks = dist.rank(ascending=False)
    cards = {}
    calls = j[j["stage_call"] & j["police_district"].between(1, 8).fillna(False)]
    res = calls[~calls["self_initiated"]]
    s = s311[s311["in_study_window"] & ~s311["is_duplicate"] & ~s311["is_invalid"]].merge(
        lk9[["h3_r9", "police_district"]], on="h3_r9", how="inner")
    # readable hex labels: most common block address of calls in the hex
    label8 = j.dropna(subset=["h3_r8", "block_address"]).groupby("h3_r8")["block_address"].agg(
        lambda x: x.mode().iloc[0])
    for d in sorted(dist.index):
        metrics = []
        for key, label, fmt, _ in METRICS:
            if key not in dist:
                continue
            v, c = dist.at[d, key], city.get(key, np.nan)
            metrics.append({"key": key, "label": label, "value": _fmt(v, fmt), "city": _fmt(c, fmt),
                            "diff": _diff(v, c, fmt), "rank": "" if pd.isna(ranks.at[d, key]) else int(ranks.at[d, key]),
                            "bar": _bar(v, dist[key])})
        rd = res[res["police_district"] == d]
        trend = rd.groupby("year").agg(calls=("item_id", "size"))
        rr = rd[rd["report_expected"] & rd["report_observed"]].groupby("year")["stage_confirmed_reported"].mean()
        trend["call_to_report"] = rr
        trend = [{"year": int(y), "calls": int(r.calls), "c2r": _fmt(r.call_to_report, "pct")}
                 for y, r in trend.iterrows()]
        top_types = rd["type_text"].value_counts().head(8)
        top311 = s[s["police_district"] == d]["request_reason"].value_counts().head(6)
        flags = []
        if hexflags8 is not None:
            hf = hexflags8[hexflags8["police_district"] == d]
            for _, r in hf.iterrows():
                flags.append({"hex": r["h3_r8"], "where": label8.get(r["h3_r8"], ""), "why": r["why"]})
        hot = cold = 0
        if hotspots9 is not None and "eb_rate_call_to_report_hotspot" in hotspots9:
            hs = hotspots9.merge(lk9[["h3_r9", "police_district"]], on="h3_r9")
            hs = hs[hs["police_district"] == d]["eb_rate_call_to_report_hotspot"]
            hot, cold = int((hs == "hot").sum()), int((hs == "cold").sum())
        cards[d] = {"district": d, "metrics": metrics, "trend": trend, "population": _fmt(dist.at[d, "pop"], "int"),
                    "top_types": [{"t": t, "n": f"{n:,}"} for t, n in top_types.items()],
                    "top311": [{"t": t, "n": f"{n:,}"} for t, n in top311.items()],
                    "flags": flags, "gi_hot": hot, "gi_cold": cold,
                    "n_shootings": _fmt(dist.at[d, "n_shootings"], "int") if "n_shootings" in dist else "–"}
    table = dist.copy()
    table.loc["citywide"] = city
    return {"cards": cards, "table": table, "city": city}


def _div(a, b):
    return float(a) / float(b) if b else np.nan


def _fmt(v, f):
    if v is None or (isinstance(v, float) and np.isnan(v)) or pd.isna(v):
        return "–"
    return {"int": "{:,.0f}", "1f": "{:,.1f}", "2f": "{:,.2f}", "pct": "{:.1%}"}[f].format(v)


def _diff(v, c, f):
    if pd.isna(v) or pd.isna(c) or not c:
        return ""
    if f == "pct":
        return "{:+.1f} pts".format((v - c) * 100)
    return "{:+.0%}".format(v / c - 1)


def _bar(v, series):
    lo, hi = series.min(), series.max()
    if pd.isna(v) or hi == lo:
        return 50
    return int(round((v - lo) / (hi - lo) * 100))


TEMPLATE = Template(r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>District {{ c.district }} scorecard</title>
<style>
:root{--ink:#1f1f1d;--ink2:#4a4945;--muted:#6b6a66;--line:#e6e5e1;--bg:#f7f6f3;--surface:#fff;--accent:#256abf;--warn:#b8432f}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:980px;margin:0 auto;padding:28px 20px 48px}
h1{font-size:24px;margin:0}h2{font-size:15px;margin:28px 0 10px}
.sub{color:var(--muted);margin:4px 0 0}
.nav{font-size:12px;color:var(--muted);margin-bottom:14px}.nav a{color:var(--accent);text-decoration:none;margin-right:8px}
.card{background:var(--surface);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:middle}
th{font-size:11px;color:var(--muted);font-weight:500}td.n{text-align:right;white-space:nowrap}
.bar{position:relative;height:6px;background:#eeede9;border-radius:3px;width:90px}
.bar i{position:absolute;top:-3px;width:3px;height:12px;background:var(--accent);border-radius:1px}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:14px}
.flag{color:var(--warn);font-weight:600}.muted{color:var(--muted);font-size:12px}
ul{margin:0;padding-left:18px}li{margin:2px 0}
code{font-size:11px;color:var(--ink2)}
.note{font-size:12px;color:var(--muted);margin-top:28px;border-top:1px solid var(--line);padding-top:12px}
@media (max-width:600px){.bar{display:none}}
</style></head><body><main>
<div class="nav"><a href="../maps/map_v2.html#d={{ c.district }}">Map of District {{ c.district }}</a><a href="index.html">All districts</a>{% for d in all %}<a href="district_{{ d }}.html">{{ d }}</a>{% endfor %}</div>
<h1>NOPD District {{ c.district }}</h1>
<p class="sub">Calls for service → confirmed incidents → filed police reports, {{ years }} · population ≈ {{ c.population }} (ACS {{ acs }})</p>

<h2>Funnel and volume vs. citywide</h2>
<div class="card" style="overflow-x:auto"><table>
<tr><th>Measure</th><th class="n">District</th><th class="n">Citywide</th><th class="n">Difference</th><th class="n">Rank (of 8)</th><th>Position among districts</th></tr>
{% for m in c.metrics %}<tr><td>{{ m.label }}</td><td class="n"><b>{{ m.value }}</b></td><td class="n">{{ m.city }}</td><td class="n">{{ m.diff }}</td><td class="n">{{ m.rank }}</td>
<td><div class="bar"><i style="left:{{ m.bar }}%"></i></div></td></tr>{% endfor %}
</table><p class="muted">Rank 1 = highest value. "Report-expected" calls are categories where a report normally follows (violent, property, domestic, shootings). Bars place the district between the lowest (left) and highest (right) district.</p></div>

<h2>Under-reporting flags</h2>
<div class="card">
{% if c.flags %}<p><span class="flag">{{ c.flags|length }} area{{ '' if c.flags|length == 1 else 's' }} flagged</span> (H3 res-8 hexes, ~0.7 km²):</p>
<table><tr><th>Hex</th><th>Near</th><th>Why</th></tr>
{% for f in c.flags %}<tr><td><code>{{ f.hex }}</code></td><td>{{ f.where }}</td><td>{{ f.why }}</td></tr>{% endfor %}</table>
{% else %}<p>No hexes in this district met the flag thresholds.</p>{% endif %}
<p class="muted">Confirmed shootings: {{ c.n_shootings }}. Getis-Ord Gi* on the call→report rate (res 9, FDR 5%): {{ c.gi_hot }} hot-spot hexes, {{ c.gi_cold }} cold-spot hexes. Flags are indirect signals, not proof of under-reporting. See the method note below.</p>
</div>

<div class="grid">
<div><h2>Resident calls and call→report rate by year</h2><div class="card"><table>
<tr><th>Year</th><th class="n">Resident calls</th><th class="n">Call→report</th></tr>
{% for t in c.trend %}<tr><td>{{ t.year }}</td><td class="n">{{ "{:,}".format(t.calls) }}</td><td class="n">{{ t.c2r }}</td></tr>{% endfor %}
</table></div></div>
<div><h2>Most common resident call types</h2><div class="card"><table>
{% for t in c.top_types %}<tr><td>{{ t.t }}</td><td class="n">{{ t.n }}</td></tr>{% endfor %}</table></div>
<h2>Top 311 requests (non-duplicate)</h2><div class="card"><table>
{% for t in c.top311 %}<tr><td>{{ t.t }}</td><td class="n">{{ t.n }}</td></tr>{% endfor %}</table></div></div>
</div>

<p class="note">Sources: NOPD Calls for Service and Electronic Police Reports 2019–2025 and 311 OPCD calls (data.nola.gov), joined on item number. Locations are block-masked. Gunfire calls per shooting counts resident shots-fired/shooting calls (including CAD duplicates) in the same or nearby hexes within the chosen time window around each confirmed shooting; the placebo (same place and hour, ±7/14 days) is in <code>outputs/tables/underreport_*.csv</code>. Absence of calls is inferred, not observed; NOPD staffing and policy also move these numbers. Generated {{ generated }}.</p>
</main></body></html>""")

INDEX = Template(r"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>District scorecards</title><style>
body{margin:0;background:#f7f6f3;color:#1f1f1d;font:14px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif}
main{max-width:1100px;margin:0 auto;padding:28px 20px}h1{font-size:22px;margin:0 0 4px}
.wrap{overflow-x:auto;background:#fff;border:1px solid #e6e5e1;border-radius:10px}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;width:100%}th,td{padding:7px 10px;border-bottom:1px solid #e6e5e1;text-align:right;white-space:nowrap}
th{font-size:11px;color:#6b6a66;font-weight:500}td:first-child,th:first-child{text-align:left}a{color:#256abf}
tr.city td{font-weight:600;background:#fafaf8}p{color:#6b6a66}
</style></head><body><main><h1>NOPD district scorecards</h1><p>{{ years }} · click a district for its full card · <a href="../maps/map_v2.html">open the map</a></p>
<div class="wrap"><table><tr><th>District</th>{% for k, l in cols %}<th>{{ l }}</th>{% endfor %}<th>Flagged areas</th></tr>
{% for d, row in rows %}<tr><td><a href="district_{{ d }}.html">District {{ d }}</a></td>{% for k, l in cols %}<td>{{ row[k] }}</td>{% endfor %}<td>{{ nflags[d] }}</td></tr>{% endfor %}
<tr class="city"><td>Citywide</td>{% for k, l in cols %}<td>{{ city[k] }}</td>{% endfor %}<td>{{ nflags_total }}</td></tr>
</table></div></main></body></html>""")


def render_scorecards(sc: dict, out_dir: Path) -> list[Path]:
    from datetime import date

    out_dir.mkdir(parents=True, exist_ok=True)
    ys = config.years()
    years = "{}–{}".format(min(ys), max(ys))
    acs = acs_vintage()
    all_d = sorted(sc["cards"])
    paths = []
    for d, c in sc["cards"].items():
        p = out_dir / "district_{}.html".format(d)
        p.write_text(TEMPLATE.render(c=c, all=all_d, years=years, acs=acs, generated=date.today().isoformat()))
        paths.append(p)
    fmts = {k: f for k, _, f, _ in METRICS}
    cols = [(k, lbl) for k, lbl, _, _ in METRICS if k in sc["table"]]
    rows = [(d, {k: _fmt(sc["table"].at[d, k], fmts[k]) for k, _ in cols}) for d in all_d]
    city = {k: _fmt(sc["city"].get(k), fmts[k]) for k, _ in cols}
    nflags = {d: len(sc["cards"][d]["flags"]) for d in all_d}
    (out_dir / "index.html").write_text(INDEX.render(cols=cols, rows=rows, city=city, years=years,
                                                     nflags=nflags, nflags_total=sum(nflags.values())))
    return paths
