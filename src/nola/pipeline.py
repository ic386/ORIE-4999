"""Reproducible pipeline. Each step reads the previous step's parquet and writes its own.

    python -m nola.pipeline fetch --sample 20000   # dev pull
    python -m nola.pipeline all                    # everything after fetch

Steps: fetch -> dictionary -> clean -> join -> qa -> h3 -> calendar -> tables -> population
       -> conditions -> funnel -> temporal -> spatial -> underreport -> models -> panel -> dedup
       -> scorecards -> map
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from . import config

P = config.PROCESSED
I = config.INTERIM  # noqa: E741
T = config.TABLES


def _save_tables(tables: dict[str, pd.DataFrame], prefix: str) -> None:
    for name, df in tables.items():
        df.to_csv(T / "{}_{}.csv".format(prefix, name))


# --------------------------------------------------------------------------- steps
def step_fetch(args):
    from .socrata import fetch_all

    srcs = args.sources or ("calls_for_service", "epr", "service_311")
    fetch_all(sources=srcs, years=args.years, sample=args.sample)


def step_dictionary(args):
    from .dictionary import write_dictionary_outputs

    write_dictionary_outputs()


def step_clean(args):
    from . import clean
    from .socrata import read_raw

    cfs = clean.clean_cfs(read_raw("calls_for_service"))
    cfs.to_parquet(I / "cfs.parquet", index=False)
    rows = clean.clean_epr_rows(read_raw("epr"))
    rows.to_parquet(I / "epr_rows.parquet", index=False)
    items = clean.collapse_epr(rows)
    items.to_parquet(I / "epr_items.parquet", index=False)
    s311 = clean.clean_311(read_raw("service_311"))
    s311.to_parquet(I / "s311.parquet", index=False)
    clean.cleaning_log().to_csv(T / "cleaning_log.csv", index=False)
    print("[clean] cfs={:,} epr_items={:,} (rows {:,}) 311={:,}".format(len(cfs), len(items), len(rows), len(s311)))


def step_join(args):
    from .funnel import apply_crosswalk, assign_stages
    from .join import epr_coverage, join_cfs_epr, match_rate_report

    cfs = pd.read_parquet(I / "cfs.parquet")
    items = pd.read_parquet(I / "epr_items.parquet")
    j = join_cfs_epr(cfs, items)
    j = j.join(apply_crosswalk(j["type_text"]))
    # ShotSpotter alerts come in with selfinitiated = N but are sensor-generated, not residents
    sensor = j["category"].eq("shotspotter")
    j["initiated_by"] = np.where(sensor, "sensor", np.where(j["self_initiated"], "officer", "resident"))
    j["self_initiated"] = j["self_initiated"] | sensor
    j["report_observed"], cov = epr_coverage(j)
    cov.to_csv(T / "qa_epr_coverage_by_month.csv")
    gaps = cov.index[~cov["report_observed"]].tolist()
    if gaps:
        print("[join] EPR not published for {} months - report stage excluded there: {}".format(len(gaps), gaps))
    j = assign_stages(j)
    j.to_parquet(P / "cfs_epr.parquet", index=False)
    rep = match_rate_report(j, items)
    _save_tables(rep, "match")
    o = rep["cfs_overall"].iloc[0]
    print("[join] {:,} calls; {:.1%} have an EPR "
          "({:.1%} of resident-initiated) -> outputs/tables/match_*.csv".format(int(o.n_cfs), o.share_with_epr, o.resident_share_with_epr))


def step_qa(args):
    from .dictionary import code_stability, year_over_year_jaccard
    from .funnel import crosswalk_review

    j = pd.read_parquet(P / "cfs_epr.parquet")
    for col in ("disposition", "type_text", "initial_type_text", "priority"):
        code_stability(j, col).to_csv(T / "qa_cfs_{}_by_year.csv".format(col))
        year_over_year_jaccard(j, col).to_csv(T / "qa_cfs_{}_jaccard.csv".format(col), index=False)
    rows = pd.read_parquet(I / "epr_rows.parquet")
    rows["year"] = rows["source_year"]
    for col in ("disposition", "signal_type", "report_type"):
        code_stability(rows, col).to_csv(T / "qa_epr_{}_by_year.csv".format(col))
    crosswalk_review(j).to_csv(T / "qa_call_type_crosswalk_review.csv")

    by_year = j.groupby("year").agg(
        n=("item_id", "size"),
        geocoded=("coord_source", lambda s: s.ne("none").mean()),
        from_state_plane=("coord_source", lambda s: s.eq("state_plane").mean()),
        beat_parsed=("zone", lambda s: s.notna().mean()),
        missing_arrival=("time_arrive", lambda s: s.isna().mean()),
        self_initiated=("self_initiated", "mean"),
        unmapped_category=("category", lambda s: s.isin(["other", "unmapped"]).mean()),
    )
    by_year.to_csv(T / "qa_cfs_completeness_by_year.csv")

    s311 = pd.read_parquet(I / "s311.parquet")
    stamps = s311["date_created"].value_counts().head(25).rename("rows_sharing_timestamp")
    stamps.to_csv(T / "qa_311_shared_created_timestamps.csv")
    s311.groupby("year")[["is_duplicate", "is_invalid", "cond_streetlight", "cond_illegal_dumping",
                         "cond_blight"]].mean().to_csv(T / "qa_311_flags_by_year.csv")
    print("[qa] wrote outputs/tables/qa_*.csv - review crosswalk + dispositions, then edit config/funnel.yaml")


def step_h3(args):
    from .h3utils import assign_h3, modal_lookup, resolution_sensitivity

    p = config.params()["h3"]
    res = (p["public_res"], p["analysis_res"])
    j = pd.read_parquet(P / "cfs_epr.parquet")
    # station / HQ / jail geocodes don't describe the block -> no hex (still counted in district totals)
    pts = j[["lat", "lon"]].copy()
    if "at_police_facility" in j:
        pts.loc[j["at_police_facility"].fillna(False).astype(bool).to_numpy(), ["lat", "lon"]] = float("nan")
    cells = assign_h3(pts, resolutions=res)
    for r in res:
        j["h3_r{}".format(r)] = cells["h3_r{}".format(r)]
    j.to_parquet(P / "cfs_epr_h3.parquet", index=False)
    s = assign_h3(pd.read_parquet(I / "s311.parquet"), resolutions=res)
    s.to_parquet(P / "s311_h3.parquet", index=False)
    for r in res:
        cell = "h3_r{}".format(r)
        lk = modal_lookup(j, cell, "police_district")
        for extra in ("zone", "subzone"):
            lk = lk.merge(modal_lookup(j, cell, extra), on=cell, how="outer")
        lk.to_csv(T / "hex_r{}_to_nopd_district_zone.csv".format(r), index=False)
    resolution_sensitivity(j, resolutions=p["sensitivity_res"]).to_csv(
        T / "h3_resolution_sensitivity.csv", index=False)
    print("[h3] indexed {:.1%} of calls, "
          "{:.1%} of 311 requests".format(j['h3_r{}'.format(res[1])].notna().mean(), s['h3_r{}'.format(res[1])].notna().mean()))


def step_calendar(args):
    from .events import build_calendar

    ys = config.years()
    cal = build_calendar("{}-01-01".format(min(ys)), "{}-12-31".format(max(ys)))
    cal.to_parquet(P / "calendar.parquet", index=False)
    cal.to_csv(T / "event_calendar.csv", index=False)
    print("[calendar] {:,} days, {} event days, "
          "{} confounder days".format(len(cal), cal['any_event'].sum(), cal['any_confounder'].sum()))


def step_tables(args):
    from .funnel import analysis_table, funnel_counts, long_stage_table

    j = pd.read_parquet(P / "cfs_epr_h3.parquet")
    p = config.params()["h3"]
    for r in (p["public_res"], p["analysis_res"]):
        wide = analysis_table(j, r)
        wide.to_parquet(P / "funnel_hex_r{}_category.parquet".format(r), index=False)
        long_stage_table(wide, ["h3_r{}".format(r), "category"]).to_parquet(
            P / "funnel_hex_r{}_category_stage_long.parquet".format(r), index=False)
        analysis_table(j, r, extra_by=["year"]).to_parquet(P / "funnel_hex_r{}_category_year.parquet".format(r), index=False)
    # NOPD units - tabular breakdowns for districts (Ryan)
    for unit in ("police_district", "zone", "subzone"):
        funnel_counts(j, [unit, "category"]).to_csv(T / "funnel_by_{}_category.csv".format(unit), index=False)
        funnel_counts(j, [unit]).to_csv(T / "funnel_by_{}.csv".format(unit), index=False)
    print("[tables] funnel tables -> data/processed/, NOPD-unit breakdowns -> outputs/tables/")


def step_population(args):
    from .population import build_hex_population, per_capita

    pops = build_hex_population(resolutions=(config.params()["h3"]["public_res"],
                                             config.params()["h3"]["analysis_res"]))
    for r, pop in pops.items():
        pop.to_parquet(P / "hex_r{}_population.parquet".format(r), index=False)
        f = P / "funnel_hex_r{}_category.parquet".format(r)
        if f.exists():
            wide = pd.read_parquet(f)
            cols = ["n_calls", "n_resident", "n_confirmed", "n_confirmed_reported"]
            tot = wide.groupby("h3_r{}".format(r), as_index=False)[cols].sum()
            per_capita(tot, pop, "h3_r{}".format(r), cols).to_csv(
                T / "hex_r{}_per_capita.csv".format(r), index=False)
    print("[population] block-group -> hex population + per-capita tables written")


def step_temporal(args):
    from . import temporal as tm

    j = pd.read_parquet(P / "cfs_epr_h3.parquet")
    j = j[j["stage_call"]]
    F = config.FIGURES
    tm.plot_heatmap(tm.hour_weekday(j), "All calls for service: hour x weekday", F / "heatmap_all.png")
    res = j[~j["self_initiated"]]
    tm.plot_heatmap(tm.hour_weekday(res), "Resident-initiated calls: hour x weekday", F / "heatmap_resident.png")
    for cat in j["category"].value_counts().head(8).index:
        tm.plot_heatmap(tm.hour_weekday(j[j["category"] == cat]), "{}: hour x weekday".format(cat.replace('_', ' ').title()),
                        F / "heatmap_cat_{}.png".format(cat))
    for d in sorted(j["police_district"].dropna().unique()):
        tm.plot_heatmap(tm.hour_weekday(j[j["police_district"] == d]), "District {}: hour x weekday".format(d),
                        F / "heatmap_district_{}.png".format(d))

    cal = pd.read_parquet(P / "calendar.parquet")
    ev = [c for c in cal.columns if c in {"mardi_gras_day", "lundi_gras", "parade_day", "jazz_fest",
                                          "essence_fest", "southern_decadence", "bayou_classic", "sugar_bowl",
                                          "super_bowl_lix", "new_years_day", "july_4", "halloween",
                                          "new_years_eve", "second_lines", "special_events"}]
    cf = [c for c in cal.columns if c.startswith("hurricane_") or c in {"covid_stay_home", "bourbon_st_attack"}]
    daily = tm.daily_counts(j, start=cal["date"].min(), end=cal["date"].max())
    daily.to_frame().to_csv(T / "daily_call_counts.csv")
    tm.holiday_lift_ratio(daily, cal, ev).to_csv(T / "holiday_lift_ratio.csv", index=False)
    reg = tm.holiday_lift_regression(daily, cal, ev, cf)
    reg.to_csv(T / "holiday_lift_regression_irr.csv", index=False)
    comp = tm.seasonality(daily)
    comp.to_csv(T / "seasonality_components.csv")
    tm.plot_seasonality(comp, F / "seasonality_decomposition.png")
    print("[temporal] heatmaps -> outputs/figures/, lift tables -> outputs/tables/ (NB alpha={:.3f})".format(reg.attrs['alpha']))


def _map_v2(j, pop):
    from .maps import build_payload_v2, render_v2

    r8 = _res()[0]
    cell = "h3_r{}".format(r8)
    n_years = len(config.years())
    hf = pd.read_parquet(P / "hex_r{}_funnel.parquet".format(r8))
    cond = pd.read_parquet(P / "hex_r{}_311_conditions.parquet".format(r8))
    m = hf.merge(cond, on=cell, how="outer")
    small = m["n_calls"].fillna(0) < 20          # raw shares are noise below ~20 calls
    m.loc[small, ["share_goa_unf", "share_self_initiated_all"]] = None
    for c in ("streetlight", "illegal_dumping", "blight"):
        m["{}_per_1k".format(c)] = m["n_{}_per_1k".format(c)] / n_years
    gun = pd.read_csv(T / "underreport_shootings_hex_r{}.csv".format(r8))
    gun = gun[gun["n_shootings"] >= 3][[cell, "n_shootings", "calls_per_shooting", "eb_calls_per_shooting"]]
    m = m.merge(gun, on=cell, how="left")
    flags = _flags_r8(j).set_index(cell)["kind"]
    m["underreport"] = m[cell].map(flags).fillna("none")
    hs = pd.read_parquet(P / "hex_r{}_hotspots.parquet".format(r8)).set_index(cell)
    m["gi_call_to_report"] = m[cell].map(hs["eb_rate_call_to_report_hotspot"]) if "eb_rate_call_to_report_hotspot" in hs else None
    m = m.merge(_lookup(r8)[[cell, "police_district"]], on=cell, how="left")
    m = m[m["n_calls"].fillna(0) + m["n_311_total"].fillna(0) > 0]
    tot = hf.sum(numeric_only=True)
    m.attrs["city"] = {"eb_rate_confirmed": tot["n_confirmed"] / tot["n_calls"],
                       "eb_rate_call_to_report": tot["n_confirmed_reported"] / tot["n_rep_calls"],
                       "eb_rate_reported_given_confirmed": tot["n_confirmed_reported"] / tot["n_rep_confirmed"]}
    ys = config.years()
    title = "New Orleans: calls → incidents → reports, {}–{}".format(min(ys), max(ys))
    payload = build_payload_v2(j, m, res=r8, pop=pop, title=title)
    render_v2(payload, config.MAPS / "map_v2.html")
    # public build: no under-reporting watch-list layers (see docs/findings.md, "Needs a person")
    render_v2(build_payload_v2(j, m, res=r8, pop=pop, title=title, public=True), config.MAPS / "map_v2_public.html")
    return payload


def step_map(args):
    from .maps import build_payload, render, render_v2, sample_payload_v2, sample_points

    res = config.params()["h3"]["public_res"]
    if args.sample:
        payload = build_payload(sample_points(), res=res, title="Map v1 prototype - SYNTHETIC sample data")
        out = render(payload, config.MAPS / "map_v1_sample.html")
        render_v2(sample_payload_v2(res=res), config.MAPS / "map_v2_sample.html")
        render_v2(sample_payload_v2(public=True, res=res), config.MAPS / "map_v2_public_sample.html")
        print("[map] outputs/maps/map_v2_sample.html + map_v2_public_sample.html (synthetic)")
    else:
        j = pd.read_parquet(P / "cfs_epr_h3.parquet")
        j = j[j["stage_call"]]
        popf = P / "hex_r{}_population.parquet".format(res)
        pop = pd.read_parquet(popf) if popf.exists() else None
        payload = build_payload(j, res=res, pop=pop, title="New Orleans calls for service, 2019-2025")
        out = render(payload, config.MAPS / "map_v1.html")
        need = [P / "hex_r{}_funnel.parquet".format(res), P / "hex_r{}_311_conditions.parquet".format(res),
                P / "hex_r{}_hotspots.parquet".format(res), T / "underreport_shootings_hex_r{}.csv".format(res)]
        missing = [f.name for f in need if not f.exists()]
        if missing:
            print("[map] skipping map_v2 - run conditions/funnel/spatial/underreport first (missing {})".format(missing))
        else:
            p2 = _map_v2(j, pop)
            print("[map] outputs/maps/map_v2.html ({} hexes, {} layers) + map_v2_public.html".format(
                len(p2["hexes"]), len(p2["layers"])))
    print("[map] outputs/maps/{} ({} hexes) - open in a browser".format(out.name, len(payload['hexes'])))


def _res():
    p = config.params()["h3"]
    return p["public_res"], p["analysis_res"]


def _pop(r):
    f = P / "hex_r{}_population.parquet".format(r)
    if not f.exists():
        raise FileNotFoundError("run `python -m nola.pipeline population` first")
    return pd.read_parquet(f)


def _lookup(r):
    lk = pd.read_csv(T / "hex_r{}_to_nopd_district_zone.csv".format(r))
    lk["police_district"] = pd.to_numeric(lk["police_district"], errors="coerce")
    return lk


def step_conditions(args):
    from .models import hex_311_conditions

    s = pd.read_parquet(P / "s311_h3.parquet")
    for r in _res():
        cond = hex_311_conditions(s, r, _pop(r))
        cond.to_parquet(P / "hex_r{}_311_conditions.parquet".format(r), index=False)
        cond.to_csv(T / "hex_r{}_311_conditions.csv".format(r), index=False)
    sw = s[s["in_study_window"]]
    summary = sw.groupby("year")[["cond_streetlight", "cond_illegal_dumping", "cond_blight", "is_duplicate"]].sum()
    summary["n_requests"] = sw.groupby("year").size()
    summary.to_csv(T / "s311_conditions_by_year.csv")
    print("[conditions] 311 condition counts / km2 / per 1,000 per hex -> data/processed/hex_r*_311_conditions")


def step_funnel(args):
    from .funnel import funnel_counts, funnel_plot_table, hex_funnel_overall, plot_funnel

    j = pd.read_parquet(P / "cfs_epr_h3.parquet")
    for r in _res():
        hf = hex_funnel_overall(j, r)
        hf.to_parquet(P / "hex_r{}_funnel.parquet".format(r), index=False)
    res8 = _res()[0]
    hf = pd.read_parquet(P / "hex_r{}_funnel.parquet".format(res8))
    cell = "h3_r{}".format(res8)
    lab = j.dropna(subset=[cell, "block_address"]).groupby(cell)["block_address"].agg(lambda x: x.mode().iloc[0])
    hf["near"] = hf[cell].map(lab)
    resident = j[j["stage_call"] & ~j["self_initiated"]]
    zones = funnel_counts(resident[resident["report_expected"]], ["zone"]).rename(columns={"n_calls": "n_rep_calls"})
    zones_all = funnel_counts(resident, ["zone"])
    specs = [
        ("hex_r{}_call_to_report".format(res8), hf, "n_confirmed_reported", "n_rep_calls", "near",
         "Hexes: report-expected resident calls -> filed report"),
        ("hex_r{}_confirmed".format(res8), hf, "n_confirmed", "n_calls", "near", "Hexes: resident calls -> confirmed"),
        ("zone_call_to_report", zones, "n_confirmed_reported", "n_rep_calls", "zone",
         "NOPD zones: report-expected resident calls -> filed report"),
        ("zone_confirmed", zones_all, "n_confirmed", "n_calls", "zone", "NOPD zones: resident calls -> confirmed"),
    ]
    rows = []
    for name, g, num, den, lab_col, title in specs:
        unit = cell if lab_col == "near" else lab_col
        d = funnel_plot_table(g.dropna(subset=[unit]), num, den, unit)
        if lab_col == "near":
            d = d.merge(g[[cell, "near"]], on=cell, how="left")
            d.attrs.update(funnel_plot_table(g.dropna(subset=[unit]), num, den, unit).attrs)
        d.to_csv(T / "funnel_outliers_{}.csv".format(name), index=False)
        plot_funnel(d, num, den, title, config.FIGURES / "funnel_plot_{}.png".format(name), label_col=lab_col)
        vc = d["outlier"].value_counts()
        rows.append({"table": name, "units": len(d), "pooled_rate": d.attrs["p0"], "phi": d.attrs["phi"],
                     **{k: int(vc.get(k, 0)) for k in ("low_998", "low_95", "in_control", "high_95", "high_998")}})
    pd.DataFrame(rows).to_csv(T / "funnel_outliers_summary.csv", index=False)
    print("[funnel] hex funnels + funnel-plot outliers -> outputs/tables/funnel_outliers_*.csv")


def _hex_frame(r):
    """Hex-level metrics joined: funnel + population + 311 conditions."""
    cell = "h3_r{}".format(r)
    hf = pd.read_parquet(P / "hex_r{}_funnel.parquet".format(r))
    cond = pd.read_parquet(P / "hex_r{}_311_conditions.parquet".format(r))
    pop = _pop(r)
    d = pop.merge(hf, on=cell, how="outer").merge(cond.drop(columns=["pop"], errors="ignore"), on=cell, how="left")
    ok = d["pop"] >= config.params()["population"]["min_pop_per_hex"]
    d["resident_calls_per_1k"] = (d["n_calls"] / d["pop"] * 1000).where(ok)
    return d


def step_spatial(args):
    from .spatial import hotspot_table

    vars_ = ["eb_rate_call_to_report", "eb_rate_reported_given_confirmed", "eb_rate_confirmed",
             "resident_calls_per_1k", "n_streetlight_per_1k", "n_illegal_dumping_per_1k", "n_blight_per_1k"]
    out = {}
    glob = []
    for r in _res():
        cell = "h3_r{}".format(r)
        d = _hex_frame(r)
        # rates only where the denominator is meaningful
        d.loc[d["n_rep_calls"].fillna(0) < 10, ["eb_rate_call_to_report", "eb_rate_reported_given_confirmed"]] = None
        d.loc[d["n_calls"].fillna(0) < 20, "eb_rate_confirmed"] = None
        g, h = hotspot_table(d, cell, vars_, k=1)
        g["res"] = r
        glob.append(g)
        h.to_parquet(P / "hex_r{}_hotspots.parquet".format(r), index=False)
        h.to_csv(T / "hex_r{}_hotspots.csv".format(r), index=False)
        out[r] = h
    pd.concat(glob).to_csv(T / "spatial_moran_global.csv", index=False)
    # resolution robustness: do res-9 hot/cold spots sit inside res-8 hot/cold spots?
    import h3
    r8, r9 = _res()
    h9, h8 = out[r9].copy(), out[r8].set_index("h3_r{}".format(r8))
    rows = []
    for v in vars_:
        col = "{}_hotspot".format(v)
        if col not in h9 or col not in h8:
            continue
        sig = h9[h9[col].isin(["hot", "cold"])]
        parent = sig["h3_r{}".format(r9)].map(lambda c: h3.cell_to_parent(c, r8))
        same = (h8[col].reindex(parent).to_numpy() == sig[col].to_numpy())
        rows.append({"variable": v, "sig_hexes_r9": len(sig), "sig_hexes_r8": int(h8[col].isin(["hot", "cold"]).sum()),
                     "share_r9_sig_matching_r8_parent": float(same.mean()) if len(sig) else None})
    pd.DataFrame(rows).to_csv(T / "spatial_resolution_agreement.csv", index=False)
    print("[spatial] Moran's I + Gi* at res {} -> outputs/tables/spatial_*.csv, hex_r*_hotspots.csv".format(_res()))


def step_underreport(args):
    from . import underreport as ur

    j = pd.read_parquet(P / "cfs_epr_h3.parquet")
    anchors = ur.shootings(j)
    calls = ur.gunfire_calls(j, anchors)
    grid = ur.choose_window(anchors, calls)
    grid.to_csv(T / "underreport_window_grid.csv", index=False)
    best = grid.iloc[0]
    linked = ur.link_calls(anchors, calls, int(best.ring_k), best.before_min, best.after_min)
    keep = ["item_id", "time_create", "type_text", "disposition", "police_district", "h3_r8", "h3_r9",
            "linked_calls", "placebo_calls", "excess_calls", "year"]
    linked[keep].to_parquet(P / "underreport_shootings_linked.parquet", index=False)
    summ = []
    for r in _res():
        cell = "h3_r{}".format(r)
        hx = ur.hex_underreporting(linked, cell=cell, pop=_pop(r))
        hx.to_csv(T / "underreport_shootings_hex_r{}.csv".format(r), index=False)
        perm = ur.permutation_placebo(linked, cell=cell)
        pf = ur.placebo_flag_rate(linked, cell=cell, pop=_pop(r))
        summ.append({"res": r, **perm, **pf, "citywide_calls_per_shooting": hx.attrs["citywide_calls_per_shooting"],
                     "density_coef_log_pop": hx.attrs.get("density_coef")})
    by_year = linked.groupby("year").agg(shootings=("item_id", "size"), linked=("linked_calls", "mean"),
                                         placebo=("placebo_calls", "mean"))
    by_year.to_csv(T / "underreport_shootings_by_year.csv")
    s = pd.DataFrame(summ)
    s["window"] = "k={} -{}/+{} min".format(int(best.ring_k), int(best.before_min), int(best.after_min))
    s["n_shootings"] = len(anchors)
    s["mean_linked"] = linked["linked_calls"].mean()
    s["mean_placebo"] = linked["placebo_calls"].mean()
    s.to_csv(T / "underreport_placebo.csv", index=False)
    burg = ur.property_underreporting(j, cell="h3_r{}".format(_res()[0]))
    burg.to_csv(T / "underreport_burglary_hex_r{}.csv".format(_res()[0]), index=False)
    print("[underreport] {:,} shootings; {:.2f} linked vs {:.2f} placebo calls each; "
          "permutation p={:.3f} -> outputs/tables/underreport_*.csv".format(
              len(anchors), s.mean_linked.iloc[0], s.mean_placebo.iloc[0], s.p_value.iloc[0]))


def step_models(args):
    from . import models as md

    j = pd.read_parquet(P / "cfs_epr_h3.parquet")
    s = pd.read_parquet(P / "s311_h3.parquet")
    r8, r9 = _res()
    pops = {r: _pop(r) for r in (r8, r9)}
    cond9 = md.hex_311_conditions(s, r9)
    d9 = md.hex_design(j, cond9, pops[r9], r9)
    d9.to_parquet(P / "model_design_hex_r{}.parquet".format(r9), index=False)
    coefs, diag = md.fit_all(d9, r9)
    coefs.to_csv(T / "models_coefficients.csv", index=False)
    diag.to_csv(T / "models_diagnostics.csv", index=False)
    md.spatial_lag_check(d9, r9).to_csv(T / "models_spatial_lag.csv", index=False)
    rc, rd = md.robustness(j, s, pops, res_list=(r9, r8))
    rc.to_csv(T / "models_robustness_coefficients.csv", index=False)
    rd.to_csv(T / "models_robustness_diagnostics.csv", index=False)
    print("[models] NB + quasi-binomial models, residual Moran's I, spatial lag, robustness -> outputs/tables/models_*.csv")


def step_panel(args):
    from .models import lead_lag_panel

    j = pd.read_parquet(P / "cfs_epr_h3.parquet")
    s = pd.read_parquet(P / "s311_h3.parquet")
    coefs, panel = lead_lag_panel(j, s, res=_res()[0])
    coefs.to_csv(T / "models_lead_lag_panel.csv", index=False)
    print("[panel] streetlight lead-lag Poisson FE -> outputs/tables/models_lead_lag_panel.csv")


def step_dedup(args):
    from . import dedup as dd

    s = pd.read_parquet(P / "s311_h3.parquet")
    p = config.params()["dedup"]
    grid = dd.tune_311(s, p["window_hours"], p["ring_k"], keys=p.get("keys", [p["match_on"]]),
                       res_list=p.get("res", [9]), open_opts=(False, True))
    grid.to_csv(T / "dedup_311_rule_grid.csv", index=False)
    b = grid.iloc[0]
    dd.by_reason_performance(s, b.to_dict()).to_csv(T / "dedup_311_by_reason.csv", index=False)
    print("[dedup] 311 best F1={:.3f} ({} res {} k={} {}h open={}; precision={:.2f}, recall={:.2f})".format(
        b.f1, b.key, int(b.res), int(b.ring_k), b.window_hours, b.require_open, b.precision, b.recall))

    j = pd.read_parquet(P / "cfs_epr_h3.parquet")
    cg = dd.evaluate_cfs(j, p.get("cfs_window_min", [15, 30, 60, 120]), p.get("cfs_ring_k", [0, 1]))
    cg.to_csv(T / "dedup_cfs_rule_grid.csv", index=False)
    cb = cg.iloc[0]
    cl = dd.cfs_clusters(j, cb.window_min, int(cb.ring_k), key=cb.key)
    sizes = cl.drop_duplicates("cluster_id")["cluster_size"].value_counts().sort_index()
    sizes.rename("clusters").to_csv(T / "dedup_cfs_cluster_sizes.csv")
    sample = dd.hand_check_sample(cl, n=100)
    review = T / "dedup_cfs_hand_check_sample.csv"
    started = False
    if review.exists():   # keep reviewers' answers if they already started filling it in
        old = pd.read_csv(review, dtype=str, keep_default_na=False)
        started = old.get("reviewer_same_incident", pd.Series(dtype=str)).str.len().gt(0).any()
    if started:
        print("[dedup] hand-check sheet already has reviewer input - not overwriting")
        sample = old
    else:
        sample.to_csv(review, index=False)
    dd.hand_check_summary(sample).to_csv(T / "dedup_cfs_hand_check_summary.csv", index=False)
    print("[dedup] CFS best F1={:.3f} ({} k={} {} min) vs CAD DUP; 100-cluster hand-check sheet written".format(
        cb.f1, cb.key, int(cb.ring_k), int(cb.window_min)))


def step_scorecards(args):
    from .scorecards import build_scorecards, render_scorecards

    j = pd.read_parquet(P / "cfs_epr_h3.parquet")
    s = pd.read_parquet(P / "s311_h3.parquet")
    r8, r9 = _res()
    flags = _flags_r8(j)
    linked = pd.read_parquet(P / "underreport_shootings_linked.parquet")
    burg = pd.read_csv(T / "underreport_burglary_hex_r{}.csv".format(r8))
    hs9 = pd.read_parquet(P / "hex_r{}_hotspots.parquet".format(r9))
    sc = build_scorecards(j, s, _pop(r9), _lookup(r9), hexflags8=flags, linked=linked, burg=burg, hotspots9=hs9)
    sc["table"].to_csv(T / "district_scorecards.csv")
    out = config.OUTPUTS / "scorecards"
    render_scorecards(sc, out)
    print("[scorecards] {} district pages -> outputs/scorecards/index.html".format(len(sc["cards"])))


def _flags_r8(j):
    """Res-8 hexes with an under-reporting flag (gunfire and/or burglary), with district and reason."""
    r8 = _res()[0]
    cell = "h3_r{}".format(r8)
    gun = pd.read_csv(T / "underreport_shootings_hex_r{}.csv".format(r8))
    burg = pd.read_csv(T / "underreport_burglary_hex_r{}.csv".format(r8))
    gun_hit = gun["flag_low_response"] | gun.get("watch_low_response", False)
    g = set(gun.loc[gun_hit, cell])
    b = set(burg.loc[burg["flag_low_resident_reporting"], cell])
    lk = _lookup(r8).set_index(cell)["police_district"]
    city = gun["linked_calls"].sum() / gun["n_shootings"].sum()
    rows = []
    for h in sorted(g | b):
        why = []
        if h in g:
            r = gun.set_index(cell).loc[h]
            tier = "significant after FDR" if r.flag_low_response else \
                "watch list: p={:.3f}, not significant after multiple-testing correction".format(r.p_low)
            why.append("{:.0f} shootings drew {:.2f} resident gunfire calls each vs {:.2f} citywide ({})".format(
                r.n_shootings, r.calls_per_shooting, city, tier))
        if h in b:
            r = burg.set_index(cell).loc[h]
            why.append("only {:.0%} of {:.0f} burglary reports began with a resident call "
                       "(bottom 10% of areas)".format(1 - r.share_officer_initiated, r.n_reports))
        rows.append({cell: h, "police_district": lk.get(h), "why": "; ".join(why),
                     "kind": "flag_both" if h in g and h in b else ("flag_gun" if h in g else "flag_burg")})
    return pd.DataFrame(rows, columns=[cell, "police_district", "why", "kind"])


STEPS = {
    "fetch": step_fetch, "dictionary": step_dictionary, "clean": step_clean, "join": step_join,
    "qa": step_qa, "h3": step_h3, "calendar": step_calendar, "tables": step_tables,
    "population": step_population, "conditions": step_conditions, "funnel": step_funnel,
    "temporal": step_temporal, "spatial": step_spatial, "underreport": step_underreport,
    "models": step_models, "panel": step_panel, "dedup": step_dedup, "scorecards": step_scorecards,
    "map": step_map,
}
ALL_AFTER_FETCH = ["dictionary", "clean", "join", "qa", "h3", "calendar", "tables", "population",
                   "conditions", "funnel", "temporal", "spatial", "underreport", "models", "panel",
                   "dedup", "scorecards", "map"]


def main(argv=None):
    ap = argparse.ArgumentParser(prog="nola.pipeline", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=[*STEPS, "all"])
    ap.add_argument("--sample", nargs="?", const=20000, type=int, default=None,
                    help="fetch: cap rows per table; map: use synthetic data")
    ap.add_argument("--years", nargs="*", type=int, default=None)
    ap.add_argument("--sources", nargs="*", default=None,
                    choices=["calls_for_service", "epr", "service_311"])
    args = ap.parse_args(argv)
    config.ensure_dirs()
    for s in (ALL_AFTER_FETCH if args.step == "all" else [args.step]):
        STEPS[s](args)


if __name__ == "__main__":
    main()
