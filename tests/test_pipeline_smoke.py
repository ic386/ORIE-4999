"""End-to-end run on synthetic raw files (no network): clean -> join -> qa -> h3 -> calendar
-> tables -> temporal -> map -> dedup. Population is skipped (needs Census downloads)."""

import json

import pandas as pd

from conftest import fake_311, fake_cfs, fake_epr
from nola import config, pipeline, socrata


def test_pipeline_end_to_end(tmp_path, monkeypatch):
    dirs = {name: tmp_path / name for name in
            ("RAW", "METADATA", "INTERIM", "PROCESSED", "EXTERNAL", "FIGURES", "TABLES", "MAPS")}
    for name, d in dirs.items():
        monkeypatch.setattr(config, name, d)
    monkeypatch.setattr(config, "ALL_DIRS", list(dirs.values()))
    monkeypatch.setattr(config, "OUTPUTS", tmp_path)
    monkeypatch.setattr(pipeline, "P", dirs["PROCESSED"])
    monkeypatch.setattr(pipeline, "I", dirs["INTERIM"])
    monkeypatch.setattr(pipeline, "T", dirs["TABLES"])
    monkeypatch.setattr(config, "years", lambda: [2023, 2024])
    config.ensure_dirs()

    frames = []
    for i, y in enumerate((2023, 2024)):
        cfs = fake_cfs(2500, year=y, seed=i)
        frames.append(cfs)
        socrata._tidy(cfs).to_parquet(dirs["RAW"] / "calls_for_service_{}.parquet".format(y))
        fake_epr(cfs, seed=i).to_parquet(dirs["RAW"] / "epr_{}.parquet".format(y))
    fake_311(5000).to_parquet(dirs["RAW"] / "service_311_all.parquet")
    (dirs["METADATA"] / "qf6q-pp4b.json").write_text(json.dumps(
        {"id": "qf6q-pp4b", "name": "Calls for Service 2019",
         "columns": [{"fieldName": "nopd_item", "name": "NOPD_Item", "dataTypeName": "text"}]}))

    # Population needs Census downloads -> fake a flat 400 residents per hex
    from nola import population

    def fake_pops(resolutions=(8, 9)):
        j = pd.read_parquet(dirs["PROCESSED"] / "cfs_epr_h3.parquet")
        return {r: pd.DataFrame({"h3_r{}".format(r): j["h3_r{}".format(r)].dropna().unique()}).assign(pop=400.0)
                for r in resolutions}

    monkeypatch.setattr(population, "build_hex_population", fake_pops)
    for step in ["dictionary", "clean", "join", "qa", "h3", "calendar", "tables", "population", "conditions",
                 "funnel", "temporal", "spatial", "underreport", "models", "panel", "dedup", "scorecards"]:
        pipeline.main([step])
    pipeline.main(["map", "--sample"])
    pipeline.main(["map"])

    T = dirs["TABLES"]
    assert (T / "match_cfs_overall.csv").exists()
    assert (T / "qa_call_type_crosswalk_review.csv").exists()
    assert (T / "holiday_lift_regression_irr.csv").exists()
    assert (T / "dedup_311_rule_grid.csv").exists()
    assert (dirs["FIGURES"] / "heatmap_all.png").exists()
    long = pd.read_parquet(dirs["PROCESSED"] / "funnel_hex_r9_category_stage_long.parquet")
    assert set(long["stage"]) == {"1_call", "2_confirmed_incident", "3_filed_report"}
    html = (dirs["MAPS"] / "map_v1.html").read_text()
    assert "/*__DATA__*/null" not in html and '"hexes"' in html
    html2 = (dirs["MAPS"] / "map_v2.html").read_text()
    assert '"layers"' in html2 and '"district_outlines"' in html2
    pub = (dirs["MAPS"] / "map_v2_public.html").read_text()
    assert '"public":true' in pub and '"underreport"' not in pub.split("const DATA")[1].split("\n")[0]
    assert (dirs["MAPS"] / "map_v2_sample.html").exists() and (dirs["MAPS"] / "map_v2_public_sample.html").exists()
    assert "../maps/map_v2.html" in (tmp_path / "scorecards" / "index.html").read_text()
    assert (T / "cleaning_log.csv").exists()
    assert (T / "models_coefficients.csv").exists()
    assert (T / "underreport_placebo.csv").exists()
    assert (T / "dedup_cfs_hand_check_sample.csv").exists()
    assert (tmp_path / "scorecards" / "index.html").exists()
