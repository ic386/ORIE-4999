# NOLA Calls Mapped

ORIE 4999 · New Orleans calls for service → confirmed incidents → filed police reports, mapped on H3 hexagons and explained with 311 neighborhood conditions.

- Research question and methods: [`docs/research_question.md`](docs/research_question.md)
- **Findings and limitations:** [`docs/findings.md`](docs/findings.md)
- Data lineage and every cleaning decision: [`docs/data_lineage.md`](docs/data_lineage.md)

## Quick start

```bash
cd ~/Desktop/nola-calls-mapped
cp setup/Makefile.txt Makefile   # once; the Makefile lives in setup/
make setup             # .venv + dependencies + editable install; creates .env
# add your SOCRATA_APP_TOKEN to .env (free, raises rate limits)
make fetch             # full pull: 15 tables, ~5.3M rows (run sources in parallel to speed it up, see below)
make all               # every step after fetch, about 20 minutes
make test              # 33 tests on synthetic data, no network needed
```

- **Without Make:** `python -m nola.pipeline <step>`. Steps are listed in `python -m nola.pipeline -h`.
- **Frontend without data:** `python -m nola.pipeline map --sample` writes `outputs/maps/map_v2_sample.html` and `map_v2_public_sample.html` from synthetic data in a few seconds. Use these to work on the map; the real maps need the full pipeline.
- **Map v2 features:** find a block by name, click a hex for its funnel vs. citywide, district filter zooms to the district, and the URL keeps the current view (`#layer=…&d=7&hex=…`) so a link reopens it. Scorecards link to the map and back. Share only `map_v2_public.html` outside the team until District 7 has reviewed the watch list.
- **Dev pull:** `make sample` caps each table at 20k rows. The sample is fine for building UI, but the funnel numbers are meaningless on it because the CFS and EPR samples barely overlap.
- **Faster fetch:** `python -m nola.pipeline fetch --sources epr`, `--sources service_311`, and `--sources calls_for_service --years 2019 2020` and so on can run in separate terminals.
- **Population:** the Census API now requires a key. Without `CENSUS_API_KEY` in `.env`, the population step downloads the ACS 2022 5-year block-group file from Census TIGER/Line instead (no key needed).
- **VS Code:** **Run and Debug → "Pipeline: pick a step"** runs any single step. `notebooks/*.py` are `# %%` cell files.

## Pipeline

```
fetch → dictionary → clean → join → qa → h3 → calendar → tables → population → conditions
      → funnel → temporal → spatial → underreport → models → panel → dedup → scorecards → map
```

| Step | What it does | Main outputs (`outputs/`) |
|---|---|---|
| `clean` | CFS / EPR / 311 cleaning, every drop logged | `tables/cleaning_log.csv` |
| `join` | CFS–EPR join on item number, call-type crosswalk, funnel stages, EPR coverage by month | `tables/match_*.csv`, `tables/qa_epr_coverage_by_month.csv` |
| `qa` | code stability by year, crosswalk review, completeness | `tables/qa_*.csv` |
| `h3` | res 8 / 9 cells, hex → NOPD district/zone lookup, resolution sensitivity | `tables/hex_r*_to_nopd_district_zone.csv` |
| `tables` | hex × category × funnel stage; district/zone/subzone breakdowns | `data/processed/funnel_hex_*`, `tables/funnel_by_*.csv` |
| `population` | ACS block groups clipped to land → hexes | `tables/hex_r*_per_capita.csv` |
| `conditions` | 311 streetlight / dumping / blight per hex | `tables/hex_r*_311_conditions.csv` |
| `funnel` | hex funnels, funnel-plot outliers | `tables/funnel_outliers_*.csv`, `figures/funnel_plot_*.png` |
| `temporal` | hour × weekday heatmaps, holiday lift, seasonality | `figures/heatmap_*.png`, `tables/holiday_lift_*.csv` |
| `spatial` | Moran's I and Getis-Ord Gi* on H3 rings; res 8 vs 9 agreement | `tables/spatial_*.csv`, `tables/hex_r*_hotspots.csv` |
| `underreport` | shootings vs nearby gunfire calls, placebo windows, permutation test; burglary | `tables/underreport_*.csv` |
| `models` | NB and quasi-binomial models on 311 conditions; residual Moran's I; spatial lag; robustness | `tables/models_*.csv` |
| `panel` | lead–lag panel: streetlight outages → nighttime crime calls | `tables/models_lead_lag_panel.csv` |
| `dedup` | 311 rule tuned on city duplicate labels; CFS rule vs CAD `DUP`; 100-cluster hand-check sheet | `tables/dedup_*.csv` |
| `scorecards` | one HTML page per NOPD district plus an index | `scorecards/index.html` |
| `map` | Map v1 (density) and Map v2 (funnel layers, 311 overlay, flags, hotspots). Map v2 is written twice: internal (with the under-reporting watch list) and public (without it) | `maps/map_v1.html`, `maps/map_v2.html`, `maps/map_v2_public.html` |

## Data (never committed)

All data is pulled from the city's Socrata API into `data/`, which is git-ignored along with every `.csv`/`.parquet`. Dataset IDs live in [`config/datasets.yaml`](config/datasets.yaml).

| Source | Tables | Join / key facts |
|---|---|---|
| Calls for Service (OPCD/NOPD) | one per year, 2019–2025 (2.68M rows) | `nopd_item` = `A0000124`; point (some 0,0) + State Plane `mapx/mapy` (EPSG:3452). Two CAD vocabularies, crosswalked. |
| Electronic Police Reports | one per year, 2019–2025 (1.54M rows → 396K items) | `item_number` = `A-00001-24` → `A0000124`. 2023–24 tables are mostly exact duplicate rows. 2025 covers about late April to early November only. |
| 311 OPCD Calls | `2jgv-pqrq` (1.05M rows) | ~41K labelled duplicates; created dates reliable from 2019-01-03; ~41K 0,0 rows dropped |
| ACS 2022 5-yr block groups, TIGER area water | Census TIGER/Line (`data/external/`) | population denominators, clipped to land |

## Layout

```
config/            datasets.yaml · params.yaml · events.yaml · funnel.yaml · call_type_crosswalk.csv
src/nola/
  socrata.py       paginated API pulls → data/raw/*.parquet (+ metadata JSON = data dictionaries)
  dictionary.py    data-dictionary review, schema drift, code stability by year
  clean.py         CFS / EPR / 311 cleaning + cleaning log
  join.py          CFS–EPR join, match-rate checks, EPR coverage by month
  h3utils.py       H3 indexing, hex ↔ NOPD lookup, resolution sensitivity
  events.py        holiday/event calendar (Mardi Gras = Easter − 47, parade offsets, confounders)
  funnel.py        stages, crosswalk, empirical-Bayes rates, analysis tables, funnel plots
  population.py    ACS block groups → land → hexes (areal weighting), per-capita rates
  temporal.py      heatmaps, holiday lift (ratio + NB regression), MSTL seasonality
  spatial.py       H3 weights, Moran's I, Gi* (FDR), spatial lag model
  underreport.py   shootings ↔ gunfire calls, placebo windows, permutation test, burglary
  models.py        311 condition densities, NB / quasi-binomial models, robustness, lead–lag panel
  dedup.py         spatiotemporal duplicate rule (311 and CFS), clusters, hand-check sheet
  scorecards.py    per-district HTML scorecards
  maps.py          Map v1 and Map v2 (deck.gl H3, standalone HTML)
  pipeline.py      CLI that chains the steps
notebooks/         01 dictionary review · 02 feasibility checks · 03 temporal EDA
tests/             synthetic-data unit tests + end-to-end smoke test
```
