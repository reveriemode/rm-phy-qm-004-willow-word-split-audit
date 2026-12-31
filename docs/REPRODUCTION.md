# Reproduction Guide

Complete deterministic pipeline for `RM-PHY-QM-004`. Every reported table cell and inline figure is verified programmatically against the locked JSON files in `results/`.

---

## 1. Environment Setup & Fast Verification (`< 10s`)

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/).

```bash
uv sync --extra dev
uv run pytest -v
uv run ruff check src scripts tests
uv run python scripts/07_verify_paper_tables.py
```

- `pytest` runs `6` unit tests checking `.b8` bit-unpacking roundtrips, matched-budget leak-free split construction, exact Binomial MLE and Holm/Webb inference, orthogonal jump-variance algebra, 3-class XZZX circuit enumeration, and bit-for-bit complement invariance with zero terminal-data leakage.
- `07_verify_paper_tables.py` executes `263` strict `Decimal(..., ROUND_HALF_UP)` assertions linking `paper/main.tex` Tables 1 to 7, Abstract, Results, Discussion, and Appendices A to C directly to `results/`, plus monotonic reference-order and hygiene checks.

---

## 2. Downloading the Public Google Willow Archive

Download Google Quantum AI's public dataset (`google_105Q_surface_code_d3_d5_d7.zip`, `5,716,907,033` bytes, CC-BY-4.0) from [Zenodo record 13273331](https://zenodo.org/records/13273331) into `data/google_105Q_surface_code_d3_d5_d7.zip`. The pipeline streams files directly from the `.zip` archive without unpacking (`< 2.4 GB` RSS).

```bash
md5sum data/google_105Q_surface_code_d3_d5_d7.zip
# Expected: 21fa6ad35b395d838ebcdbc92e364a12
```

---

## 3. Full Experiment Pipeline (`scripts/00` to `07`)

All stages ran locally on one 16-thread CPU (AMD Ryzen 7 9700X, 62 GB RAM) with `$0.00` cloud spend.

| Script | Scope | Reference Logged Time |
| :--- | :--- | :--- |
| `00_sanity.py` | Verifies archive MD5, `420/420` 10-block complement layout, 3-class check counts, Stim `m2d` parity, and 2-boundary gap parity | `~12s` |
| `00_power_sim.py` | Synthetic twin estimator validation and TOST power calibration | `~15s` |
| `01_kill_test.py` | Retired `R = 13` calibration pilot (`6` configs, `300k` shots, `configs/kill_test.json`) | `29.25 min` |
| `02_run_main.py` | Full benchmark: Stage 1 (`364` + `28` `R=1`, `74.3s`), Stage 2 (`196` DEM configs, `241.5 min`), Stage 3a (`48` neural/Tier C, `164.5 min`), Stage 3b (`B2` multi-round, `32.2 min`), Stage 3c (`B0` standalone, `36.1 min`), Stage 3d (`24` RQ3 `Co-GRU`, `59.5 min`) | `~8.9h` total CPU |
| `03_analyze.py` | Aggregates locked Stage 1 to 3 JSONs into `results/main/analysis_summary.json` | `14.0s` |
| `03b_audit_supplements.py` | Computes exploratory Property-2 variance split, weight-4 matched `S/A`, Rao-Wu CIs, single-seed variance propagation, paired per-cycle $\Delta\varepsilon_{\mathrm{MLE}}$ CIs, unconstrained Binomial MLE, and exploratory round-1 `S_rand` diagnostics -> `results/main/audit_supplements.json` | `~82s` |
| `04_make_figures.py` | Generates all `5` native `5.5 in` PDFs (`paper/figures/`) and SVG/JSON assets (`assets/`) | `~3s` |
| `07_verify_paper_tables.py` | Verifies all `263` numeric, monotonic-order, and hygiene assertions in `paper/main.tex` | `< 1s` |

```bash
uv run python scripts/00_sanity.py
uv run python scripts/01_kill_test.py --config configs/kill_test.json --workers 3
uv run python scripts/02_run_main.py --config configs/main_study.json --workers 6
uv run python scripts/03_analyze.py --config configs/main_study.json
uv run python scripts/03b_audit_supplements.py
```

---

## 4. Rebuilding Figures and the LaTeX Manuscript

```bash
# Regenerate all 5 native 5.5-in vector PDF figures and README SVGs
uv run python scripts/04_make_figures.py --config configs/main_study.json

# Compile paper/main.pdf (requires tectonic, 0 warnings, 14 pages / 8.95-page body)
cd paper && tectonic main.tex
```
