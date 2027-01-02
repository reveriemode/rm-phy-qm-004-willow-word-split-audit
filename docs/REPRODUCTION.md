# Reproduction Guide (`RM-PHY-QM-004`)

Study identifier: **RM-PHY-QM-004**, *Unseen-Word Decoding on Google's Willow Archive: Early Syndrome Shifts and Bounded Fitted-Model Score Changes*.
Reproduction status: **FROZEN**. This guide covers the archived Willow audit, not a new hardware run or retrospective preregistration.

---

## 1. Scope and Provenance

This study audits 364 official Google Willow memory-decay runs (18.2M shots) plus 28 single-cycle ($R=1$) calibrators from the 420 configurations in Zenodo record 13273331. Six $R=13$ pilot runs (300k shots) were retired before the main benchmark, and the remaining 22 $R=13$ runs are outside that benchmark.

The study separates three evaluation questions for the tested decoders: unseen-word Leave-One-Pair-Out (`LOPO`), time-matched Leave-Straddle-Out (`LSO`), and same-shot refitting (`S0`). It does not rule out all forms of classical train/test leakage, does not test AlphaQubit- or GSMD-scale decoders, and does not test past-only multi-shot conditioning.

Pre-benchmark protocols and SHA-256 digests were recorded locally in `configs/main_study.json` (and internal logs before benchmark execution, including a post-pilot refreeze). These records are local hashes, not a public preregistration or independent third-party timestamp. Post-audit upgrades (Rao-Wu resampling, complement-invariant variance attribution, weight-matched readout contrasts, and round-1 `S_rand` checks) are marked exploratory in Appendix C of `paper/main.tex`.

All code in this repository is MIT licensed (`LICENSE`). The Willow dataset is upstream property under Google Quantum AI's CC-BY-4.0 license and is not redistributed here: Google Quantum AI and Collaborators, "Data for quantum error correction below the surface code threshold," Zenodo record 13273331 (`DOI 10.5281/zenodo.13273331`).

---

## 2. Configuration Inventory

- **Tier A (DEM splits, 196 runs, 9.8M shots):** All 14 patches (nine $d=3$, four $d=5$, one $d=7$) across both bases (`X`, `Z`) at 7 of 13 benchmark durations ($R \in \{10, 30, 50, 90, 130, 190, 250\}$), covering five fitted moment-based DEM modes (`A1-Pair-Mix`, exploratory `A1-Pair-WB`, `A2-Pair-Avg`, `A1-Hyp`, `A2-Hyp`) plus inner-8 block-local 2.5k pairwise fits.
- **RQ3 single-shot DEM conditioning (112 mapped runs):** Reuses the exact 112 Tier A files at $R \in \{10, 30, 50, 90\}$ (72 at $d=3$, 32 at $d=5$, 8 at $d=7$). The 84 Tier A runs at $R \ge 130$ were not run for RQ3. Each file shares one `rung0_word_blind_avg` baseline across raw-check (`R1`) and stabilizer-frame (`R2`) arms. Both arms use within-pair unlabeled summaries across opposite halves of the held-out pair (transductive within the held-out pair, not past-only multi-shot windows).
- **Tier B/C (compact neural and post-decoders, 48 runs, 2.4M shots):** Six patches (three $d=3$, two $d=5$, one $d=7$) at $R \in \{10, 30, 50, 90\}$, plus 24 `Co-GRU` RQ3 runs (one patch per distance, 8 runs per distance), 12 multi-round `B2` runs (filtering 12,500 reused $d=3/Z$ shots), and 12 standalone `B0` runs at $d=3$. Note that $d=7$ has only one physical patch throughout the archive.

---

## 3. Environment Setup and Fast Verification (`< 15s`)

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/). Core dependencies are declared in `pyproject.toml` (`numpy`, `scipy`, `scikit-learn`, `torch`, `stim`, `pymatching`, `matplotlib`, with `pytest` and `ruff` under `--extra dev`). Building the PDF requires [Tectonic](https://tectonic-typesetting.github.io/).

```bash
uv sync --extra dev
uv run ruff check src scripts tests
uv run pytest -v -rs
uv run python scripts/07_verify_paper_tables.py
```

- `07_verify_paper_tables.py` executes `899` automated assertions (`263` manuscript table, prose, reference-order, and hygiene checks against locked JSONs plus `636` saved-row provenance checks via `08_verify_audit_provenance.py`). You can also run `uv run python scripts/08_verify_audit_provenance.py` directly.
- With the Willow archive present at `data/google_105Q_surface_code_d3_d5_d7.zip`, `pytest -v -rs` executes all `8/8` tests with `0` skips, including the two archive-dependent tests:
  - `tests/test_core.py::test_circuit_physics_3class_and_asymmetric_twin_algebra`
  - `tests/test_no_logical_leak.py::test_bit_for_bit_complement_invariance_and_zero_logical_leak`
- Without the 5.7 GB archive on disk (for example in CI), `6` unit and provenance tests pass and the `2` archive-dependent tests report `2 skipped`. Skipped tests never count as archive validation.

---

## 4. Source Archive and Full Experiment Pipeline

Download Google Quantum AI's archive `google_105Q_surface_code_d3_d5_d7.zip` (`5,716,907,033` bytes, CC-BY-4.0) from [Zenodo record 13273331](https://zenodo.org/records/13273331) into `data/google_105Q_surface_code_d3_d5_d7.zip`. Do not substitute older Sycamore archives. The pipeline streams `.b8` files directly from the `.zip` without unpacking (`< 2.4 GB` RSS).

```bash
md5sum data/google_105Q_surface_code_d3_d5_d7.zip
# Expected: 21fa6ad35b395d838ebcdbc92e364a12
```

All historical benchmark stages ran on one local 16-thread Linux workstation (AMD Ryzen 7 9700X, 62 GB RAM) with `$0.00` cloud spend:

| Stage | Command | Output | Historical Time |
| :--- | :--- | :--- | :--- |
| Archive sanity | `uv run python scripts/00_sanity.py` | `results/kill_test/sanity_k0_manifest.json` | `~12s` |
| Power simulation | `uv run python scripts/00_power_sim.py` | `results/kill_test/preflight_power_audit.json` | `~15s` |
| Pilot (`R=13`, retired) | `uv run python scripts/01_kill_test.py --config configs/kill_test.json --workers 3` | `results/kill_test/kill_test_results.json` | `29.25 min` |
| Main study (Stages 1 to 3d) | `uv run python scripts/02_run_main.py --config configs/main_study.json --workers 6` | `results/main/stage*.json` | `~8.9h` total |
| Primary aggregation | `uv run python scripts/03_analyze.py --config configs/main_study.json` | `results/main/analysis_summary.json` | `14.0s` |
| Exploratory supplements | `uv run python scripts/03b_audit_supplements.py` | `results/main/audit_supplements.json` | `~82s` |
| Vector figures | `uv run python scripts/04_make_figures.py` | `paper/figures/*.pdf`, `assets/*.svg` | `~3s` |
| Table and provenance checks | `uv run python scripts/07_verify_paper_tables.py` | `899/899` console assertions | `< 2s` |

---

## 5. Rebuilding the Manuscript PDF

```bash
cd paper
tectonic -X compile main.tex --keep-logs --keep-intermediates
```

Check `paper/main.log` for zero TeX warnings (no undefined references, citations, or overfull boxes) and visually inspect the rendered pages to confirm the main body stays within 9 pages.

---

## 6. Claim Boundaries

- **RQ1 (early syndrome shifts):** Early static-check slopes are positive across all 14 patches (`+1.409`, `+1.080`, `+1.072` pp), while alternating controls sit near zero. The `67.6%` to `89.6%` early-static word share and readout/reset split are model-dependent attributions under complement-invariant readout and adjacent-block assumptions. Shared-qubit `R=1` calibration correlation is inconclusive (`r = 0.210, p = 0.22`), so this archive alone does not identify a single physical cause.
- **RQ2 (split estimands):** Primary Tier A pooled LOPO vs. Even/Odd shifts stay within `0.25%` (95% CIs up to `0.49%`), and primary cell-averaged per-cycle shifts stay within `0.35%` (`0.42%` including exploratory within-block, 95% CIs up to `0.82%`). Keep pooled LER separate from per-cycle Binomial MLE, preserve the inconclusive two-run `R=10, d=7` `A1-Pair-Mix` exception (`+1.49%` vs. Even/Odd, `+0.69%` vs. `LSO`), and note that five of nine primary neural cells are flip-limited so equivalence could hardly have failed.
- **RQ3 (single-shot conditioning):** Pairwise DEM conditioning gains are at most `0.08%` (95% CIs up to `0.24%`), while 250-shot per-ancilla word-bit classification reaches `73.2%` to `84.7%` (50% chance). Testing whether past-only multi-shot windows help stronger decoders requires a separate pre-specified follow-up study.
