<p align="center">
  <img src="assets/poster-1600x900.png" alt="Reverie Mode RM-PHY-QM-004: Unseen-Word Decoding on Google's Willow Archive" width="100%" />
</p>

<p align="center">
  <strong>Reverie Mode &middot; Tier 2: Open Tool &amp; Benchmark &middot; <code>RM-PHY-QM-004</code></strong><br />
  <a href="https://reveriemode.org/research/quantum/004-willow-word-split-audit"><strong>Research Page</strong></a> &middot;
  <a href="https://reveriemode.org/research/quantum/004-willow-word-split-audit/course"><strong>Interactive Course</strong></a> &middot;
  <a href="paper/main.pdf"><strong>Paper (PDF)</strong></a> &middot;
  <a href="docs/ARCHITECTURE.md"><strong>Code Docs</strong></a> &middot;
  <a href="docs/REPRODUCTION.md"><strong>Reproduction</strong></a> &middot;
  <a href="#citation"><strong>BibTeX</strong></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Release%20Tier-Tier%202%3A%20Open%20Tool%20%26%20Benchmark-6E1423.svg" alt="Tier 2: Open Tool and Benchmark" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-1C1113.svg" alt="License: MIT" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-1C1113.svg" alt="Python 3.10+" /></a>
  <a href="https://reveriemode.org"><img src="https://img.shields.io/badge/Reverie%20Mode-reveriemode.org-100306.svg" alt="Reverie Mode" /></a>
</p>

---

## Overview

> **Verification & Scope (`Tier 2: Open Tool & Benchmark`)**
> - **Verified in this repository:** Reusable Willow preparation-word split builder (`S0..S5 LOPO` and time-matched `LSO`), per-run and per-pair saved metrics across `364` runs (`196` fitted-DEM runs, `48` compact neural runs), `8` unit tests, and `899` table-to-JSON assertions (`uv run pytest -v -rs && uv run python scripts/07_verify_paper_tables.py`).
> - **Not peer-reviewed or externally replicated:** Released as a Reverie Mode Tier 2 benchmark and offline audit suite on Google's public Zenodo `13273331` archive.
> - **Where this stops holding:** All `364` runs sit on `14` physical patches (`9` `d=3`, `4` `d=5`, `1` `d=7`) of **one Willow chip**; `7` of `126` `d=3` fitted-DEM runs repeat a preparation pair by chance across durations; `5` of `9` compact neural cells are constrained by matching-anchor flip ceilings (`12/48` neural runs have `3` seeds, `36/48` have `1`); short-depth `R = 10, d = 7` is inconclusive; and `AlphaQubit`, `GSMD`, likelihood DEMs, and past-only multi-shot decoders are untested.

Every memory run in Google's public 105-qubit Willow surface-code archive (Zenodo 13273331, 420 runs, 21M shots across 14 patches on one chip) stores 50,000 shots as ten contiguous 5,000-shot blocks initialized in five starting data-qubit bitstrings (preparation words) and their bitwise complements $(w_k, \bar{w}_k)$. Crossing a word-pair boundary switches the prepared check-qubit bitstring and advances clock time together, yet recent noise-estimation and decoder studies fit full files or use even/odd and random splits without testing unseen words.

**Short answer: unseen starting bit patterns shift early sensor readings, yet the five standard error models we tested barely budge.** Across all `364` official benchmark runs (`18.2M` shots across `14` patches on one Willow chip), switching the starting bitstring changes early-round static sensor firing (`+1.409 pp` at `d = 3`), whereas slow hardware drift and block-boundary shifts dominate full runs. When testing on held-out pattern pairs (`LOPO`) instead of interleaved `Even/Odd` shots across five moment-based detector error models (`196` runs, `9.8M` shots), overall error rates shift by at most `0.25%` pooled (`95%` CIs up to `0.49%`) and `0.35%` per cycle across the four primary modes (`12` of `12` equivalence checks passed, with one inconclusive two-run short-depth exception at `R = 10, d = 7`). Five of nine small neural tests stayed too close to their matching baseline to move much, and large neural decoders such as `AlphaQubit` and `GSMD` were not tested.

> **New to surface-code memory logs?** Read the visual overview and self-contained 8-lesson interactive course on [reveriemode.org/research/quantum/004-willow-word-split-audit](https://reveriemode.org/research/quantum/004-willow-word-split-audit).

---

## Key Findings

1. **Early word shifts vs. full-run hardware drift.** Switching the preparation word lifts early-round (`t in [1, 10]`) static commuting check rates by +1.409, +1.080, and +1.072 percentage points across d = 3, 5, 7 (24 of 24 role-switching qubits positive denominator-weighted, 23 of 24 unweighted), while alternating checks stay near zero (+0.035, +0.013, -0.008 pp). That contrast halves every 8.4 to 12.1 cycles. Within a first-order readout/reset response model, weight-4 matched contrasts are readout-like while shared-qubit `R = 1` calibration correlation stays inconclusive (`r = 0.210, p = 0.22`), so binary logs alone do not isolate one physical cause. Under an exploratory complement-invariant decomposition, word switching accounts for 89.6%, 75.8%, and 67.6% of systematic variance inside the early-static slice (1.92% to 2.88% of bulk detectors), while over full bulk runs (`t in [2, R-1]`, all checks) non-word drift and boundary shifts account for 81.1% to nearly all variance (112.8% point estimate at d = 7).
2. **Global split equivalence on five tested moment-based DEMs.** Across 196 runs (9.8M shots, 7 of 13 benchmark durations), Even/Odd and unseen-word LOPO point estimates agree within 0.25% pooled (0.35% per cycle on the four primary modes under `F_0 <= 1` clamping, 0.42% including exploratory within-block, 95% CIs up to 0.49% pooled and 0.82% per cycle), and full-file in-sample DEM fits stay within 0.55% of Even/Odd. All 12 pre-specified DEM cells pass Rao-Wu Holm equivalence tests (all 21 primary cells pass when combining the 12 DEM and 9 neural cells, `p = 0.0021`), while short-depth `R = 10, d = 7` remains inconclusive (+1.49% on `A1-Pair-Mix` vs. Even/Odd, +0.69% vs. LSO, 3 of 5 `t_8` CIs crossing +/-2.5%).
3. **Compact neural bounds and open large-decoder scope.** Across 48 neural runs (2.4M shots), compact anchored `B-Guided` Co-GRU (trailing shipped `Corr-SI1000` by 4.3% to 5.5% per cycle) and Tier-C post-decoders stay within 0.6% in point estimates (95% CIs to -0.87%, `C2-MLP` inflates +15.54% log-ratio in-sample at d = 3), though in 5 of 9 primary cells too few predictions change vs. `MWPM-2p` for equivalence to be informative. Likelihood-based DEMs, sub-matching large neural decoders (AlphaQubit, GSMD), and past-only multi-shot decoders remain untested here.
4. **Bounded single-shot word conditioning and open multi-shot detectability.** Reusing the 112 Tier-A files at `R in {10, 30, 50, 90}` (none at `R >= 130`), single-shot out-of-pair conditioning with within-pair summaries lowers one pairwise DEM's error by at most 0.08% against the word-blind baseline (95% CIs up to 0.24%, up to 0.17% vs. a post-stratified baseline), while adding those channels to 24 `Co-GRU` runs worsens error (+0.02% to +0.38%). Per-ancilla word-bit classification still reaches 73.2% to 84.7% over 250-shot windows (50% chance), keeping past-only multi-shot decoding open. Exploratory checks also isolate a round-1 non-commuting `S_rand` jump (29.4x, 68.1x, 44.0x, e.g., check `(5,11)` in d = 7/Z toggling 79.87% vs. 20.69%) verified directly in Google's shipped `detection_events.b8`.

---

## Results at a Glance

<p align="center">
  <img src="assets/fig2_split_leakage_audit.svg" alt="Rao-Wu split-leakage forest plot across all decoder tiers and d=7 split ladder" width="96%" />
</p>

Selected headline metrics across distances d = 3, 5, 7. Full Tables 1 to 7 appear in [`paper/main.pdf`](paper/main.pdf) and [`results/`](results/).

| Metric / Decoder | d = 3 | d = 5 | d = 7 | Scope |
| :--- | ---: | ---: | ---: | :--- |
| Static early contrast (t = 1..10) | +1.409 pp | +1.080 pp | +1.072 pp | 364 runs (18.2M shots) |
| Alternating control (t = 1..10) | +0.035 pp | +0.013 pp | -0.008 pp | 364 runs (18.2M shots) |
| Early-static word share (exploratory) | 89.6% | 75.8% | 67.6% | 1.9% to 2.9% of bulk dets |
| Full-run non-word drift + boundary | 81.1% | 88.0% | 112.8% | t = 2..R-1, all checks |
| **`A2-Hyp` LOPO vs. Even/Odd (pooled)** | **-0.01%** | **+0.01%** | **+0.13%** | 196 runs (9.8M shots) |
| **`A2-Hyp` LOPO vs. Even/Odd (per-cycle)** | **-0.00%** | **+0.04%** | **+0.18%** | Exact Binomial MLE |
| `B-Guided` Co-GRU LOPO vs. Even/Odd | -0.03% | -0.00% | +0.02% | 48 runs (d = 5, 7 bounded) |
| RQ3 causal raw-check DEM (LOPO vs. R0) | -0.08% | -0.03% | -0.01% | 112 pairwise DEM runs |

---

## Quickstart

Requires Python 3.10+ and [`uv`](https://docs.astral.sh/uv/).

```bash
# 1. Install pinned environment
uv sync --extra dev

# 2. Run 8 unit, provenance, and zero-logical-leak tests and lint (0 skips with archive present)
uv run pytest -v -rs
uv run ruff check src scripts tests

# 3. Verify every formatted table cell, prose digit, monotonic reference, and saved-row provenance (899 assertions)
uv run python scripts/07_verify_paper_tables.py

# 4. Run archive integrity, 420-run word layout, and parity sanity check (requires Zenodo zip)
uv run python scripts/00_sanity.py
```

For full end-to-end execution commands, Zenodo 13273331 download checksums, figure generation, and LaTeX builds, see [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md). For module layout, XZZX check-qubit classes, and result JSON schemas, see [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## Repository Structure

```text
├── assets/                   # README brand poster and headline figure SVGs
├── docs/                     # Codebase documentation (ARCHITECTURE.md, REPRODUCTION.md)
├── paper/                    # LaTeX source (main.tex, references.bib, figures/*.pdf, main.pdf)
├── src/willow_word_audit/    # Core package (io, circuit_physics, rq1, splits, dem, neural, stats)
├── scripts/                  # Deterministic experiment, analysis, figure, and verifier scripts (00..08)
├── configs/                  # Pre-specified experiment grids (retired R=13 pilot + main benchmark)
├── results/                  # Locked RFC-8259 JSON metrics (retired R=13 pilot slice in kill_test/, main/)
└── tests/                    # Core math, split-budget, and zero-logical-leak unit tests
```

---

## Citation

```bibtex
@misc{khan2026willowwords,
  title         = {Unseen-Word Decoding on Google's Willow Archive: Early Syndrome Shifts and Bounded Fitted-Model Score Changes},
  author        = {Khan, Mohammed Sameer},
  year          = {2026},
  howpublished  = {Reverie Mode Tier 2 Open Tool and Benchmark RM-PHY-QM-004},
  url           = {https://reveriemode.org/research/quantum/004-willow-word-split-audit}
}
```

## License

MIT License (code, scripts, tests, and locked JSON summaries). See [`LICENSE`](LICENSE). Underlying Willow hardware records remain under Google Quantum AI's CC-BY-4.0 license on [Zenodo (13273331)](https://zenodo.org/records/13273331) and are streamed locally without redistribution.
