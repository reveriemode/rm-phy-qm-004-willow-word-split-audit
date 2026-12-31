<p align="center">
  <img src="assets/poster-1600x900.png" alt="Reverie Mode RM-PHY-QM-004: Is There Train/Test Leakage in Google's Willow Data?" width="100%" />
</p>

<p align="center">
  <strong>Reverie Mode Technical Report <code>RM-PHY-QM-004</code></strong><br />
  <a href="https://reveriemode.org/research/quantum/004-willow-word-split-audit"><strong>Research Page</strong></a> &middot;
  <a href="https://reveriemode.org/research/quantum/004-willow-word-split-audit/course"><strong>Interactive Course</strong></a> &middot;
  <a href="paper/main.pdf"><strong>Paper (PDF)</strong></a> &middot;
  <a href="docs/ARCHITECTURE.md"><strong>Code Docs</strong></a> &middot;
  <a href="docs/REPRODUCTION.md"><strong>Reproduction</strong></a> &middot;
  <a href="#citation"><strong>BibTeX</strong></a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-6E1423.svg" alt="License: MIT" /></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-1C1113.svg" alt="Python 3.10+" /></a>
  <a href="https://reveriemode.org"><img src="https://img.shields.io/badge/Reverie%20Mode-reveriemode.org-100306.svg" alt="Reverie Mode" /></a>
</p>

---

## Overview

Every memory run in Google's public 105-qubit Willow surface-code archive (Zenodo 13273331, 420 runs, 21M shots) stores 50,000 shots as ten contiguous 5,000-shot blocks initialized in five starting data-qubit bitstrings (preparation words) and their bitwise complements $(w_k, \bar{w}_k)$. Crossing a word-pair boundary switches the prepared check-qubit bitstring and advances clock time together, yet recent noise-estimation and decoder studies fit full files or use even/odd and random splits without testing unseen words.

**Short answer: early syndromes shift, fitted error-model scores do not.** Across all 364 official benchmark runs (18.2M shots), word switching dominates early-round variance on static commuting check qubits (2% to 3% of bulk detectors), whereas non-word drift dominates full runs. Across five tested moment-based detector error model (DEM) estimators (196 runs, 9.8M shots), Even/Odd and unseen-word Leave-One-Pair-Out (LOPO) splits agree within 0.25% pooled (0.35% per cycle on primary modes, 95% CIs up to 0.49% and 0.82%), while large neural decoders such as AlphaQubit and GSMD remain untested under LOPO.

> **New to surface-code memory logs?** Read the visual overview and self-contained 8-lesson interactive course on [reveriemode.org/research/quantum/004-willow-word-split-audit](https://reveriemode.org/research/quantum/004-willow-word-split-audit).

---

## Key Findings

1. **Early word shifts vs. full-run hardware drift.** Switching the preparation word lifts early-round (`t in [1, 10]`) static commuting check rates by +1.409, +1.080, and +1.072 percentage points across d = 3, 5, 7 (24 of 24 role-switching qubits positive denominator-weighted, 23 of 24 unweighted, driven by readout asymmetry once check weight is matched on weight-4 checks), while alternating checks stay near zero (+0.035, +0.013, -0.008 pp). That contrast halves every 8.4 to 12.1 cycles. Under an exploratory complement-invariant equal-lag decomposition, word switching explains 89.6%, 75.8%, and 67.6% of systematic variance inside that narrow early-static slice (1.92% to 2.88% of bulk detectors), while over full bulk runs (`t in [2, R-1]`, all checks) non-word drift and boundary shifts explain 81.1% to nearly all variance (112.8% point estimate at d = 7).
2. **Global split equivalence on five tested moment-based DEMs.** Across 196 runs (9.8M shots, 7 of 13 benchmark durations), Even/Odd and unseen-word LOPO point estimates agree within 0.25% pooled (0.35% per cycle on primary modes, 0.42% including the exploratory within-block mode, 95% CIs up to 0.49% pooled and 0.82% per cycle), and full-file in-sample DEM fits stay within 0.55%. All 12 pre-specified DEM cells pass Rao-Wu Holm equivalence tests (all 21 primary cells pass when combining the 12 DEM and 9 neural cells, `p = 0.0021`), with zero Holm-significant positive leakage (`A2-Hyp` matches shipped `Corr-SI1000` at 0.848%, 0.444%, and 0.232% per cycle vs. 0.845%, 0.446%, and 0.228%).
3. **Compact neural bounds and open large-decoder scope.** Across 48 neural runs (2.4M shots), compact anchored `B-Guided` Co-GRU and Tier-C post-decoders stay within 0.6% (`C2-MLP` inflates +15.54% log-ratio in-sample at d = 3), though in 5 of 9 primary cells too few predictions change vs. `MWPM-2p` for equivalence to fail easily. Likelihood-based DEMs and sub-matching large neural decoders (AlphaQubit, GSMD) remain open for separate LOPO audits, and short-depth R = 10, d = 7 uncertainty remains wider (3 of 5 `t_8` CIs cross +/-2.5%).
4. **Minimal causal word-conditioning gain and localized round-1 transient.** Under LOPO, conditioning pairwise DEMs on causal raw check readings (terminal data masked) or exact stabilizer frames lowers error by at most 0.08% (95% CIs up to 0.24%, 6-test Holm improvement `p = 0.154`), while adding those channels to 20k-shot `Co-GRU` fine-tuning worsens error (+0.02% to +0.38%, 5 of 9 distance-by-arm cells significantly worse after 9-test two-sided Holm). Exploratory checks also isolate a round-1 non-commuting `S_rand` jump (29.4x, 68.1x, 44.0x, e.g., check `(5,11)` in d = 7/Z toggling 79.87% vs. 20.69%) verified directly in Google's shipped `detection_events.b8`.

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

# 2. Run 6 unit + zero-logical-leak tests and lint
uv run pytest -q
uv run ruff check src scripts tests

# 3. Verify every formatted table cell, prose digit, and monotonic reference (263 assertions)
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
├── scripts/                  # Deterministic experiment, analysis, figure, and verifier scripts (00..07)
├── configs/                  # Pre-specified experiment grids (retired R=13 pilot + main benchmark)
├── results/                  # Locked RFC-8259 JSON metrics (retired R=13 pilot slice in kill_test/, main/)
└── tests/                    # Core math, split-budget, and zero-logical-leak unit tests
```

---

## Citation

```bibtex
@misc{khan2026willowwords,
  title         = {Is There Train/Test Leakage in Google's Willow Data? Preparation Bitstrings Shift Early Syndromes but Not Fitted Error-Model Scores},
  author        = {Khan, Mohammed Sameer},
  year          = {2026},
  howpublished  = {Reverie Mode Technical Report RM-PHY-QM-004},
  url           = {https://reveriemode.org/research/quantum/004-willow-word-split-audit}
}
```

## License

MIT License (code, scripts, tests, and locked JSON summaries). See [`LICENSE`](LICENSE). Underlying Willow hardware records remain under Google Quantum AI's CC-BY-4.0 license on [Zenodo (13273331)](https://zenodo.org/records/13273331) and are streamed locally without redistribution.
