# Codebase Architecture

Engineering reference for `willow_word_audit` (`RM-PHY-QM-004`). For paper prose, see [`paper/main.pdf`](../paper/main.pdf). For a zero-background conceptual guide, visit [reveriemode.org/research/quantum/004-willow-word-split-audit/course](https://reveriemode.org/research/quantum/004-willow-word-split-audit/course).

---

## 1. Package Map (`src/willow_word_audit/`)

| Module | Responsibility | Key Entry Points |
| :--- | :--- | :--- |
| `io.py` | Streams Google Willow `Zenodo 13273331` ZIP64 archives directly from disk without unpacking, verifies MD5 integrity, unpacks `.b8` bit-packed tensors, and parses the `10 x 5,000`-shot `sweep_bits` block layout. | `ConfigSpec`, `WillowArchive`, `unpack_b8`, `view_b8_packed`, `verify_archive_md5`, `parse_sweep_blocks` |
| `circuit_physics.py` | Runs noiseless `Stim` enumeration on `circuit_ideal.stim` to partition check qubits into static weight-2, static weight-4, alternating weight-4, and non-commuting `S_rand` classes, plus generates synthetic asymmetric readout/reset twins. | `CircuitPhysics`, `analyze_circuit_physics`, `sample_asymmetric_twin` |
| `rq1_physics.py` | Computes drift-immune signed boundary contrasts, exact `10,000`-draw $\mathbb{F}_2$ word re-randomization tests, within-block shot-order autocorrelations, `6*MAD` cosmic-ray burst masks, and equal-lag jump decompositions. | `compute_chronology_autocorr`, `build_burst_keep_mask`, `analyze_rq1_config`, `exact_word_rerandomization_test` |
| `splits.py` | Constructs deterministic matched-budget `25,000`-shot out-of-fold split ladders (`S0-50k`, `S0-25k`, `S1 Even/Odd`, `S2 Random-Perm`, `S3 Intra-Block`, `S4 LCO`, `S45 LSO`, `S5 LOPO-25k`, `S6-Chrono`, `S6-NonChrono`, `S6-Midpoint`). | `FoldSpec`, `SplitSpec`, `subblock_id`, `build_subblock_masks`, `build_split_indices` |
| `dem_decoders.py` | Parses `SI1000` DEM support, caches 40-subblock sufficient statistics, fits pairwise Spitz-Chen (`A1-Pair-Mix`, `A1-Pair-WB`, `A2-Pair-Avg`) and Walsh-Hadamard hyperedge-peeled (`A1-Hyp`, `A2-Hyp`) DEMs, computes 2-boundary complementary gaps, and evaluates block-local 2.5k and RQ3 causal DEMs. | `DEMSupport`, `parse_si1000_dem_support`, `precompute_subblock_stats`, `decode_dem_split_from_stats`, `compute_complementary_gap_features`, `evaluate_rq3_calibrated_dems_lopo`, `evaluate_tier_a_local_adaptive` |
| `neural_decoders.py` | Implements time-shared `GapGuidedCoGRU` (`D=64`, anchored to 2-pass `MWPM-2p`), anchor-free `StandaloneConvGRU` (`D=128`), and `CycleIndexedPostDecoder` (`C1-Logistic`, `C2-MLP`), plus synthetic-twin pretraining and per-fold fine-tuning. | `GapGuidedCoGRU`, `StandaloneConvGRU`, `CycleIndexedPostDecoder`, `build_spatial_adjacency`, `build_slice_features_u8`, `pretrain_co_gru_on_twin`, `finetune_and_eval_co_gru`, `finetune_and_eval_co_gru_multiround`, `train_and_eval_cycle_indexed`, `pretrain_and_finetune_standalone_b0` |
| `stats.py` | Implements strict RFC-8259 JSON serialization (`allow_nan=False`), Holm-Bonferroni step-down control, exact Binomial MLE per-cycle error fitting, Webb 6-point wild cluster bootstrap, and paired log-ratio block bootstraps. | `save_json`, `holm_bonferroni`, `fit_binomial_mle_ler`, `webb6_wild_cluster_bootstrap`, `paired_log_ratio_bootstrap` |

---

## 2. XZZX Check-Qubit Classes & Equal-Lag Variance Identification

Every file in `google_105Q_surface_code_d3_d5_d7.zip` (`420` configurations) divides `50,000` shots into `10` contiguous `5,000`-shot blocks organized as `5` complement pairs $(w_k, \bar{w}_k)$ over blocks $(2k, 2k+1)$ with $\bar{w}_k = \mathbf{1} \oplus w_k$.

- **Check-qubit partition (`circuit_physics.py`):** Half of the $M = d^2 - 1$ checks commute with preparation ($S_{\mathrm{comm}}$), splitting into $(d-1)$ weight-2 static boundary checks, $(d-1)$ weight-4 alternating inner-boundary checks, and $(d-1)(d-3)/2$ weight-4 static interior checks: `(2, 2, 0)` at `d=3`, `(4, 4, 4)` at `d=5`, and `(6, 6, 12)` at `d=7`. The remaining half ($S_{\mathrm{rand}}$) collapse randomly at `t = 0`.
- **Exploratory Property-2 variance identification (`scripts/03b_audit_supplements.py`):** Splitting each block into two `2,500`-shot halves yields `10` intra-block jumps ($J_{\mathrm{int}}$), `5` complement jumps ($J_{\mathrm{comp}}$), and `4` word-pair jumps ($J_{\mathrm{pair}}$). Because complementing leaves bulk commuting check trajectories invariant ($\sigma_{\mathrm{comp}}^2 = 0$ for $t \ge 1$), $\hat{\sigma}_{\mathrm{bd}}^2 = J_{\mathrm{comp}} - J_{\mathrm{int}}$ and $\hat{\sigma}_{\mathrm{stab}}^2 = (J_{\mathrm{pair}} - J_{\mathrm{comp}})/2$ identify pure word share $\frac{8}{9}\hat{\sigma}_{\mathrm{stab}}^2 / \widehat{V}_{\mathrm{sys}}^{\mathrm{blocks}}$ and non-word drift plus boundary share $1 - \text{word share}$.

---

## 3. Split-Budget & Zero-Logical-Leak Contracts

- **Matched 25k-fit split engine (`splits.py`):** Every primary out-of-sample split fits on `25,000` shots (`20k` train plus `5k` validation for neural models) and scores all `50,000` shots out-of-fold, verified in [`tests/test_core.py`](../tests/test_core.py) (`test_split_engine_leak_free_and_matched_budgets`).
- **Complement invariance & zero terminal leakage (`tests/test_no_logical_leak.py`):** Both causal raw check channels ($M_{a,0..R-1}$, terminal data qubits at `t = R` masked) and controller stabilizer frames $y_a^{(t)}$ are unit-tested for bit-for-bit invariance under $w_k \leftrightarrow \bar{w}_k$ (`test_bit_for_bit_complement_invariance_and_zero_logical_leak`).

---

## 4. Result JSON Layout (`results/`)

- `results/kill_test/`: Retired `R = 13` calibration pilot (`6` configs, `300,000` shots, `sanity_k0_manifest.json`, `preflight_power_audit.json`, `kill_test_results.json`, `report.md`).
- `results/main/stage1_rq1_364.json` and `stage1_r01_28.json`: All `364` official memory-decay configs (`18.2M` shots) plus `28` `R = 1` readout calibrators.
- `results/main/stage2_tier_a_196.json`: All `196` DEM split configs (`9.8M` shots, `5` DEM modes across `12` splits, block-local `2.5k` DEMs, shrinkage sweep, and `112`-config RQ3 causal DEMs).
- `results/main/stage3a_tier_bc_48.json`, `stage3b_tier_b2_multiround.json`, `stage3c_tier_b0_standalone.json`, `stage3d_rq3_neural_lopo.json`: Compact `B-Guided` Co-GRU, `C1-Logistic`, `C2-MLP`, multi-round `B2`, standalone `B0`, and `24`-config RQ3 `Co-GRU` results.
- `results/main/analysis_summary.json` and `audit_supplements.json`: Aggregated primary statistics, Rao-Wu `sqrt(n/(n-1))` CIs, single-seed variance propagation, paired per-cycle Binomial MLE CIs, weight-4 matched `S/A` contrasts, and exploratory round-1 `S_rand` diagnostics.
