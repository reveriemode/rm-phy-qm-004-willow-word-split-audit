"""Core mathematical, physics, statistical, and split-engine unit tests."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from willow_word_audit.circuit_physics import analyze_circuit_physics, sample_asymmetric_twin
from willow_word_audit.dem_decoders import (
    compute_complementary_gap_features,
    decode_dem_split_from_stats,
    parse_si1000_dem_support,
    precompute_subblock_stats,
)
from willow_word_audit.io import WillowArchive, parse_sweep_blocks, unpack_b8
from willow_word_audit.rq1_physics import analyze_rq1_config, exact_word_rerandomization_test
from willow_word_audit.splits import build_split_indices, build_subblock_masks
from willow_word_audit.stats import fit_binomial_mle_ler, holm_bonferroni, webb6_wild_cluster_bootstrap

ZIP_PATH = Path(__file__).resolve().parents[1] / "data" / "google_105Q_surface_code_d3_d5_d7.zip"


def test_b8_unpack_roundtrip() -> None:
    rng = np.random.default_rng(7)
    for n_bits in (1, 9, 25, 49, 104):
        arr = rng.integers(0, 2, size=(120, n_bits), dtype=np.uint8)
        packed = np.packbits(arr, axis=1, bitorder="little")
        rec = unpack_b8(packed.tobytes(), 120, n_bits)
        assert np.array_equal(arr, rec)


def test_split_engine_leak_free_and_matched_budgets() -> None:
    sbs = build_subblock_masks(50000)
    assert len(sbs) == 40
    all_cat = np.sort(np.concatenate(sbs))
    assert np.array_equal(all_cat, np.arange(50000))

    for name in (
        "S0_50k",
        "S0_25k",
        "S1_even_odd",
        "S2_random_perm",
        "S3_intra_block",
        "S4_lco",
        "S45_lso",
        "S5_lopo_25k",
        "S5_lopo_40k",
        "S5_lopo_nested",
        "S6_chrono",
        "S6_nonchrono",
        "S6_midpoint",
    ):
        sp = build_split_indices(name)
        te_all = np.sort(np.concatenate([f.test_idx for f in sp.folds]))
        assert len(te_all) == sp.n_test_total, f"{name} test total mismatch"
        assert len(np.unique(te_all)) == sp.n_test_total, f"{name} duplicate test indices"
        for f in sp.folds:
            assert len(np.intersect1d(f.train_idx, f.val_idx)) == 0
            if not sp.is_in_sample:
                fit_all = np.concatenate([f.train_idx, f.val_idx])
                assert len(np.intersect1d(fit_all, f.test_idx)) == 0, f"{name} fold {f.fold_id} leaked!"
                assert len(fit_all) == sp.n_fit_total, f"{name} fit budget {len(fit_all)} != {sp.n_fit_total}"

    # Verify S5_lopo_nested holds out BOTH test pair AND validation pair disjointly from train pairs!
    sp_nest = build_split_indices("S5_lopo_nested")
    for f in sp_nest.folds:
        tr_pairs = set((f.train_idx // 10000).tolist())
        va_pairs = set((f.val_idx // 10000).tolist())
        te_pairs = set((f.test_idx // 10000).tolist())
        assert len(tr_pairs) == 3 and len(va_pairs) == 1 and len(te_pairs) == 1
        assert tr_pairs.isdisjoint(va_pairs) and tr_pairs.isdisjoint(te_pairs) and va_pairs.isdisjoint(te_pairs)

    # Verify S45_lso straddles pair boundaries so every test block's complement pair is in training!
    sp_lso = build_split_indices("S45_lso")
    for f in sp_lso.folds:
        tr_blks = set((np.concatenate([f.train_idx, f.val_idx]) // 5000).tolist())
        te_blks = set((f.test_idx // 5000).tolist())
        for tb in te_blks:
            comp_b = tb ^ 1
            assert comp_b in tr_blks, f"LSO fold {f.fold_id} did not retain complement of block {tb}"


def test_binomial_mle_and_holm_and_webb6() -> None:
    rng = np.random.default_rng(123)
    rounds = np.array([10, 30, 50, 70, 90, 110, 130, 150, 170, 190, 210, 230, 250])
    true_f0, true_eps = 0.96, 0.0042
    p_true = 0.5 * (1.0 - true_f0 * (1.0 - 2.0 * true_eps) ** rounds)
    n = np.full_like(rounds, 50000)
    k = rng.binomial(n, p_true)
    fit = fit_binomial_mle_ler(rounds, k, n)
    assert abs(fit["eps_mle"] - true_eps) < 2e-4
    assert abs(fit["f0_mle"] - true_f0) < 0.01

    # Saturation stress test: d=3 high eps where F(250) < 0 would crash unweighted log OLS
    p_sat = 0.5 * (1.0 - 0.95 * (1.0 - 2.0 * 0.012) ** rounds)
    k_sat = rng.binomial(n, p_sat)
    k_sat[-1] = 25050  # forces F_hat(250) < 0!
    fit_sat = fit_binomial_mle_ler(rounds, k_sat, n)
    assert math.isfinite(fit_sat["eps_mle"]) and abs(fit_sat["eps_mle"] - 0.012) < 5e-4

    adj = holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03})
    assert abs(adj["a"] - 0.03) < 1e-12 and abs(adj["c"] - 0.06) < 1e-12 and abs(adj["b"] - 0.06) < 1e-12

    wb = webb6_wild_cluster_bootstrap(np.array([1.2, 1.4, 1.1, 1.5, 1.3, 1.6, 1.0, 1.25, 1.35]), null_margin=0.0, n_boot=2000)
    assert wb["ci95_lo"] > 0.8 and wb["p_greater"] < 0.01


def test_orthogonal_jump_variance_algebra() -> None:
    """Verify Neon P0-1 exact coefficients: E[J_comp-J_int]=4*sigma2_comp, E[J_pair-J_int]=2*sigma2_stab+2*sigma2_comp."""
    rng = np.random.default_rng(99)
    sig_stab = 0.03
    sig_comp = 0.02
    s_comp_ests, s_stab_ests, v_drift_ests = [], [], []
    for _ in range(3000):
        alpha = rng.normal(0.0, sig_stab, size=(5, 4))
        beta = rng.normal(0.0, sig_comp, size=(5, 4))
        theta = np.zeros((10, 4))
        theta[0::2] = alpha + beta
        theta[1::2] = alpha - beta
        # Half-blocks with independent noise
        Y = np.repeat(theta, 2, axis=0) + rng.normal(0.0, 0.01, size=(20, 4))
        j_int = float(np.mean((Y[1::2] - Y[0::2]) ** 2))
        j_comp = float(np.mean((Y[[2, 6, 10, 14, 18]] - Y[[1, 5, 9, 13, 17]]) ** 2))
        j_pair = float(np.mean((Y[[4, 8, 12, 16]] - Y[[3, 7, 11, 15]]) ** 2))
        sc = 0.25 * (j_comp - j_int)
        ss = 0.5 * j_pair - 0.25 * j_comp - 0.25 * j_int
        y0, y1 = Y[0::2], Y[1::2]
        v_sys = float(np.mean(np.sum((y0 - y0.mean(0)) * (y1 - y1.mean(0)), axis=0) / 9.0))
        v_dr = v_sys - (8.0 / 9.0) * ss - (10.0 / 9.0) * sc
        s_comp_ests.append(sc)
        s_stab_ests.append(ss)
        v_drift_ests.append(v_dr)
    assert abs(np.mean(s_comp_ests) - sig_comp**2) < 5e-5
    assert abs(np.mean(s_stab_ests) - sig_stab**2) < 6e-5
    assert abs(np.mean(v_drift_ests)) < 6e-5


@pytest.mark.skipif(not ZIP_PATH.exists(), reason="Willow archive not downloaded")
def test_circuit_physics_3class_and_asymmetric_twin_algebra() -> None:
    """Assert Opus P0-1 exact (2,2,0)/(4,4,4)/(6,6,12) class counts, Opus P0-2 exact
    detector algebra on synthetic twin (static > 0, alt_marg == 0, alt_tl > 0), and
    exact 2-boundary PyMatching gap parity (0 mismatches)."""
    expected_counts = {
        3: {"static_w2": 2, "alt_w4": 2, "static_w4": 0},
        5: {"static_w2": 4, "alt_w4": 4, "static_w4": 4},
        7: {"static_w2": 6, "alt_w4": 6, "static_w4": 12},
    }
    with WillowArchive(ZIP_PATH) as arc:
        for cfg_key, d in (
            ("d3_at_q4_5/X/r13", 3),
            ("d3_at_q4_5/Z/r13", 3),
            ("d5_at_q6_5/X/r13", 5),
            ("d5_at_q6_5/Z/r13", 5),
            ("d7_at_q6_7/X/r13", 7),
            ("d7_at_q6_7/Z/r13", 7),
        ):
            cfg = arc.get_config(cfg_key)
            circ = arc.read_ideal_circuit(cfg)
            sw = arc.read_sweep_bits(cfg)
            sw_info = parse_sweep_blocks(sw)
            assert sw_info["constant_within_blocks"] and sw_info["exact_complement_pairs"]
            phys = analyze_circuit_physics(circ, sw_info["words"], d)
            assert phys.class_counts_comm == expected_counts[d], f"{cfg_key}: {phys.class_counts_comm}"
            assert phys.complement_y_invariant and phys.complement_obs_flipped

        # Run synthetic twin algebra check on d3_at_q4_5/X/r13 with strong known DeltaR=+0.03, DeltaT=+0.01
        cfg3 = arc.get_config("d3_at_q4_5/X/r13")
        circ_id = arc.read_ideal_circuit(cfg3)
        circ_si = arc.read_si1000_circuit(cfg3)
        sw3 = parse_sweep_blocks(arc.read_sweep_bits(cfg3))
        phys3 = analyze_circuit_physics(circ_id, sw3["words"], 3)
        twin = sample_asymmetric_twin(
            circ_id, circ_si, phys3, sw3["words"], shots_per_block=5000, seed=4242,
            eps0=0.005, eps1=0.035, tau0=0.002, tau1=0.012, boundary_batch_sd=0.008
        )
        rq1 = analyze_rq1_config(twin["detection_events"], twin["measurements"], twin["obs_actual"], phys3)
        bw = rq1["full"]["beta_by_window"]["r1_10"]
        # Static marginal must be strongly positive (~2*(0.03+0.01)*fade ~ +0.055), even with boundary batch noise!
        assert bw["beta_static"] > 0.025, f"Expected static contrast > 0.025, got {bw['beta_static']}"
        # Alternating marginal must sit near 0 (exact theoretical prediction = 0)!
        assert abs(bw["beta_alt_marg"]) < 0.012, f"Expected alt marginal ~ 0, got {bw['beta_alt_marg']}"
        # Alternating time-like edge amplitude A = DeltaR - DeltaT = +0.02 must be positive!
        assert bw["beta_tl_alt"] > 0.005, f"Expected alt tl edge > 0.005, got {bw['beta_tl_alt']}"
        # Exact word re-randomization test must detect static strongly
        rr = exact_word_rerandomization_test([rq1["full"]["boundary_payload"]], n_draws=2000, seed=7)
        assert rr["p_gt_0"] < 0.02

        # Assert exact 2-boundary PyMatching complementary-gap parity on synthetic twin (0 mismatches!)
        det_p = np.packbits(twin["detection_events"], axis=1, bitorder="little")
        gf = compute_complementary_gap_features(circ_si, det_p, twin["detection_events"])
        assert int(gf["gap_parity_mismatches"][0]) == 0, f"Gap parity mismatch: {gf['gap_parity_mismatches']}"

        # Assert Tier A 40-subblock decoder runs cleanly and matches SI1000 ballpark
        sup = parse_si1000_dem_support(circ_si, phys3)
        sb = precompute_subblock_stats(twin["detection_events"], sup, need_higher=True)
        sp1 = build_split_indices("S1_even_odd")
        f0 = sp1.folds[0]
        tr_all = np.concatenate([f0.train_idx, f0.val_idx])
        pr_a1, _ = decode_dem_split_from_stats(
            det_p, twin["detection_events"], sup, sb, tr_all, f0.test_idx, f0.train_subblocks, mode="A1_pair_wb"
        )
        pr_hyp, _ = decode_dem_split_from_stats(
            det_p, twin["detection_events"], sup, sb, tr_all, f0.test_idx, f0.train_subblocks, mode="A2_hyp"
        )
        assert float(np.mean(pr_a1 != twin["obs_actual"][f0.test_idx])) < 0.15
        assert float(np.mean(pr_hyp != twin["obs_actual"][f0.test_idx])) < 0.15
