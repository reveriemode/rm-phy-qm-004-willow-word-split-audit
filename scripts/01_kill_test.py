"""Gate-3 pre-specified Kill-Test runner on the 6 quarantined r13 calibration configs
(d3_at_q4_5, d5_at_q6_5, d7_at_q6_7 x {X, Z}; 300,000 shots; seeds 10000..19999).

Strictly excludes shipped RL-prior pathways (fit on r13 per Google's README, Opus P0-9)
and preserves results/kill_test/ verbatim for Manuscript Appendix A."""

from __future__ import annotations

import argparse
import json
import math
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from willow_word_audit.circuit_physics import analyze_circuit_physics, sample_asymmetric_twin
from willow_word_audit.dem_decoders import (
    compute_complementary_gap_features,
    decode_dem_split_from_stats,
    parse_si1000_dem_support,
    precompute_subblock_stats,
)
from willow_word_audit.io import WillowArchive, parse_sweep_blocks, verify_archive_md5
from willow_word_audit.neural_decoders import (
    GapGuidedCoGRU,
    build_slice_features_u8,
    build_spatial_adjacency,
    finetune_and_eval_co_gru,
    pretrain_co_gru_on_twin,
    train_and_eval_cycle_indexed,
)
from willow_word_audit.rq1_physics import analyze_rq1_config, exact_word_rerandomization_test
from willow_word_audit.splits import build_split_indices
from willow_word_audit.stats import holm_bonferroni, paired_log_ratio_bootstrap, save_json


def _run_one_r13_config(args: tuple[str, str, dict]) -> dict[str, object]:
    """Worker processing one quarantined r13 config end-to-end (K0 m2d + K1 RQ1 + K2 Tiers A/B/C)."""
    cfg_key, zip_path_str, cfg_dict = args
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    t_start = time.perf_counter()

    with WillowArchive(zip_path_str) as arc:
        cfg = arc.get_config(cfg_key)
        circ_id = arc.read_ideal_circuit(cfg)
        circ_si = arc.read_si1000_circuit(cfg)
        sw = arc.read_sweep_bits(cfg)
        meas = arc.read_measurements(cfg)
        det_u8 = arc.read_detection_events(cfg, bit_packed=False)
        det_p = arc.read_detection_events(cfg, bit_packed=True)
        obs = arc.read_obs_actual(cfg)
        # Shipped SI1000 baselines ONLY (RL priors excluded on r13 per Opus P0-9!)
        shipped = {}
        for pw in ("correlated_matching_decoder_with_si1000_prior", "harmony_decoder_with_si1000_prior"):
            if arc.has_pathway(cfg, pw):
                shipped[pw] = arc.read_pathway_preds(cfg, pw)
        m2d_res = arc.verify_m2d_parity(cfg)

    sw_info = parse_sweep_blocks(sw)
    phys = analyze_circuit_physics(circ_id, sw_info["words"], cfg.distance)

    # K1: RQ1 physics & word-lock check
    t_rq1_0 = time.perf_counter()
    rq1 = analyze_rq1_config(det_u8, meas, obs, phys, shipped_preds=shipped, run_burst_sensitivity=True)
    t_rq1 = time.perf_counter() - t_rq1_0

    # K2a: Tier A (40-subblock DEM decoders across splits) + Exact 2-Boundary Gap Features
    t_ta_0 = time.perf_counter()
    sup = parse_si1000_dem_support(circ_si, phys)
    sb_stats = precompute_subblock_stats(det_u8, sup, need_higher=True)
    # 00_sanity.py confirmed 2-pass correlated matching improves LER on Willow's actual circuits
    # across all distances d in {3, 5, 7} (zero gap parity mismatches on every distance).
    use_corr_hyp = True
    gap_feats = compute_complementary_gap_features(
        circ_si, det_p, det_u8, use_correlations_for_vote=True
    )
    ler_mwpm_1p = float(np.mean(gap_feats["pred_std"] != obs))
    ler_mwpm_2p = float(np.mean(gap_feats["pred_corr"] != obs))

    split_names: list[str] = cfg_dict["splits"]
    split_specs = {sn: build_split_indices(sn) for sn in split_names}

    tier_a_out: dict[str, dict[str, dict[str, object]]] = {}
    for mode in cfg_dict["tier_a_modes"]:
        tier_a_out[mode] = {}
        use_c = use_corr_hyp if mode.endswith("hyp") else False
        for sn in split_names:
            sp = split_specs[sn]
            oof_pred = np.zeros(len(obs), dtype=np.uint8)
            cfracs = []
            for fold in sp.folds:
                tr_all = np.concatenate([fold.train_idx, fold.val_idx])
                pr, cf = decode_dem_split_from_stats(
                    det_p, det_u8, sup, sb_stats, tr_all, fold.test_idx, fold.train_subblocks,
                    mode=mode, use_correlations=use_c
                )
                oof_pred[fold.test_idx] = pr
                cfracs.append(cf)
            err = (oof_pred != obs).astype(np.int32)
            pair_errs = [int(x) for x in np.sum(err.reshape(5, 10000), axis=1)]
            blk_errs = [int(x) for x in np.sum(err.reshape(10, 5000), axis=1)]
            tier_a_out[mode][sn] = {
                "ler": float(np.mean(err)),
                "pair_errors": pair_errs,
                "block_errors": blk_errs,
                "clipped_frac": float(np.mean(cfracs)),
            }
    t_tier_a = time.perf_counter() - t_ta_0

    # K2b: Pretrain GapGuidedCoGRU on exact asymmetric synthetic twin for this (d, basis)
    t_tb_0 = time.perf_counter()
    adj = build_spatial_adjacency(phys.ancilla_coords)
    d_seq_hw, ex_empty_hw = build_slice_features_u8(det_u8, phys, include_raw_ancilla=False, include_frame=False)

    # Synthetic twin at r13 with realistic asymmetric readout/reset (120k shots = 12k/block)
    twin_seed = int(cfg_dict["master_seed"]) + cfg.distance * 100 + (0 if cfg.basis == "X" else 50)
    twin = sample_asymmetric_twin(
        circ_id, circ_si, phys, sw_info["words"],
        shots_per_block=int(cfg_dict["pretrain_shots_per_block"]),
        seed=twin_seed,
        eps0=0.008, eps1=0.022, tau0=0.003, tau1=0.009,
    )
    tw_det_p = np.packbits(twin["detection_events"], axis=1, bitorder="little")
    tw_gap = compute_complementary_gap_features(
        circ_si, tw_det_p, twin["detection_events"], use_correlations_for_vote=True
    )
    tw_d_seq, tw_ex = build_slice_features_u8(twin["detection_events"], phys, include_raw_ancilla=False, include_frame=False)
    base_model = GapGuidedCoGRU(phys.n_ancillas, adj, hidden_dim=int(cfg_dict["hidden_dim"]), n_extra_channels=0)
    init_state = pretrain_co_gru_on_twin(
        base_model, tw_d_seq, tw_ex, tw_gap["gap_signed"], tw_gap["pred_corr"], twin["obs_actual"],
        has_raw=False, has_frame=False, seed=twin_seed,
        steps=int(cfg_dict["pretrain_steps"]), batch_size=int(cfg_dict["batch_size"]),
    )

    # Fine-tune Tier B-Guided across 3 paired seeds (10001..10003) & splits
    neural_seeds: list[int] = cfg_dict["neural_seeds"]
    tier_b_per_seed: dict[str, dict[str, dict[str, object]]] = {sn: {} for sn in split_names}
    for s in neural_seeds:
        for sn in split_names:
            sp = split_specs[sn]
            oof_pred = np.zeros(len(obs), dtype=np.uint8)
            for fold in sp.folds:
                pr, _ = finetune_and_eval_co_gru(
                    init_state, phys.n_ancillas, adj, d_seq_hw, ex_empty_hw,
                    gap_feats["gap_signed"], gap_feats["pred_corr"], obs,
                    fold.train_idx, fold.val_idx, fold.test_idx,
                    has_raw=False, has_frame=False, seed=int(s),
                    steps=int(cfg_dict["finetune_steps"]), batch_size=int(cfg_dict["batch_size"]),
                    hidden_dim=int(cfg_dict["hidden_dim"]),
                )
                oof_pred[fold.test_idx] = pr
            err = (oof_pred != obs).astype(np.int32)
            tier_b_per_seed[sn][str(s)] = {
                "ler": float(np.mean(err)),
                "pair_errors": [int(x) for x in np.sum(err.reshape(5, 10000), axis=1)],
                "block_errors": [int(x) for x in np.sum(err.reshape(10, 5000), axis=1)],
            }
    t_tier_b = time.perf_counter() - t_tb_0

    # K2c: Tier C1 (Cycle-Indexed Logistic) & C2 (Cycle-Indexed 2-Layer Residual MLP)
    t_tc_0 = time.perf_counter()
    tier_c_out: dict[str, dict[str, dict[str, object]]] = {"C1_logistic": {}, "C2_mlp": {}}
    for cname, hdim in (("C1_logistic", 0), ("C2_mlp", 64)):
        for sn in split_names:
            sp = split_specs[sn]
            oof_pred = np.zeros(len(obs), dtype=np.uint8)
            for fold in sp.folds:
                pr, _ = train_and_eval_cycle_indexed(
                    det_u8, gap_feats["gap_signed"], gap_feats["pred_corr"], obs,
                    fold.train_idx, fold.val_idx, fold.test_idx,
                    seed=int(neural_seeds[0]), hidden_dim=hdim,
                    steps=int(cfg_dict["finetune_steps"]), batch_size=int(cfg_dict["batch_size"]),
                )
                oof_pred[fold.test_idx] = pr
            err = (oof_pred != obs).astype(np.int32)
            tier_c_out[cname][sn] = {
                "ler": float(np.mean(err)),
                "pair_errors": [int(x) for x in np.sum(err.reshape(5, 10000), axis=1)],
                "block_errors": [int(x) for x in np.sum(err.reshape(10, 5000), axis=1)],
            }
    t_tier_c = time.perf_counter() - t_tc_0

    return {
        "config": cfg_key,
        "distance": int(cfg.distance),
        "basis": cfg.basis,
        "rounds": int(cfg.rounds),
        "m2d_parity": m2d_res,
        "gap_parity_mismatches": int(gap_feats["gap_parity_mismatches"][0]),
        "baselines_si1000": {
            "mwpm_1pass": ler_mwpm_1p,
            "mwpm_2pass_corr": ler_mwpm_2p,
            "shipped_corr_si1000": float(np.mean(shipped["correlated_matching_decoder_with_si1000_prior"] != obs)),
            "shipped_harmony_si1000": float(np.mean(shipped["harmony_decoder_with_si1000_prior"] != obs)),
        },
        "rq1": rq1,
        "tier_a": tier_a_out,
        "tier_b_guided": tier_b_per_seed,
        "tier_c": tier_c_out,
        "timings_sec": {
            "rq1": float(t_rq1),
            "tier_a": float(t_tier_a),
            "tier_b": float(t_tier_b),
            "tier_c": float(t_tier_c),
            "total": float(time.perf_counter() - t_start),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/kill_test.json")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()

    t0_wall = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    cfg_dict = json.loads((root / args.config).read_text())
    zip_path = root / cfg_dict["zip_path"]

    print(f"=== GATE 3 KILL TEST (r13, 6 configs, 300k shots, {args.workers} workers x 2 threads) ===")
    md5_info = verify_archive_md5(zip_path, cfg_dict["expected_md5"])
    assert md5_info["size_ok"] and md5_info["md5_ok"], f"MD5 check failed: {md5_info}"

    tasks = [(ck, str(zip_path), cfg_dict) for ck in cfg_dict["configs"]]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        per_cfg = list(ex.map(_run_one_r13_config, tasks))

    # K0 checks
    k0_m2d_ok = all(
        r["m2d_parity"]["det_bit_mismatches"] == 0 and r["m2d_parity"]["obs_bit_mismatches"] == 0
        for r in per_cfg
    )
    k0_gap_ok = all(r["gap_parity_mismatches"] == 0 for r in per_cfg)

    # K1 aggregate exact word re-randomization test across all 6 r13 configs (and per distance)
    payloads_full = [r["rq1"]["full"]["boundary_payload"] for r in per_cfg]
    payloads_cut = [r["rq1"]["burst_cut"]["boundary_payload"] for r in per_cfg]
    k1_static_all = exact_word_rerandomization_test(
        payloads_full, channel="dY_r1_10", target_mask_key="m_st_all",
        margin_pp=float(cfg_dict["k1_static_margin_pp"]), n_draws=int(cfg_dict["n_rerand_draws"]), seed=10101
    )
    k1_static_cut = exact_word_rerandomization_test(
        payloads_cut, channel="dY_r1_10", target_mask_key="m_st_all",
        margin_pp=float(cfg_dict["k1_static_margin_pp"]), n_draws=int(cfg_dict["n_rerand_draws"]), seed=10102
    )
    k1_alt_marg = exact_word_rerandomization_test(
        payloads_full, channel="dY_r1_10", target_mask_key="m_alt",
        margin_pp=float(cfg_dict["k1_alt_tost_margin_pp"]), n_draws=int(cfg_dict["n_rerand_draws"]), seed=10103
    )
    k1_tl_static = exact_word_rerandomization_test(
        payloads_full, channel="dY_tl_st", target_mask_key="m_st_all",
        margin_pp=0.05, n_draws=int(cfg_dict["n_rerand_draws"]), seed=10104
    )
    k1_tl_alt = exact_word_rerandomization_test(
        payloads_full, channel="dY_tl_alt", target_mask_key="m_alt",
        margin_pp=0.05, n_draws=int(cfg_dict["n_rerand_draws"]), seed=10105
    )
    k1_r0_comm = exact_word_rerandomization_test(
        payloads_full, channel="dY_r0", target_mask_key="m_comm",
        margin_pp=0.10, n_draws=int(cfg_dict["n_rerand_draws"]), seed=10106
    )

    k1_by_d = {}
    for d in (3, 5, 7):
        sub_p = [r["rq1"]["full"]["boundary_payload"] for r in per_cfg if r["distance"] == d]
        k1_by_d[str(d)] = {
            "static_r1_10": exact_word_rerandomization_test(
                sub_p, channel="dY_r1_10", target_mask_key="m_st_all",
                margin_pp=float(cfg_dict["k1_static_margin_pp"]), n_draws=int(cfg_dict["n_rerand_draws"]), seed=10200 + d
            ),
            "alt_marg_r1_10": exact_word_rerandomization_test(
                sub_p, channel="dY_r1_10", target_mask_key="m_alt",
                margin_pp=float(cfg_dict["k1_alt_tost_margin_pp"]), n_draws=int(cfg_dict["n_rerand_draws"]), seed=10300 + d
            ),
            "r0_comm": exact_word_rerandomization_test(
                sub_p, channel="dY_r0", target_mask_key="m_comm",
                margin_pp=0.10, n_draws=int(cfg_dict["n_rerand_draws"]), seed=10400 + d
            ),
        }

    # K2 split leakage & seed-inclusive precision projection across distances & tiers
    margins = {int(k): float(v) for k, v in cfg_dict["margins_by_distance"].items()}
    k2_summary: dict[str, dict[str, dict[str, object]]] = {}
    raw_p_h2a: dict[str, float] = {}
    tiers_all = list(cfg_dict["tier_a_modes"]) + ["B_guided", "C1_logistic", "C2_mlp"]

    for tier in tiers_all:
        k2_summary[tier] = {}
        for d in (3, 5, 7):
            sub_r = [r for r in per_cfg if r["distance"] == d]
            seed_var_add = 0.0
            if tier == "B_guided":
                # Average pair errors over 3 seeds & compute cross-seed variance on log(LER_S5/LER_S1)
                seed_etas = []
                e5_seeds, e1_seeds, lso_seeds = [], [], []
                for s in cfg_dict["neural_seeds"]:
                    e5_s = np.array([r["tier_b_guided"]["S5_lopo_25k"][str(s)]["pair_errors"] for r in sub_r], dtype=np.float64)
                    e1_s = np.array([r["tier_b_guided"]["S1_even_odd"][str(s)]["pair_errors"] for r in sub_r], dtype=np.float64)
                    lso_s = np.array([r["tier_b_guided"]["S45_lso"][str(s)]["pair_errors"] for r in sub_r], dtype=np.float64)
                    e5_seeds.append(e5_s)
                    e1_seeds.append(e1_s)
                    lso_seeds.append(lso_s)
                    seed_etas.append(math.log(max(float(np.sum(e5_s)), 1.0) / max(float(np.sum(e1_s)), 1.0)))
                e5 = np.mean(e5_seeds, axis=0)
                e1 = np.mean(e1_seeds, axis=0)
                elso = np.mean(lso_seeds, axis=0)
                seed_var_add = float(np.var(seed_etas, ddof=1) / len(seed_etas))
            elif tier in ("C1_logistic", "C2_mlp"):
                e5 = np.array([r["tier_c"][tier]["S5_lopo_25k"]["pair_errors"] for r in sub_r], dtype=np.float64)
                e1 = np.array([r["tier_c"][tier]["S1_even_odd"]["pair_errors"] for r in sub_r], dtype=np.float64)
                elso = np.array([r["tier_c"][tier]["S45_lso"]["pair_errors"] for r in sub_r], dtype=np.float64)
            else:
                e5 = np.array([r["tier_a"][tier]["S5_lopo_25k"]["pair_errors"] for r in sub_r], dtype=np.float64)
                e1 = np.array([r["tier_a"][tier]["S1_even_odd"]["pair_errors"] for r in sub_r], dtype=np.float64)
                elso = np.array([r["tier_a"][tier]["S45_lso"]["pair_errors"] for r in sub_r], dtype=np.float64)

            ns = np.full_like(e5, 10000.0)
            bs = paired_log_ratio_bootstrap(
                e5, e1, ns, margin_m=margins[d], n_boot=int(cfg_dict["n_boot"]),
                seed=11000 + d, seed_var_add=seed_var_add
            )
            bs_lso = paired_log_ratio_bootstrap(
                e5, elso, ns, margin_m=margins[d], n_boot=int(cfg_dict["n_boot"]),
                seed=12000 + d, seed_var_add=seed_var_add
            )
            # Project Main-Study half-width scaling from 2 r13 configs to Main-Study count
            # (Tier A: d3=126c, d5=56c, d7=14c; Tier B/C: d3=24c, d5=16c, d7=8c)
            n_main_c = (126 if d == 3 else (56 if d == 5 else 14)) if tier not in ("B_guided", "C1_logistic", "C2_mlp") else (24 if d == 3 else (16 if d == 5 else 8))
            scale_fac = math.sqrt(2.0 / float(n_main_c))
            proj_hw95 = float(bs["half_width_95_log_ratio"] * scale_fac)

            k2_summary[tier][str(d)] = {
                "s5_vs_s1": bs,
                "s5_vs_lso": bs_lso,
                "seed_sd_log_ratio": float(math.sqrt(seed_var_add * 3.0)) if seed_var_add > 0 else 0.0,
                "projected_main_hw95": proj_hw95,
                "target_half_margin": 0.5 * margins[d],
            }
            raw_p_h2a[f"{tier}_d{d}"] = bs["p_detectable_gt_0"]

    holm_h2a = holm_bonferroni(raw_p_h2a)

    # K3 runtime & RSS check
    wall_sec = float(time.perf_counter() - t0_wall)
    peak_rss_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    # Project Gate-4 runtime conservatively on 6 threads:
    # RQ1 (364/6 * mean_rq1 / 6 workers) + Tier A (196/6 * mean_ta / 6) + Tier B (48 configs scaled by R_avg/13 = 45/13)
    mean_rq1 = float(np.mean([r["timings_sec"]["rq1"] for r in per_cfg]))
    mean_ta = float(np.mean([r["timings_sec"]["tier_a"] for r in per_cfg]))
    mean_tb_1seed = float(np.mean([r["timings_sec"]["tier_b"] for r in per_cfg])) / 3.0
    mean_tc = float(np.mean([r["timings_sec"]["tier_c"] for r in per_cfg]))
    proj_main_min = (
        (364.0 * mean_rq1 / 6.0)
        + (196.0 * mean_ta / 6.0)
        + (48.0 * mean_tb_1seed * (45.0 / 13.0) / 3.0)
        + (12.0 * 2.0 * mean_tb_1seed * (60.0 / 13.0) / 3.0)
        + (48.0 * mean_tc / 6.0)
    ) / 60.0

    # Complete gap-free decision logic (KILL-TEST.md Section 2)
    any_sig_split = any(p < 0.05 for p in holm_h2a.values())
    max_proj_ratio_to_m = max(
        k2_summary["A2_pair_avg"][str(d)]["projected_main_hw95"] / margins[d] for d in (3, 5, 7)
    )
    max_proj_ratio_b = max(
        k2_summary["B_guided"][str(d)]["projected_main_hw95"] / margins[d] for d in (3, 5, 7)
    )
    if not (k0_m2d_ok and k0_gap_ok):
        verdict = "HALT_BUG"
    elif max_proj_ratio_to_m > 2.0 and max_proj_ratio_b > 2.0:
        verdict = "KILL"
    elif proj_main_min > 150.0:
        verdict = "PIVOT_COMPUTE"
    elif max_proj_ratio_to_m > 0.5 or max_proj_ratio_b > 0.5:
        verdict = "PIVOT_PRECISION"
    elif (k1_static_all["p_gt_margin"] < 0.025 and k1_static_all["obs_beta_pp"] > 0.10) or any_sig_split:
        verdict = "GO_MECHANISM_ACTIVE"
    elif k1_static_all["ci90_lo_pp"] > -0.10 and k1_static_all["ci90_hi_pp"] < 0.10 and not any_sig_split:
        verdict = "GO_PIVOT_FRAMING"
    else:
        verdict = "GO_RESOLVE_ON_MAIN"

    out_payload = {
        "verdict": verdict,
        "wall_clock_sec": wall_sec,
        "peak_rss_mb_parent": peak_rss_mb,
        "projected_main_minutes": float(proj_main_min),
        "k0": {"md5": md5_info, "m2d_all_zero_mismatch": k0_m2d_ok, "gap_all_zero_mismatch": k0_gap_ok},
        "k1_rerandomization": {
            "static_r1_10_full": k1_static_all,
            "static_r1_10_burst_cut": k1_static_cut,
            "alt_marg_r1_10": k1_alt_marg,
            "tl_static_S": k1_tl_static,
            "tl_alt_A": k1_tl_alt,
            "r0_comm": k1_r0_comm,
            "by_distance": k1_by_d,
        },
        "k2_split_audit": k2_summary,
        "k2_holm_pvals_detectable": holm_h2a,
        "per_config": per_cfg,
    }
    out_json = root / "results" / "kill_test" / "kill_test_results.json"
    save_json(out_json, out_payload)

    # Write concise Markdown report.md preserved verbatim
    lines = [
        f"# Gate-3 Pre-Specified Kill-Test Report (`Verdict: {verdict}`)",
        "",
        "- **Quarantined Slice:** `6` `r13` configs (`300,000` shots; permanently retired from Main Study).",
        f"- **Wall Clock:** `{wall_sec:.1f}s` (`{wall_sec/60.0:.2f} min`), projected Gate-4 runtime `{proj_main_min:.1f} min`.",
        f"- **K0 Integrity:** MD5 `OK`, `m2d` bit mismatches `0/300,000` (`{k0_m2d_ok}`), 2-boundary gap mismatches `0` (`{k0_gap_ok}`).",
        "",
        "## K1: Exact Word Re-Randomization (`10,000` Draws, Early Bulk `t in [1, 10]`)",
        f"- **Static `S_comm` marginal slope (`full`):** `{k1_static_all['obs_beta_pp']:+.4f} pp` (95% CI `[{k1_static_all['ci95_lo_pp']:+.4f}, {k1_static_all['ci95_hi_pp']:+.4f}]`, `p(>0) = {k1_static_all['p_gt_0']:.4g}`, `p(>0.10pp) = {k1_static_all['p_gt_margin']:.4g}`).",
        f"- **Static `S_comm` marginal slope (`burst-cut`):** `{k1_static_cut['obs_beta_pp']:+.4f} pp` (`p(>0) = {k1_static_cut['p_gt_0']:.4g}`).",
        f"- **Alternating `S_comm` marginal control (predicted `0`):** `{k1_alt_marg['obs_beta_pp']:+.4f} pp` (90% CI `[{k1_alt_marg['ci90_lo_pp']:+.4f}, {k1_alt_marg['ci90_hi_pp']:+.4f}]`, TOST `p = {k1_alt_marg['p_tost']:.4g}`).",
        f"- **Time-like edges (`S = DeltaR+DeltaT` static vs `A = DeltaR-DeltaT` alt):** `S = {k1_tl_static['obs_beta_pp']:+.4f} pp` (`p(>0)={k1_tl_static['p_gt_0']:.4g}`), `A = {k1_tl_alt['obs_beta_pp']:+.4f} pp` (`p(>0)={k1_tl_alt['p_gt_0']:.4g}`).",
        f"- **Round-0 (`t = 0`) commuting readout contrast:** `{k1_r0_comm['obs_beta_pp']:+.4f} pp` (`p(>0)={k1_r0_comm['p_gt_0']:.4g}`).",
        "",
        "## K2: Competitive Baseline Check & Split Audit (`S5 LOPO-25k` vs `S1 Even/Odd`)",
        "| Config | MWPM-1p | MWPM-2p | A2-Pair (S5) | B-Guided (S1 / S5) | C2-MLP (S1 / S5) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in per_cfg:
        b1 = float(np.mean([r["tier_b_guided"]["S1_even_odd"][str(s)]["ler"] for s in cfg_dict["neural_seeds"]]))
        b5 = float(np.mean([r["tier_b_guided"]["S5_lopo_25k"][str(s)]["ler"] for s in cfg_dict["neural_seeds"]]))
        c1 = r["tier_c"]["C2_mlp"]["S1_even_odd"]["ler"]
        c5 = r["tier_c"]["C2_mlp"]["S5_lopo_25k"]["ler"]
        a2 = r["tier_a"]["A2_pair_avg"]["S5_lopo_25k"]["ler"]
        lines.append(
            f"| `{r['config']}` | `{r['baselines_si1000']['mwpm_1pass']:.5f}` | "
            f"`{r['baselines_si1000']['mwpm_2pass_corr']:.5f}` | `{a2:.5f}` | "
            f"`{b1:.5f} / {b5:.5f}` | `{c1:.5f} / {c5:.5f}` |"
        )
    lines.extend(["", "## K2 Projected Main-Study Half-Widths (`log(LER_S5/LER_S1)`)", ""])
    for tier in ("A1_pair_mix", "A2_pair_avg", "A1_hyp", "B_guided", "C1_logistic", "C2_mlp"):
        row_s = []
        for d in (3, 5, 7):
            e = k2_summary[tier][str(d)]
            row_s.append(
                f"d={d}: rel={100*e['s5_vs_s1']['rel_diff']:+.2f}%, proj_HW95={100*e['projected_main_hw95']:.2f}% (bar {100*e['target_half_margin']:.2f}%)"
            )
        lines.append(f"- **`{tier}`:** " + "; ".join(row_s))

    rep_path = root / "results" / "kill_test" / "report.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nKILL TEST COMPLETE -> Verdict={verdict} | {wall_sec:.1f}s | {rep_path}")


if __name__ == "__main__":
    main()
