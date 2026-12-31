"""Gate-4 checkpointed, resumable Main-Study runner across the 364 official Willow
benchmark configurations (r10..r250; 18.2M shots; 0% overlap with Kill-Test r13 slice)
plus the 28 independent r01 readout calibration configs.

Stages (each checkpointed atomically as JSON in results/main/):
  - Stage 1 (rq1_all_364.json + r01_calibrator_28.json): Full RQ1 physics, decay, chronology,
    burst sensitivity, equal-lag variance decomposition, shipped decoders, and LOPO word probe.
  - Stage 2 (tier_a_196.json): Tier A1/A2 (Spitz-Chen Pair mix/wb/avg & Takou-style Hyp)
    across 196 configs (14 patches x 2 bases x 7 rounds) x 12 splits + shrinkage sweep + RQ3 DEMs.
  - Stage 3 (tier_bc_48.json + tier_b_multiseed_12.json + tier_b0_standalone.json +
    tier_b2_multiround.json + rq3_neural_lopo.json): 2027-Bar Gap-Guided Co-GRU, standalone d=3
    GRU+Aux, cycle-indexed C1/C2, multi-round B2, and RQ3 3-rung raw-ancilla vs frame calibration."""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from willow_word_audit.circuit_physics import analyze_circuit_physics, sample_asymmetric_twin
from willow_word_audit.dem_decoders import (
    compute_complementary_gap_features,
    decode_dem_split_from_stats,
    evaluate_rq3_calibrated_dems_lopo,
    evaluate_tier_a_local_adaptive,
    parse_si1000_dem_support,
    precompute_subblock_stats,
)
from willow_word_audit.io import WillowArchive, parse_sweep_blocks
from willow_word_audit.neural_decoders import (
    GapGuidedCoGRU,
    build_slice_features_u8,
    build_spatial_adjacency,
    finetune_and_eval_co_gru,
    finetune_and_eval_co_gru_multiround,
    pretrain_and_finetune_standalone_b0,
    pretrain_co_gru_on_twin,
    train_and_eval_cycle_indexed,
)
from willow_word_audit.rq1_physics import analyze_rq1_config
from willow_word_audit.splits import build_split_indices
from willow_word_audit.stats import save_json


def _worker_rq1(args: tuple[str, str, bool]) -> dict[str, object]:
    cfg_key, zip_path_str, is_r01 = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    with WillowArchive(zip_path_str) as arc:
        cfg = arc.get_config(cfg_key)
        circ_id = arc.read_ideal_circuit(cfg)
        sw = arc.read_sweep_bits(cfg)
        meas = arc.read_measurements(cfg)
        det_u8 = arc.read_detection_events(cfg, bit_packed=False)
        obs = arc.read_obs_actual(cfg)
        shipped = {}
        for pw in (
            "correlated_matching_decoder_with_si1000_prior",
            "correlated_matching_decoder_with_rl_optimized_prior",
            "harmony_decoder_with_si1000_prior",
            "harmony_decoder_with_rl_optimized_prior",
            "libra_decoder_with_rl_optimized_prior",
        ):
            if arc.has_pathway(cfg, pw):
                shipped[pw] = arc.read_pathway_preds(cfg, pw)
    sw_info = parse_sweep_blocks(sw)
    phys = analyze_circuit_physics(circ_id, sw_info["words"], cfg.distance)
    rq1 = analyze_rq1_config(
        det_u8, meas, obs, phys, shipped_preds=shipped, run_burst_sensitivity=(not is_r01)
    )
    rq1["config"] = cfg_key
    rq1["patch"] = cfg.patch
    rq1["basis"] = cfg.basis
    return rq1


def _worker_tier_a(args: tuple[str, str, dict]) -> dict[str, object]:
    cfg_key, zip_path_str, cfg_dict = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    t0 = time.perf_counter()
    with WillowArchive(zip_path_str) as arc:
        cfg = arc.get_config(cfg_key)
        circ_id = arc.read_ideal_circuit(cfg)
        circ_si = arc.read_si1000_circuit(cfg)
        sw = arc.read_sweep_bits(cfg)
        meas = arc.read_measurements(cfg)
        det_u8 = arc.read_detection_events(cfg, bit_packed=False)
        det_p = arc.read_detection_events(cfg, bit_packed=True)
        obs = arc.read_obs_actual(cfg)
        ship_si_corr = arc.read_pathway_preds(cfg, "correlated_matching_decoder_with_si1000_prior")
        ship_rl_corr = arc.read_pathway_preds(cfg, "correlated_matching_decoder_with_rl_optimized_prior")
        ship_rl_libra = (
            arc.read_pathway_preds(cfg, "libra_decoder_with_rl_optimized_prior")
            if arc.has_pathway(cfg, "libra_decoder_with_rl_optimized_prior")
            else None
        )

    sw_info = parse_sweep_blocks(sw)
    phys = analyze_circuit_physics(circ_id, sw_info["words"], cfg.distance)
    sup = parse_si1000_dem_support(circ_si, phys)
    sb_stats = precompute_subblock_stats(det_u8, sup, need_higher=True)

    split_names: list[str] = cfg_dict["tier_a_splits"]
    split_specs = {sn: build_split_indices(sn) for sn in split_names}
    use_corr_hyp = True

    # Baseline SI1000 1-pass and 2-pass matching
    import pymatching

    dem_si = circ_si.detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=True, ignore_decomposition_failures=True
    )
    m_si = pymatching.Matching.from_detector_error_model(dem_si, enable_correlations=True)
    p_si_1p = m_si.decode_batch(det_p, bit_packed_shots=True, enable_correlations=False)[:, 0].astype(np.uint8)
    p_si_2p = m_si.decode_batch(det_p, bit_packed_shots=True, enable_correlations=True)[:, 0].astype(np.uint8)

    def _err_summary(pred: np.ndarray, idx_eval: np.ndarray | None = None) -> dict[str, object]:
        if idx_eval is not None:
            e = (pred[idx_eval] != obs[idx_eval]).astype(np.int32)
            # Pair errors on the 4 pairs {0,1,3,4} for S6
            pairs = sorted(set((idx_eval // 10000).tolist()))
            pe = {}
            for p_id in pairs:
                m_p = (idx_eval // 10000) == p_id
                pe[str(p_id)] = int(np.sum(e[m_p]))
            return {"ler": float(np.mean(e)), "n_errors": int(np.sum(e)), "n_shots": len(e), "pair_errors_map": pe}
        e = (pred != obs).astype(np.int32)
        return {
            "ler": float(np.mean(e)),
            "n_errors": int(np.sum(e)),
            "n_shots": len(e),
            "pair_errors": [int(x) for x in np.sum(e.reshape(5, 10000), axis=1)],
            "block_errors": [int(x) for x in np.sum(e.reshape(10, 5000), axis=1)],
        }

    results_modes: dict[str, dict[str, dict[str, object]]] = {}
    moments_cache: dict[tuple[int, int], dict[str, object]] = {}
    for mode in cfg_dict["tier_a_modes"]:
        results_modes[mode] = {}
        use_c = use_corr_hyp if mode.endswith("hyp") else False
        for sn_idx, sn in enumerate(split_names):
            sp = split_specs[sn]
            oof = np.zeros(len(obs), dtype=np.uint8)
            cfracs = []
            for f_idx, fold in enumerate(sp.folds):
                tr_all = np.concatenate([fold.train_idx, fold.val_idx])
                pr, cf = decode_dem_split_from_stats(
                    det_p, det_u8, sup, sb_stats, tr_all, fold.test_idx, fold.train_subblocks,
                    mode=mode, use_correlations=use_c,
                    moments_cache=moments_cache, cache_key=(sn_idx, f_idx),
                )
                oof[fold.test_idx] = pr
                cfracs.append(cf)
            if sn in ("S6_chrono", "S6_nonchrono"):
                eval_idx = np.sort(np.concatenate([f.test_idx for f in sp.folds]))
                es = _err_summary(oof, eval_idx)
            else:
                es = _err_summary(oof, None)
                if sn == "S6_midpoint":
                    # Decompose Pair 2 straddle (blocks 4,5) vs disjoint pairs {0,1,3,4} (Neon P0-6)
                    err_all = (oof != obs).astype(np.int32).reshape(5, 10000)
                    es["pair2_straddle_ler"] = float(np.mean(err_all[2]))
                    es["disjoint_pairs_ler"] = float(np.mean(err_all[[0, 1, 3, 4]]))
            es["clipped_frac"] = float(np.mean(cfracs))
            results_modes[mode][sn] = es

    # Block-local 'drift-adaptive' DEM audit (Same-Block EO vs Same-Word Complement vs Adjacent-Pair Unseen)
    local_adaptive = evaluate_tier_a_local_adaptive(det_p, sup, sb_stats, obs)

    # Empirical-Bayes shrinkage sweep lambda in [0..1] on S1 vs S5_lopo_25k (Carbon P1-3)
    shrink_out = {}
    if cfg.rounds in (10, 30, 90):
        for lam in cfg_dict["tier_a_shrink_lambdas"]:
            lam_k = f"{lam:.2f}"
            shrink_out[lam_k] = {}
            for sn in ("S1_even_odd", "S5_lopo_25k"):
                sp = split_specs[sn]
                oof = np.zeros(len(obs), dtype=np.uint8)
                for fold in sp.folds:
                    tr_all = np.concatenate([fold.train_idx, fold.val_idx])
                    pr, _ = decode_dem_split_from_stats(
                        det_p, det_u8, sup, sb_stats, tr_all, fold.test_idx, fold.train_subblocks,
                        mode="A1_pair_wb", use_correlations=False, shrink_lambda=float(lam)
                    )
                    oof[fold.test_idx] = pr
                shrink_out[lam_k][sn] = _err_summary(oof, None)

    # RQ3 calibrated DEMs under strict 5-fold LOPO (for R in {10, 30, 50, 90})
    rq3_dem = None
    if cfg.rounds in (10, 30, 50, 90):
        rq3_dem = evaluate_rq3_calibrated_dems_lopo(
            det_p, det_u8, meas, obs, phys, sup, sb_stats, use_correlations=False, kappa=2000.0
        )

    return {
        "config": cfg_key,
        "patch": cfg.patch,
        "distance": int(cfg.distance),
        "basis": cfg.basis,
        "rounds": int(cfg.rounds),
        "baselines": {
            "mwpm_1p_si1000": _err_summary(p_si_1p),
            "mwpm_2p_si1000": _err_summary(p_si_2p),
            "shipped_corr_si1000": _err_summary(ship_si_corr),
            "shipped_corr_rl": _err_summary(ship_rl_corr),
            "shipped_libra_rl": _err_summary(ship_rl_libra) if ship_rl_libra is not None else None,
        },
        "modes": results_modes,
        "local_adaptive": local_adaptive,
        "shrinkage_sweep": shrink_out,
        "rq3_dem_lopo": rq3_dem,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def _pretrain_6_paired_checkpoints(
    zip_path: Path, cfg_dict: dict, include_raw: bool, include_frame: bool, tag: str
) -> dict[tuple[int, str], dict[str, torch.Tensor]]:
    """Pretrain 6 time-shared GapGuidedCoGRU checkpoints (1 per (d, basis) at R=10 twin, 0 hardware shots!)."""
    os.environ["OMP_NUM_THREADS"] = "4"
    torch.set_num_threads(4)
    rep_patches = {3: "d3_at_q4_5", 5: "d5_at_q6_5", 7: "d7_at_q6_7"}
    ckpts: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    n_extra = int(include_raw) + int(include_frame)

    with WillowArchive(zip_path) as arc:
        for d in (3, 5, 7):
            for basis in ("X", "Z"):
                # Use r10 ideal/si1000 circuit structure purely for synthetic twin pretraining (0 hw shots!)
                cfg = arc.get_config(f"{rep_patches[d]}/{basis}/r10")
                circ_id = arc.read_ideal_circuit(cfg)
                circ_si = arc.read_si1000_circuit(cfg)
                # Generate fresh synthetic random complement-paired words (zero hardware word overlap!)
                rng_w = np.random.default_rng(int(cfg_dict["master_seed"]) + d * 1000 + (0 if basis == "X" else 500))
                w_pairs = rng_w.integers(0, 2, size=(5, d * d), dtype=np.uint8)
                words_10 = np.zeros((10, d * d), dtype=np.uint8)
                words_10[0::2] = w_pairs
                words_10[1::2] = 1 - w_pairs

                phys = analyze_circuit_physics(circ_id, words_10, d)
                adj = build_spatial_adjacency(phys.ancilla_coords)
                tw_seed = int(cfg_dict["master_seed"]) + d * 100 + (11 if basis == "X" else 22) + (
                    10000 if include_raw else 0
                ) + (20000 if include_frame else 0)
                twin = sample_asymmetric_twin(
                    circ_id, circ_si, phys, words_10,
                    shots_per_block=int(cfg_dict["pretrain_shots_per_block"]),
                    seed=tw_seed,
                    eps0=0.008, eps1=0.022, tau0=0.003, tau1=0.009,
                )
                tw_p = np.packbits(twin["detection_events"], axis=1, bitorder="little")
                tw_gap = compute_complementary_gap_features(
                    circ_si, tw_p, twin["detection_events"], use_correlations_for_vote=True
                )
                tw_d, tw_ex = build_slice_features_u8(
                    twin["detection_events"], phys, meas_u8=twin["measurements"],
                    include_raw_ancilla=include_raw, include_frame=include_frame
                )
                model = GapGuidedCoGRU(phys.n_ancillas, adj, hidden_dim=int(cfg_dict["hidden_dim"]), n_extra_channels=n_extra)
                st = pretrain_co_gru_on_twin(
                    model, tw_d, tw_ex, tw_gap["gap_signed"], tw_gap["pred_corr"], twin["obs_actual"],
                    has_raw=include_raw, has_frame=include_frame, seed=tw_seed,
                    steps=int(cfg_dict["pretrain_steps"]), batch_size=int(cfg_dict["batch_size"]),
                )
                ckpts[(d, basis)] = st
                print(f"  Pretrained [{tag}] (d={d}, {basis}) on 200k synthetic twin shots.")
    return ckpts


def _worker_tier_bc_config(
    args: tuple[str, str, dict, dict[str, torch.Tensor], list[int], list[str]]
) -> dict[str, object]:
    """Worker running Tier B-Guided (and Tier C1/C2 on seed[0]) across assigned neural splits."""
    cfg_key, zip_path_str, cfg_dict, init_state, seeds, split_names = args
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    t0 = time.perf_counter()

    with WillowArchive(zip_path_str) as arc:
        cfg = arc.get_config(cfg_key)
        circ_id = arc.read_ideal_circuit(cfg)
        circ_si = arc.read_si1000_circuit(cfg)
        sw = arc.read_sweep_bits(cfg)
        det_u8 = arc.read_detection_events(cfg, bit_packed=False)
        det_p = arc.read_detection_events(cfg, bit_packed=True)
        obs = arc.read_obs_actual(cfg)
        ship_si_corr = arc.read_pathway_preds(cfg, "correlated_matching_decoder_with_si1000_prior")

    sw_info = parse_sweep_blocks(sw)
    phys = analyze_circuit_physics(circ_id, sw_info["words"], cfg.distance)
    adj = build_spatial_adjacency(phys.ancilla_coords)
    gap_feats = compute_complementary_gap_features(
        circ_si, det_p, det_u8, use_correlations_for_vote=True
    )
    d_seq, ex_empty = build_slice_features_u8(det_u8, phys, include_raw_ancilla=False, include_frame=False)

    split_specs = {sn: build_split_indices(sn) for sn in split_names}
    ms_splits = set(cfg_dict.get("multiseed_splits", split_names))
    p_corr = gap_feats["pred_corr"]
    p_std = gap_feats["pred_std"]

    def _summarize(oof: np.ndarray, sp_name: str, eval_idx: np.ndarray | None = None) -> dict[str, object]:
        if eval_idx is not None:
            e = (oof[eval_idx] != obs[eval_idx]).astype(np.int32)
            return {
                "ler": float(np.mean(e)),
                "n_errors": int(np.sum(e)),
                "n_shots": len(e),
                "flips_vs_2p": int(np.sum(oof[eval_idx] != p_corr[eval_idx])),
                "flips_vs_1p": int(np.sum(oof[eval_idx] != p_std[eval_idx])),
            }
        e = (oof != obs).astype(np.int32)
        return {
            "ler": float(np.mean(e)),
            "n_errors": int(np.sum(e)),
            "n_shots": len(e),
            "flips_vs_2p": int(np.sum(oof != p_corr)),
            "flips_vs_1p": int(np.sum(oof != p_std)),
            "pair_errors": [int(x) for x in np.sum(e.reshape(5, 10000), axis=1)],
            "block_errors": [int(x) for x in np.sum(e.reshape(10, 5000), axis=1)],
        }

    # Tier B-Guided across seeds & splits (primary seed runs all split_names; extra seeds run multiseed_splits)
    b_res: dict[str, dict[str, dict[str, object]]] = {sn: {} for sn in split_names}
    for s_idx, s in enumerate(seeds):
        run_sns = split_names if s_idx == 0 else [sn for sn in split_names if sn in ms_splits]
        for sn in run_sns:
            sp = split_specs[sn]
            oof = np.zeros(len(obs), dtype=np.uint8)
            for fold in sp.folds:
                pr, _ = finetune_and_eval_co_gru(
                    init_state, phys.n_ancillas, adj, d_seq, ex_empty,
                    gap_feats["gap_signed"], gap_feats["pred_corr"], obs,
                    fold.train_idx, fold.val_idx, fold.test_idx,
                    has_raw=False, has_frame=False, seed=int(s),
                    steps=int(cfg_dict["finetune_steps"]), batch_size=int(cfg_dict["batch_size"]),
                    hidden_dim=int(cfg_dict["hidden_dim"]),
                )
                oof[fold.test_idx] = pr
            ev_i = np.sort(np.concatenate([f.test_idx for f in sp.folds])) if sn in ("S6_chrono", "S6_nonchrono") else None
            b_res[sn][str(s)] = _summarize(oof, sn, ev_i)

    # Tier C1 (Logistic) & C2 (2-Layer MLP) on primary seed
    c_res: dict[str, dict[str, dict[str, object]]] = {"C1_logistic": {}, "C2_mlp": {}}
    s0 = int(seeds[0])
    for cname, hdim in (("C1_logistic", 0), ("C2_mlp", 64)):
        for sn in split_names:
            sp = split_specs[sn]
            oof = np.zeros(len(obs), dtype=np.uint8)
            for fold in sp.folds:
                pr, _ = train_and_eval_cycle_indexed(
                    det_u8, gap_feats["gap_signed"], gap_feats["pred_corr"], obs,
                    fold.train_idx, fold.val_idx, fold.test_idx,
                    seed=s0, hidden_dim=hdim,
                    steps=int(cfg_dict["finetune_steps"]), batch_size=int(cfg_dict["batch_size"]),
                )
                oof[fold.test_idx] = pr
            ev_i = np.sort(np.concatenate([f.test_idx for f in sp.folds])) if sn in ("S6_chrono", "S6_nonchrono") else None
            c_res[cname][sn] = _summarize(oof, sn, ev_i)

    return {
        "config": cfg_key,
        "patch": cfg.patch,
        "distance": int(cfg.distance),
        "basis": cfg.basis,
        "rounds": int(cfg.rounds),
        "baselines": {
            "mwpm_1p_si1000": float(np.mean(gap_feats["pred_std"] != obs)),
            "mwpm_2p_si1000": float(np.mean(gap_feats["pred_corr"] != obs)),
            "shipped_corr_si1000": float(np.mean(ship_si_corr != obs)),
        },
        "tier_b_guided": b_res,
        "tier_c": c_res,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def _worker_rq3_neural(args: tuple[str, str, dict, dict[str, dict[str, torch.Tensor]]]) -> dict[str, object]:
    """Worker running RQ3 3-rung neural calibration (Rung 0 word-blind vs Rung 1 FTQC raw ancilla
    vs Rung 2 raw ancilla + stabilizer frame, plus frame-only) under strict 5-fold S5_lopo_25k & S5_lopo_nested."""
    cfg_key, zip_path_str, cfg_dict, init_states_by_rung = args
    os.environ["OMP_NUM_THREADS"] = "2"
    os.environ["MKL_NUM_THREADS"] = "2"
    torch.set_num_threads(2)
    t0 = time.perf_counter()

    with WillowArchive(zip_path_str) as arc:
        cfg = arc.get_config(cfg_key)
        circ_id = arc.read_ideal_circuit(cfg)
        circ_si = arc.read_si1000_circuit(cfg)
        sw = arc.read_sweep_bits(cfg)
        meas = arc.read_measurements(cfg)
        det_u8 = arc.read_detection_events(cfg, bit_packed=False)
        det_p = arc.read_detection_events(cfg, bit_packed=True)
        obs = arc.read_obs_actual(cfg)

    sw_info = parse_sweep_blocks(sw)
    phys = analyze_circuit_physics(circ_id, sw_info["words"], cfg.distance)
    adj = build_spatial_adjacency(phys.ancilla_coords)
    gap_feats = compute_complementary_gap_features(
        circ_si, det_p, det_u8, use_correlations_for_vote=True
    )
    sp_lopo = build_split_indices("S5_lopo_25k")
    sp_nest = build_split_indices("S5_lopo_nested")
    seed = int(cfg_dict["neural_primary_seed"])

    rungs = (
        ("rung0_word_blind", False, False),
        ("rung1_raw_ancilla", True, False),
        ("rung2_frame_only", False, True),
        ("rung2_raw_plus_frame", True, True),
    )
    out_rungs: dict[str, dict[str, object]] = {}
    for rname, h_raw, h_frm in rungs:
        d_seq, ex_u8 = build_slice_features_u8(
            det_u8, phys, meas_u8=meas if h_raw else None,
            include_raw_ancilla=h_raw, include_frame=h_frm
        )
        init_st = init_states_by_rung[rname]
        out_rungs[rname] = {}
        sp_runs = (("S5_lopo_25k", sp_lopo), ("S5_lopo_nested", sp_nest)) if cfg.rounds in (10, 30) else (("S5_lopo_25k", sp_lopo),)
        for sp_name, sp in sp_runs:
            oof = np.zeros(len(obs), dtype=np.uint8)
            for fold in sp.folds:
                pr, _ = finetune_and_eval_co_gru(
                    init_st, phys.n_ancillas, adj, d_seq, ex_u8,
                    gap_feats["gap_signed"], gap_feats["pred_corr"], obs,
                    fold.train_idx, fold.val_idx, fold.test_idx,
                    has_raw=h_raw, has_frame=h_frm, seed=seed,
                    steps=int(cfg_dict["finetune_steps"]), batch_size=int(cfg_dict["batch_size"]),
                    hidden_dim=int(cfg_dict["hidden_dim"]),
                )
                oof[fold.test_idx] = pr
            err = (oof != obs).astype(np.int32)
            out_rungs[rname][sp_name] = {
                "ler": float(np.mean(err)),
                "n_errors": int(np.sum(err)),
                "flips_vs_2p": int(np.sum(oof != gap_feats["pred_corr"])),
                "pair_errors": [int(x) for x in np.sum(err.reshape(5, 10000), axis=1)],
            }

    return {
        "config": cfg_key,
        "patch": cfg.patch,
        "distance": int(cfg.distance),
        "basis": cfg.basis,
        "rounds": int(cfg.rounds),
        "rungs": out_rungs,
        "elapsed_sec": float(time.perf_counter() - t0),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/main_study.json")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--stages", type=str, default="1,2,3")
    args = parser.parse_args()

    t_all = time.perf_counter()
    root = Path(__file__).resolve().parents[1]
    cfg_dict = json.loads((root / args.config).read_text())
    zip_path = root / cfg_dict["zip_path"]
    out_dir = root / "results" / "main"
    out_dir.mkdir(parents=True, exist_ok=True)
    stages = set(args.stages.split(","))
    retired = set(cfg_dict["retired_kill_test_configs"])

    with WillowArchive(zip_path) as arc:
        bench_cfgs = arc.list_configs(benchmark_only=True)
        all_cfgs = arc.list_configs(benchmark_only=False)
    assert len(bench_cfgs) == 364
    assert all(c.key not in retired for c in bench_cfgs), "Kill-test leakage into Main Study!"
    r01_cfgs = [c for c in all_cfgs if c.rounds == 1]
    assert len(r01_cfgs) == 28

    # ------------------------------------------------------------------
    # Stage 1: Full RQ1 across all 364 benchmark configs (18.2M shots) + 28 r01 calibrators
    # ------------------------------------------------------------------
    p_rq1 = out_dir / "stage1_rq1_364.json"
    p_r01 = out_dir / "stage1_r01_28.json"
    if "1" in stages:
        if not p_rq1.exists():
            t1 = time.perf_counter()
            print(f"[Stage 1a] Running RQ1 across 364 benchmark configs ({args.workers} workers)...")
            tasks = [(c.key, str(zip_path), False) for c in bench_cfgs]
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                rq1_rows = list(ex.map(_worker_rq1, tasks))
            el = time.perf_counter() - t1
            save_json(p_rq1, {"n_configs": len(rq1_rows), "elapsed_sec": float(el), "configs": rq1_rows})
            print(f"  Stage 1a complete in {el:.1f}s -> {p_rq1}")
        else:
            print(f"  [Resume] Stage 1a already checkpointed at {p_rq1}")

        if not p_r01.exists():
            t1b = time.perf_counter()
            print("[Stage 1b] Running independent r01 readout calibrator across 28 configs...")
            tasks_01 = [(c.key, str(zip_path), True) for c in r01_cfgs]
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                r01_rows = list(ex.map(_worker_rq1, tasks_01))
            el = time.perf_counter() - t1b
            save_json(p_r01, {"n_configs": len(r01_rows), "elapsed_sec": float(el), "configs": r01_rows})
            print(f"  Stage 1b complete in {el:.1f}s -> {p_r01}")
        else:
            print(f"  [Resume] Stage 1b already checkpointed at {p_r01}")

    # ------------------------------------------------------------------
    # Stage 2: Tier A across 196 configs (14 patches x 2 bases x 7 durations) x 12 splits + RQ3 DEM
    # ------------------------------------------------------------------
    p_ta = out_dir / "stage2_tier_a_196.json"
    if "2" in stages:
        if not p_ta.exists():
            t2 = time.perf_counter()
            ta_rounds = set(cfg_dict["tier_a_rounds"])
            ta_cfgs = [c for c in bench_cfgs if c.rounds in ta_rounds]
            assert len(ta_cfgs) == 196
            print(f"[Stage 2] Running Tier A (Pair & Hyp, 12 splits + RQ3 DEM) on 196 configs ({args.workers} workers)...")
            tasks_ta = [(c.key, str(zip_path), cfg_dict) for c in ta_cfgs]
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                ta_rows = list(ex.map(_worker_tier_a, tasks_ta))
            el = time.perf_counter() - t2
            save_json(p_ta, {"n_configs": len(ta_rows), "elapsed_sec": float(el), "configs": ta_rows})
            print(f"  Stage 2 complete in {el:.1f}s ({el/60.0:.2f} min) -> {p_ta}")
        else:
            print(f"  [Resume] Stage 2 already checkpointed at {p_ta}")

    # ------------------------------------------------------------------
    # Stage 3: Tier B-Guided (48c + 12c 3-seed + B2 multi-round + B0 standalone) + Tier C + RQ3 Neural
    # ------------------------------------------------------------------
    if "3" in stages:
        neural_workers = max(1, args.workers // 2)  # each worker uses 2 Torch threads -> exact args.workers cap!
        neural_keys: list[str] = []
        for patches in cfg_dict["neural_patches"].values():
            for p in patches:
                for basis in ("X", "Z"):
                    for r in cfg_dict["neural_rounds"]:
                        neural_keys.append(f"{p}/{basis}/r{r:02d}")
        assert len(neural_keys) == 48

        multiseed_keys: set[str] = set()
        for patches in cfg_dict["multiseed_core_patches"].values():
            for p in patches:
                for basis in ("X", "Z"):
                    for r in cfg_dict["multiseed_core_rounds"]:
                        multiseed_keys.add(f"{p}/{basis}/r{r:02d}")
        assert len(multiseed_keys) == 12

        p_bc = out_dir / "stage3a_tier_bc_48.json"
        p_b2 = out_dir / "stage3b_tier_b2_multiround.json"
        p_b0 = out_dir / "stage3c_tier_b0_standalone.json"
        p_rq3_n = out_dir / "stage3d_rq3_neural_lopo.json"

        ckpts_r0 = None
        if not p_bc.exists() or not p_b2.exists() or not p_rq3_n.exists():
            print("[Stage 3] Pretraining 6 paired R=10 synthetic-twin GapGuidedCoGRU checkpoints (Rung 0)...")
            ckpts_r0 = _pretrain_6_paired_checkpoints(zip_path, cfg_dict, False, False, "Rung0_WordBlind")

        if not p_bc.exists():
            assert ckpts_r0 is not None
            t3a = time.perf_counter()
            print(f"[Stage 3a] Running Tier B-Guided & Tier C1/C2 across 48 configs (24 core x 10 splits, 24 outer x 5 splits, 12c 3-seed, {neural_workers}w x 2t)...")
            core_patches = set(cfg_dict["neural_core_patches"])
            tasks_bc = []
            for k in neural_keys:
                p_name, basis, _ = k.split("/")
                d = int(p_name.split("_")[0][1:])
                seeds = list(cfg_dict["neural_multiseeds"]) if k in multiseed_keys else [int(cfg_dict["neural_primary_seed"])]
                sp_list = list(cfg_dict["neural_splits_core"]) if p_name in core_patches else list(cfg_dict["neural_splits_outer"])
                tasks_bc.append((k, str(zip_path), cfg_dict, ckpts_r0[(d, basis)], seeds, sp_list))
            with ProcessPoolExecutor(max_workers=neural_workers) as ex:
                bc_rows = list(ex.map(_worker_tier_bc_config, tasks_bc))
            el = time.perf_counter() - t3a
            save_json(p_bc, {"n_configs": len(bc_rows), "elapsed_sec": float(el), "configs": bc_rows})
            print(f"  Stage 3a complete in {el:.1f}s ({el/60.0:.2f} min) -> {p_bc}")
        else:
            print(f"  [Resume] Stage 3a already checkpointed at {p_bc}")

        if not p_b2.exists():
            assert ckpts_r0 is not None
            t3b = time.perf_counter()
            print("[Stage 3b] Running Tier B2 multi-round per-patch fine-tuning (S1 vs S5_lopo_25k vs S45_lso)...")
            os.environ["OMP_NUM_THREADS"] = str(min(4, args.workers))
            torch.set_num_threads(min(4, args.workers))
            b2_rows = []
            b2_patches = [("d3_at_q4_5", 3), ("d5_at_q6_5", 5), ("d7_at_q6_7", 7)]
            with WillowArchive(zip_path) as arc:
                for p_name, d in b2_patches:
                    for basis in ("X", "Z"):
                        bundles = []
                        split_specs = {
                            sn: build_split_indices(sn) for sn in ("S1_even_odd", "S45_lso", "S5_lopo_25k")
                        }
                        # Load 4 durations R in {10, 30, 50, 90}
                        phys0 = None
                        for r in cfg_dict["neural_rounds"]:
                            cfg = arc.get_config(f"{p_name}/{basis}/r{r:02d}")
                            circ_id = arc.read_ideal_circuit(cfg)
                            circ_si = arc.read_si1000_circuit(cfg)
                            sw = parse_sweep_blocks(arc.read_sweep_bits(cfg))
                            det_u8 = arc.read_detection_events(cfg, bit_packed=False)
                            det_p = arc.read_detection_events(cfg, bit_packed=True)
                            obs = arc.read_obs_actual(cfg)
                            phys = analyze_circuit_physics(circ_id, sw["words"], d)
                            if phys0 is None:
                                phys0 = phys
                            gf = compute_complementary_gap_features(
                                circ_si, det_p, det_u8, use_correlations_for_vote=True
                            )
                            d_seq, ex = build_slice_features_u8(det_u8, phys, include_raw_ancilla=False, include_frame=False)
                            # Canonical pair keys (min(w, ~w)) for 0% cross-duration word overlap at d=3 (Opus P1-5)
                            pair_keys = [
                                min(tuple(sw["words"][b].tolist()), tuple((1 - sw["words"][b]).tolist()))
                                for b in range(10)
                            ]
                            bundles.append(
                                {
                                    "config": cfg.key,
                                    "rounds": r,
                                    "d_seq_u8": d_seq,
                                    "extra_u8": ex,
                                    "gap_f32": gf["gap_signed"],
                                    "corr_u8": gf["pred_corr"],
                                    "obs_u8": obs,
                                    "block_pair_keys": pair_keys,
                                }
                            )
                        assert phys0 is not None
                        adj = build_spatial_adjacency(phys0.ancilla_coords)
                        sp_results = {}
                        filtered_word_overlap_shots = 0
                        for sn, sp in split_specs.items():
                            for b in bundles:
                                b["train_folds"] = []
                                b["val_folds"] = []
                                b["test_folds"] = [f.test_idx for f in sp.folds]
                            for f_idx, fold in enumerate(sp.folds):
                                # Collect all held-out test canonical word pairs across all 4 durations in this fold
                                te_keys: set[tuple[int, ...]] = set()
                                if sn == "S5_lopo_25k":
                                    te_blks = set((fold.test_idx // 5000).tolist())
                                    for b in bundles:
                                        for tb in te_blks:
                                            te_keys.add(b["block_pair_keys"][tb])
                                for b in bundles:
                                    if sn == "S5_lopo_25k" and te_keys:
                                        tr_keep = np.array(
                                            [b["block_pair_keys"][int(i // 5000)] not in te_keys for i in fold.train_idx],
                                            dtype=bool,
                                        )
                                        va_keep = np.array(
                                            [b["block_pair_keys"][int(i // 5000)] not in te_keys for i in fold.val_idx],
                                            dtype=bool,
                                        )
                                        filtered_word_overlap_shots += int(np.sum(~tr_keep)) + int(np.sum(~va_keep))
                                        b["train_folds"].append(fold.train_idx[tr_keep])
                                        b["val_folds"].append(fold.val_idx[va_keep])
                                    else:
                                        b["train_folds"].append(fold.train_idx)
                                        b["val_folds"].append(fold.val_idx)
                            oofs = [np.zeros(50000, dtype=np.uint8) for _ in bundles]
                            for f_idx, fold in enumerate(sp.folds):
                                fold_preds = finetune_and_eval_co_gru_multiround(
                                    ckpts_r0[(d, basis)], phys0.n_ancillas, adj, bundles, f_idx,
                                    has_raw=False, has_frame=False, seed=int(cfg_dict["neural_primary_seed"]),
                                    steps=int(cfg_dict["b2_finetune_steps"]), batch_size=int(cfg_dict["batch_size"]),
                                    hidden_dim=int(cfg_dict["hidden_dim"]),
                                )
                                for bi, pr in enumerate(fold_preds):
                                    oofs[bi][fold.test_idx] = pr
                            sp_results[sn] = {}
                            for bi, b in enumerate(bundles):
                                err = (oofs[bi] != b["obs_u8"]).astype(np.int32)
                                sp_results[sn][f"r{b['rounds']:02d}"] = {
                                    "ler": float(np.mean(err)),
                                    "n_errors": int(np.sum(err)),
                                    "pair_errors": [int(x) for x in np.sum(err.reshape(5, 10000), axis=1)],
                                    "block_errors": [int(x) for x in np.sum(err.reshape(10, 5000), axis=1)],
                                }
                        b2_rows.append(
                            {
                                "patch": p_name,
                                "distance": d,
                                "basis": basis,
                                "filtered_cross_duration_word_overlap_shots": filtered_word_overlap_shots,
                                "splits": sp_results,
                            }
                        )
            el = time.perf_counter() - t3b
            save_json(p_b2, {"elapsed_sec": float(el), "patch_bases": b2_rows})
            print(f"  Stage 3b complete in {el:.1f}s ({el/60.0:.2f} min) -> {p_b2}")
        else:
            print(f"  [Resume] Stage 3b already checkpointed at {p_b2}")

        if not p_b0.exists():
            t3c = time.perf_counter()
            print("[Stage 3c] Running Tier B0 pure standalone GRU+Aux on d=3 (R in {10, 30, 50})...")
            os.environ["OMP_NUM_THREADS"] = str(min(4, args.workers))
            torch.set_num_threads(min(4, args.workers))
            b0_rows = []
            b0_splits = {sn: build_split_indices(sn) for sn in ("S1_even_odd", "S45_lso", "S5_lopo_25k")}
            with WillowArchive(zip_path) as arc:
                for p_name in cfg_dict["b0_standalone_patches"]:
                    for basis in ("X", "Z"):
                        for r in cfg_dict["b0_standalone_rounds"]:
                            cfg = arc.get_config(f"{p_name}/{basis}/r{r:02d}")
                            circ_id = arc.read_ideal_circuit(cfg)
                            circ_si = arc.read_si1000_circuit(cfg)
                            sw = parse_sweep_blocks(arc.read_sweep_bits(cfg))
                            det_u8 = arc.read_detection_events(cfg, bit_packed=False)
                            obs = arc.read_obs_actual(cfg)
                            phys = analyze_circuit_physics(circ_id, sw["words"], 3)
                            adj = build_spatial_adjacency(phys.ancilla_coords)
                            hw_d, _ = build_slice_features_u8(det_u8, phys)
                            # Pretrain twin for this circuit
                            rng_w = np.random.default_rng(25000 + r)
                            wp = rng_w.integers(0, 2, size=(5, 9), dtype=np.uint8)
                            w10 = np.zeros((10, 9), dtype=np.uint8)
                            w10[0::2], w10[1::2] = wp, 1 - wp
                            tw = sample_asymmetric_twin(
                                circ_id, circ_si, phys, w10, shots_per_block=12000, seed=25000 + r
                            )
                            tw_d, _ = build_slice_features_u8(tw["detection_events"], phys)
                            sp_folds = {
                                sn: [(f.train_idx, f.val_idx, f.test_idx) for f in sp.folds]
                                for sn, sp in b0_splits.items()
                            }
                            preds_map = pretrain_and_finetune_standalone_b0(
                                tw_d, tw["obs_actual"], hw_d, obs, phys.n_ancillas, adj,
                                sp_folds, seed=int(cfg_dict["neural_primary_seed"]),
                                pretrain_steps=500, ft_steps=250, batch_size=512,
                            )
                            out_sp = {}
                            for sn, pr in preds_map.items():
                                e = (pr != obs).astype(np.int32)
                                out_sp[sn] = {
                                    "ler": float(np.mean(e)),
                                    "n_errors": int(np.sum(e)),
                                    "pair_errors": [int(x) for x in np.sum(e.reshape(5, 10000), axis=1)],
                                }
                            b0_rows.append({"config": cfg.key, "patch": p_name, "basis": basis, "rounds": r, "splits": out_sp})
            el = time.perf_counter() - t3c
            save_json(p_b0, {"elapsed_sec": float(el), "configs": b0_rows})
            print(f"  Stage 3c complete in {el:.1f}s ({el/60.0:.2f} min) -> {p_b0}")
        else:
            print(f"  [Resume] Stage 3c already checkpointed at {p_b0}")

        if not p_rq3_n.exists():
            assert ckpts_r0 is not None
            t3d = time.perf_counter()
            print("[Stage 3d] Running RQ3 3-rung neural calibration (Word-Blind vs Raw-Ancilla vs Frame) under LOPO...")
            ckpts_r1 = _pretrain_6_paired_checkpoints(zip_path, cfg_dict, True, False, "Rung1_RawAncilla")
            ckpts_r2f = _pretrain_6_paired_checkpoints(zip_path, cfg_dict, False, True, "Rung2_FrameOnly")
            ckpts_r2rf = _pretrain_6_paired_checkpoints(zip_path, cfg_dict, True, True, "Rung2_RawPlusFrame")

            # Run on core 24 configs (1 representative patch per distance x 2 bases x 4 rounds = 24 configs!)
            rq3_keys = []
            for p_name in ("d3_at_q4_5", "d5_at_q6_5", "d7_at_q6_7"):
                for basis in ("X", "Z"):
                    for r in cfg_dict["rq3_neural_rounds"]:
                        rq3_keys.append(f"{p_name}/{basis}/r{r:02d}")
            tasks_rq3 = []
            for k in rq3_keys:
                p_name, basis, _ = k.split("/")
                d = int(p_name.split("_")[0][1:])
                init_map = {
                    "rung0_word_blind": ckpts_r0[(d, basis)],
                    "rung1_raw_ancilla": ckpts_r1[(d, basis)],
                    "rung2_frame_only": ckpts_r2f[(d, basis)],
                    "rung2_raw_plus_frame": ckpts_r2rf[(d, basis)],
                }
                tasks_rq3.append((k, str(zip_path), cfg_dict, init_map))
            with ProcessPoolExecutor(max_workers=neural_workers) as ex:
                rq3_rows = list(ex.map(_worker_rq3_neural, tasks_rq3))
            el = time.perf_counter() - t3d
            save_json(p_rq3_n, {"n_configs": len(rq3_rows), "elapsed_sec": float(el), "configs": rq3_rows})
            print(f"  Stage 3d complete in {el:.1f}s ({el/60.0:.2f} min) -> {p_rq3_n}")
        else:
            print(f"  [Resume] Stage 3d already checkpointed at {p_rq3_n}")

    print(f"=== MAIN STUDY COMPLETE ({time.perf_counter() - t_all:.1f}s total wall time) ===")


if __name__ == "__main__":
    main()
