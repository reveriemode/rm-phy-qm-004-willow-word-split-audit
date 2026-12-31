"""Frozen Gate-4 statistical analyzer -> results/main/analysis_summary.json (RFC-8259 strict).

Computes:
  - Family 1 (H1): Exact 10,000-draw word re-randomization tests across d=3, 5, 7 for static
    marginals, alternating marginals (TOST), time-like static S & alt A, Round-0, plus
    readout/reset (DeltaR, DeltaT) separation, r01 out-of-sample cross-check, within-qubit
    cross-role regression, exponential decay lambda_a, chronology autocorrelation, burst cut,
    equal-lag variance decomposition, and held-out LOPO ancilla word-probe bits/shot.
  - Family 2a & 2b (H2a superiority & H2b TOST equivalence): Exact Binomial MLE per-cycle eps
    and Lambda (plus WLS >= 5 SE check), paired log-ratio bootstraps (B=10,000) across all
    decoder tiers and splits (S0-50k, S0-25k, S1, S2, S3, S4, LSO, S5-25k, S5-40k, S5-Nested,
    S6-Chrono vs S6-NonChrono, Midpoint Pair-2 straddle), and seed-variance-inflated CIs.
  - Family 3 (H3 / RQ3): 3-rung leak-free LOPO calibration gains (Word-Blind vs Raw-Ancilla
    vs Stabilizer-Frame add-on) across DEM and neural Co-GRU decoders."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from willow_word_audit.rq1_physics import exact_word_rerandomization_test
from willow_word_audit.stats import (
    fit_binomial_mle_ler,
    holm_bonferroni,
    paired_log_ratio_bootstrap,
    save_json,
    webb6_wild_cluster_bootstrap,
)


def _fit_decay_lambda(t_vals: list[int], beta_vals: list[float]) -> dict[str, float]:
    """Fit C(t) = C(1) * lambda^(t-1) over t >= 1 where beta > 0 (weighted by decay signal)."""
    ts = np.asarray(t_vals, dtype=np.float64)
    bs = np.asarray(beta_vals, dtype=np.float64)
    # Use rounds t in [1, 20] with positive signal
    mask = (ts >= 1) & (ts <= 20) & (bs > 1e-4)
    if int(np.sum(mask)) < 3:
        return {"c1_pp": 0.0, "lambda": 0.0, "rho_per_round": 0.5, "half_life_rounds": 0.0}
    x = ts[mask] - 1.0
    y = np.log(bs[mask])
    # Weighted OLS by bs[mask]^2 (variance-stabilized on log scale)
    w = bs[mask] ** 2
    sw = float(np.sum(w))
    sx = float(np.sum(w * x))
    sy = float(np.sum(w * y))
    sxx = float(np.sum(w * x * x))
    sxy = float(np.sum(w * x * y))
    denom = max(1e-12, sw * sxx - sx * sx)
    slope = (sw * sxy - sx * sy) / denom
    intercept = (sy - slope * sx) / sw
    lam = float(np.clip(math.exp(slope), 0.1, 0.999))
    rho = 0.5 * (1.0 - lam)
    hl = float(-math.log(2.0) / math.log(lam)) if lam < 0.999 else 999.0
    return {
        "c1_pp": float(100.0 * math.exp(intercept)),
        "lambda": lam,
        "rho_per_round": float(rho),
        "half_life_rounds": hl,
    }


def _aggregate_rq1(rq1_data: dict, r01_data: dict, cfg_dict: dict) -> dict[str, object]:
    rows = rq1_data["configs"]
    r01_rows = r01_data["configs"]
    n_draws = int(cfg_dict["n_rerand_draws"])
    m_st = float(cfg_dict["h1_static_margin_pp"])
    m_alt = float(cfg_dict["h1_alt_tost_margin_pp"])

    by_d: dict[str, dict[str, object]] = {}
    fam1_raw_p: dict[str, float] = {}
    fam1_alt_tost_p: dict[str, float] = {}

    for d in (3, 5, 7):
        sub = [r for r in rows if r["distance"] == d]
        p_full = [r["full"]["boundary_payload"] for r in sub]
        p_cut = [r["burst_cut"]["boundary_payload"] for r in sub]

        rr_st = exact_word_rerandomization_test(
            p_full, channel="dY_r1_10", target_mask_key="m_st_all", margin_pp=m_st, n_draws=n_draws, seed=30100 + d
        )
        rr_st_cut = exact_word_rerandomization_test(
            p_cut, channel="dY_r1_10", target_mask_key="m_st_all", margin_pp=m_st, n_draws=n_draws, seed=30200 + d
        )
        rr_alt = exact_word_rerandomization_test(
            p_full, channel="dY_r1_10", target_mask_key="m_alt", margin_pp=m_alt, n_draws=n_draws, seed=30300 + d
        )
        rr_tl_st = exact_word_rerandomization_test(
            p_full, channel="dY_tl_st", target_mask_key="m_st_all", margin_pp=0.05, n_draws=n_draws, seed=30400 + d
        )
        rr_tl_alt = exact_word_rerandomization_test(
            p_full, channel="dY_tl_alt", target_mask_key="m_alt", margin_pp=0.05, n_draws=n_draws, seed=30500 + d
        )
        rr_r0 = exact_word_rerandomization_test(
            p_full, channel="dY_r0", target_mask_key="m_comm", margin_pp=m_st, n_draws=n_draws, seed=30600 + d
        )

        # Readout DeltaR vs Reset DeltaT decomposition from time-like S & A (Opus P0-2)
        s_pp = rr_tl_st["obs_beta_pp"]
        a_pp = rr_tl_alt["obs_beta_pp"]
        delta_r_pp = 0.5 * (s_pp + a_pp)
        delta_t_pp = 0.5 * (s_pp - a_pp)

        # Window-by-window weighted pooled beta_static and beta_alt_marg
        win_summary = {}
        for wn in ("r0", "r1_10", "r11_30", "r31_100", "r101_end", "bulk_all", "terminal"):
            ns, ds = 0.0, 0.0
            nw2, dw2, nw4, dw4 = 0.0, 0.0, 0.0, 0.0
            na, da = 0.0, 0.0
            ntls, dtls, ntla, dtla = 0.0, 0.0, 0.0, 0.0
            for r in sub:
                bw = r["full"]["beta_by_window"].get(wn)
                if bw is None:
                    continue
                ns += bw["num_static"]
                ds += bw["den_static"]
                nw2 += bw["num_static_w2"]
                dw2 += bw["den_static_w2"]
                nw4 += bw["num_static_w4"]
                dw4 += bw["den_static_w4"]
                na += bw["num_alt_marg"]
                da += bw["den_alt_marg"]
                ntls += bw["num_tl_static"]
                dtls += bw["den_tl_static"]
                ntla += bw["num_tl_alt"]
                dtla += bw["den_tl_alt"]
            win_summary[wn] = {
                "beta_static_pp": 100.0 * ns / ds if ds > 0 else 0.0,
                "beta_static_w2_pp": 100.0 * nw2 / dw2 if dw2 > 0 else 0.0,
                "beta_static_w4_pp": 100.0 * nw4 / dw4 if dw4 > 0 else 0.0,
                "beta_alt_marg_pp": 100.0 * na / da if da > 0 else 0.0,
                "beta_tl_static_pp": 100.0 * ntls / dtls if dtls > 0 else 0.0,
                "beta_tl_alt_pp": 100.0 * ntla / dtla if dtla > 0 else 0.0,
            }

        # Mean decay curve over t = 0..30 across configs with R >= 30
        long_sub = [r for r in sub if r["rounds"] >= 30]
        t_axis = list(range(31))
        st_curve = [float(np.mean([r["full"]["decay_curve"]["beta_static"][t] for r in long_sub])) for t in t_axis]
        alt_curve = [float(np.mean([r["full"]["decay_curve"]["beta_alt_marg"][t] for r in long_sub])) for t in t_axis]
        decay_fit = _fit_decay_lambda(t_axis, st_curve)

        # Label-free raw measurement fade curve (averaged across R >= 50 configs)
        fade_sub = [r for r in sub if r["rounds"] >= 50 and r["raw_measurement_fade"] is not None]
        fade_lags = [1, 2, 3, 4, 6, 8, 10, 15, 20, 30]
        fade_agg = {"lags": fade_lags, "comm_static": [], "comm_alt": [], "rand_all": []}
        for lag in fade_lags:
            vs, va, vr = [], [], []
            for r in fade_sub:
                fm = r["raw_measurement_fade"]
                if lag in fm["lags"]:
                    idx_l = fm["lags"].index(lag)
                    vs.append(fm["comm_static"][idx_l])
                    va.append(fm["comm_alt"][idx_l])
                    vr.append(fm["rand_all"][idx_l])
            fade_agg["comm_static"].append(float(np.mean(vs)) if vs else 0.0)
            fade_agg["comm_alt"].append(float(np.mean(va)) if va else 0.0)
            fade_agg["rand_all"].append(float(np.mean(vr)) if vr else 0.0)

        # Equal-lag variance decomposition: ratio of means (zero Jensen bias, Neon P0-2!)
        eq_agg = {}
        for tag in (
            "early_static",
            "early_alt",
            "early_rand",
            "bulk_parity_static",
            "bulk_parity_alt",
            "bulk_parity_rand",
            "bulk_collapsed_static",
            "r0_comm",
        ):
            vals = [r["full"]["equal_lag_decomp"][tag] for r in sub if tag in r["full"]["equal_lag_decomp"]]
            if not vals:
                continue
            m_int = float(np.mean([v["jn_int"] for v in vals]))
            m_int_no0 = float(np.mean([v["jn_int_no0"] for v in vals]))
            m_comp = float(np.mean([v["jn_comp"] for v in vals]))
            m_pair = float(np.mean([v["jn_pair"] for v in vals]))
            s_comp = float(np.mean([v["sigma2_comp"] for v in vals]))
            s_stab = float(np.mean([v["sigma2_stab"] for v in vals]))
            v_sys = float(np.mean([v["v_sys_blocks"] for v in vals]))
            v_dr = float(np.mean([v["v_drift_blocks"] for v in vals]))
            eq_agg[tag] = {
                "mean_jn_int": m_int,
                "mean_jn_int_no0": m_int_no0,
                "mean_jn_comp": m_comp,
                "mean_jn_pair": m_pair,
                "ratio_pair_over_int": float(m_pair / max(m_int, 1e-12)),
                "ratio_pair_over_int_no0": float(m_pair / max(m_int_no0, 1e-12)),
                "ratio_comp_over_int": float(m_comp / max(m_int, 1e-12)),
                "ratio_pair_over_comp": float(m_pair / max(m_comp, 1e-12)),
                "trim10_ratio_pair_over_int": float(
                    np.mean([v["trim10_z2_pair"] for v in vals])
                    / max(float(np.mean([v["trim10_z2_int"] for v in vals])), 1e-12)
                ),
                "mean_sigma2_comp": s_comp,
                "mean_sigma2_stab": s_stab,
                "mean_v_sys_blocks": v_sys,
                "mean_v_drift_blocks": v_dr,
                "word_share_of_sys_blocks": float(((8.0 / 9.0) * s_stab + (10.0 / 9.0) * s_comp) / max(abs(v_sys), 1e-12)),
                "stab_share_of_sys_blocks": float(((8.0 / 9.0) * s_stab) / max(abs(v_sys), 1e-12)),
                "drift_share_of_sys_blocks": float(v_dr / max(abs(v_sys), 1e-12)),
            }

        # Chronology & burst summary
        chron_agg = {}
        for lag_k in sub[0]["chronology_autocorr"]:
            chron_agg[lag_k] = float(np.mean([r["chronology_autocorr"][lag_k] for r in sub]))

        # Held-out LOPO per-ancilla word probe summary
        probe_agg = {}
        for pk in sub[0]["heldout_ancilla_probe"]:
            probe_agg[pk] = float(np.mean([r["heldout_ancilla_probe"][pk] for r in sub]))

        # Shipped decoder block-LER variance & logical bias b_log
        ship_agg = {}
        for pw in (
            "correlated_matching_decoder_with_si1000_prior",
            "correlated_matching_decoder_with_rl_optimized_prior",
            "libra_decoder_with_rl_optimized_prior",
        ):
            svals = [r["shipped_decoders"][pw] for r in sub if pw in r["shipped_decoders"]]
            if not svals:
                continue
            mi = float(np.mean([v["jn_int"] for v in svals]))
            mc = float(np.mean([v["jn_comp"] for v in svals]))
            mp = float(np.mean([v["jn_pair"] for v in svals]))
            ship_agg[pw] = {
                "mean_ler": float(np.mean([v["overall_ler"] for v in svals])),
                "mean_logical_bias_b_log_pp": 100.0 * float(np.mean([v["logical_bias_b_log"] for v in svals])),
                "ratio_pair_over_int": float(mp / max(mi, 1e-12)),
                "ratio_comp_over_int": float(mc / max(mi, 1e-12)),
            }

        # Patch-level Webb 6-point cluster summary for d=3 (9 patches) and per-patch values for d=5 (4 patches)
        by_patch = defaultdict(list)
        for r in sub:
            by_patch[r["patch"]].append(100.0 * r["full"]["beta_by_window"]["r1_10"]["beta_static"])
        patch_means = {p: float(np.mean(vs)) for p, vs in sorted(by_patch.items())}
        webb_d = (
            webb6_wild_cluster_bootstrap(
                np.array(list(patch_means.values())), null_margin=m_st, n_boot=int(cfg_dict["n_boot"]), seed=31000 + d
            )
            if len(patch_means) >= 4
            else None
        )

        # Leave-one-config-out influence check on beta_static (Opus P1-8)
        all_num = sum(r["full"]["beta_by_window"]["r1_10"]["num_static"] for r in sub)
        all_den = sum(r["full"]["beta_by_window"]["r1_10"]["den_static"] for r in sub)
        loco_betas = [
            100.0
            * (all_num - r["full"]["beta_by_window"]["r1_10"]["num_static"])
            / max(1e-9, all_den - r["full"]["beta_by_window"]["r1_10"]["den_static"])
            for r in sub
        ]

        fam1_raw_p[f"d{d}_static_gt_margin"] = rr_st["p_gt_margin"]
        fam1_alt_tost_p[f"d{d}_alt_marg_tost"] = rr_alt["p_tost"]

        by_d[str(d)] = {
            "n_configs": len(sub),
            "rerand_static_r1_10_full": rr_st,
            "rerand_static_r1_10_burst_cut": rr_st_cut,
            "rerand_alt_marg_r1_10": rr_alt,
            "rerand_tl_static_S": rr_tl_st,
            "rerand_tl_alt_A": rr_tl_alt,
            "rerand_r0_comm": rr_r0,
            "readout_reset_separation_pp": {
                "S_static_tl_pp": float(s_pp),
                "A_alt_tl_pp": float(a_pp),
                "DeltaR_from_SA_pp": float(delta_r_pp),
                "DeltaT_from_SA_pp": float(delta_t_pp),
                "DeltaR_from_r0_pp": float(rr_r0["obs_beta_pp"]),
            },
            "windows": win_summary,
            "decay_curve_r30plus": {"t": t_axis, "beta_static_pp": [100.0 * x for x in st_curve], "beta_alt_marg_pp": [100.0 * x for x in alt_curve]},
            "decay_fit": decay_fit,
            "raw_measurement_fade": fade_agg,
            "equal_lag_decomp": eq_agg,
            "chronology_autocorr": chron_agg,
            "mean_burst_cut_fraction": float(np.mean([r["burst_cut_fraction"] for r in sub])),
            "heldout_ancilla_probe": probe_agg,
            "shipped_decoders": ship_agg,
            "patch_means_beta_static_pp": patch_means,
            "webb6_patch_cluster": webb_d,
            "loco_beta_static_pp_range": [float(min(loco_betas)), float(max(loco_betas))],
        }

    # Independent r01 out-of-sample readout calibrator predicting Main-Study per-qubit static contrast (Opus P1-9)
    r01_by_q: dict[tuple[int, int], list[tuple[float, float]]] = defaultdict(list)
    for r in r01_rows:
        for pa in r["full"]["per_ancilla"]:
            if pa["dy_den"] > 0 and pa["class"] in ("static_w2", "static_w4", "alt_w4"):
                q = (int(pa["coord"][0]), int(pa["coord"][1]))
                r01_by_q[q].append((pa["beta_r0"] * pa["dy_den"], pa["dy_den"]))
    r01_q_deltaR = {q: sum(a for a, _ in vs) / sum(w for _, w in vs) for q, vs in r01_by_q.items()}

    # Within-qubit cross-role table across the 364 Main-Study configs (Opus P1-1):
    # group every physical ancilla coordinate by role ('static', 'alt', 'rand')
    q_role_num: dict[tuple[tuple[int, int], str], float] = defaultdict(float)
    q_role_den: dict[tuple[tuple[int, int], str], float] = defaultdict(float)
    for r in rows:
        for pa in r["full"]["per_ancilla"]:
            q = (int(pa["coord"][0]), int(pa["coord"][1]))
            cls = pa["class"]
            role = "static" if cls in ("static_w2", "static_w4") else ("alt" if cls == "alt_w4" else "rand")
            if pa["dy_den"] > 0:
                q_role_num[(q, role)] += pa["beta_r1_10"] * pa["dy_den"]
                q_role_den[(q, role)] += pa["dy_den"]

    # Correlate out-of-sample r01 DeltaR_q against Main-Study static beta_r1_10_q across shared physical qubits!
    xs_r01, ys_main_st = [], []
    same_q_st, same_q_alt = [], []
    for q, dr in sorted(r01_q_deltaR.items()):
        if q_role_den.get((q, "static"), 0.0) > 0:
            b_st = q_role_num[(q, "static")] / q_role_den[(q, "static")]
            xs_r01.append(100.0 * dr)
            ys_main_st.append(100.0 * b_st)
            if q_role_den.get((q, "alt"), 0.0) > 0:
                b_alt = q_role_num[(q, "alt")] / q_role_den[(q, "alt")]
                same_q_st.append(100.0 * b_st)
                same_q_alt.append(100.0 * b_alt)

    r01_corr = float(np.corrcoef(xs_r01, ys_main_st)[0, 1]) if len(xs_r01) >= 3 else 0.0
    r01_slope = float(np.cov(xs_r01, ys_main_st)[0, 1] / max(float(np.var(xs_r01, ddof=1)), 1e-12)) if len(xs_r01) >= 3 else 0.0

    return {
        "by_distance": by_d,
        "family1_holm_static_gt_margin": holm_bonferroni(fam1_raw_p),
        "family1_holm_alt_marg_tost": holm_bonferroni(fam1_alt_tost_p),
        "r01_out_of_sample_calibration": {
            "n_shared_physical_ancillas": len(xs_r01),
            "r01_mean_deltaR_pp": float(np.mean(xs_r01)) if xs_r01 else 0.0,
            "main_mean_static_beta_r1_10_pp": float(np.mean(ys_main_st)) if ys_main_st else 0.0,
            "pearson_r_r01_vs_main_static": r01_corr,
            "ols_slope_main_on_r01": r01_slope,
        },
        "within_qubit_role_control": {
            "n_qubits_in_both_static_and_alt_roles": len(same_q_st),
            "same_qubit_static_mean_pp": float(np.mean(same_q_st)) if same_q_st else 0.0,
            "same_qubit_alt_mean_pp": float(np.mean(same_q_alt)) if same_q_alt else 0.0,
        },
    }


def _aggregate_tier_a(ta_data: dict, cfg_dict: dict) -> dict[str, object]:
    rows = ta_data["configs"]
    margins = {int(k): float(v) for k, v in cfg_dict["margins_by_distance"].items()}
    modes = cfg_dict["tier_a_modes"]
    splits = cfg_dict["tier_a_splits"]
    n_boot = int(cfg_dict["n_boot"])

    # 1. Exact Binomial MLE per-cycle eps & Lambda across every mode & split (and shipped baselines!)
    eps_table: dict[str, dict[str, dict[str, object]]] = {}
    lambda_table: dict[str, dict[str, dict[str, float]]] = {}

    def _fit_eps_for_group(sub_rows: list[dict], get_k_n) -> dict[str, float]:
        # Group by (patch, basis) -> fit exact Binomial MLE -> average eps across (patch, basis)
        by_pb: dict[tuple[str, str], list[tuple[int, int, int]]] = defaultdict(list)
        for r in sub_rows:
            k_err, n_sh = get_k_n(r)
            by_pb[(r["patch"], r["basis"])].append((int(r["rounds"]), int(k_err), int(n_sh)))
        eps_mles, eps_wlss, f0_mles = [], [], []
        for pb, pts in sorted(by_pb.items()):
            pts.sort()
            rs = np.array([x[0] for x in pts])
            ks = np.array([x[1] for x in pts])
            ns = np.array([x[2] for x in pts])
            fit = fit_binomial_mle_ler(rs, ks, ns)
            eps_mles.append(fit["eps_mle"])
            eps_wlss.append(fit["eps_wls"])
            f0_mles.append(fit["f0_mle"])
        return {
            "eps_mle_mean": float(np.mean(eps_mles)),
            "eps_mle_sd": float(np.std(eps_mles, ddof=1)) if len(eps_mles) > 1 else 0.0,
            "eps_wls_mean": float(np.mean(eps_wlss)),
            "f0_mle_mean": float(np.mean(f0_mles)),
            "n_patch_bases": len(eps_mles),
        }

    # Baselines eps
    base_eps: dict[str, dict[str, dict[str, float]]] = {}
    for bk in ("mwpm_1p_si1000", "mwpm_2p_si1000", "shipped_corr_si1000", "shipped_corr_rl", "shipped_libra_rl"):
        base_eps[bk] = {}
        for d in (3, 5, 7):
            sub = [r for r in rows if r["distance"] == d and r["baselines"].get(bk) is not None]
            base_eps[bk][str(d)] = _fit_eps_for_group(
                sub, lambda r, b=bk: (r["baselines"][b]["n_errors"], r["baselines"][b]["n_shots"])
            )

    for mode in modes:
        eps_table[mode] = {}
        lambda_table[mode] = {}
        for sn in splits:
            eps_table[mode][sn] = {}
            for d in (3, 5, 7):
                sub = [r for r in rows if r["distance"] == d]
                eps_table[mode][sn][str(d)] = _fit_eps_for_group(
                    sub, lambda r, m=mode, s=sn: (r["modes"][m][s]["n_errors"], r["modes"][m][s]["n_shots"])
                )
            e3 = eps_table[mode][sn]["3"]["eps_mle_mean"]
            e5 = eps_table[mode][sn]["5"]["eps_mle_mean"]
            e7 = eps_table[mode][sn]["7"]["eps_mle_mean"]
            lambda_table[mode][sn] = {
                "lambda_3_to_5": float(e3 / max(e5, 1e-12)),
                "lambda_5_to_7": float(e5 / max(e7, 1e-12)),
            }

    # 2. Paired S5_lopo_25k vs S1_even_odd, S5 vs LSO, LSO vs S1, S6_chrono vs S6_nonchrono, and R=10 short-depth
    split_contrasts: dict[str, dict[str, dict[str, object]]] = {}
    for mode in modes:
        split_contrasts[mode] = {}
        for d in (3, 5, 7):
            sub = [r for r in rows if r["distance"] == d]
            e_s5 = np.array([r["modes"][mode]["S5_lopo_25k"]["pair_errors"] for r in sub], dtype=np.float64)
            e_s1 = np.array([r["modes"][mode]["S1_even_odd"]["pair_errors"] for r in sub], dtype=np.float64)
            e_s0_25 = np.array([r["modes"][mode]["S0_25k"]["pair_errors"] for r in sub], dtype=np.float64)
            e_s0_50 = np.array([r["modes"][mode]["S0_50k"]["pair_errors"] for r in sub], dtype=np.float64)
            e_s2 = np.array([r["modes"][mode]["S2_random_perm"]["pair_errors"] for r in sub], dtype=np.float64)
            e_s3 = np.array([r["modes"][mode]["S3_intra_block"]["pair_errors"] for r in sub], dtype=np.float64)
            e_s4 = np.array([r["modes"][mode]["S4_lco"]["pair_errors"] for r in sub], dtype=np.float64)
            e_lso = np.array([r["modes"][mode]["S45_lso"]["pair_errors"] for r in sub], dtype=np.float64)
            e_s5_40 = np.array([r["modes"][mode]["S5_lopo_40k"]["pair_errors"] for r in sub], dtype=np.float64)
            ns = np.full_like(e_s5, 10000.0)

            # Short-depth R=10 subset (where word lock is strongest per Opus P0-3!)
            sub_r10 = [r for r in sub if r["rounds"] == 10]
            e5_r10 = np.array([r["modes"][mode]["S5_lopo_25k"]["pair_errors"] for r in sub_r10], dtype=np.float64)
            e1_r10 = np.array([r["modes"][mode]["S1_even_odd"]["pair_errors"] for r in sub_r10], dtype=np.float64)
            ns_r10 = np.full_like(e5_r10, 10000.0)

            # S6-Chrono vs S6-NonChrono on identical 40k pairs {0,1,3,4}
            s6c_ler = float(np.mean([r["modes"][mode]["S6_chrono"]["ler"] for r in sub]))
            s6nc_ler = float(np.mean([r["modes"][mode]["S6_nonchrono"]["ler"] for r in sub]))
            mid_p2 = float(np.mean([r["modes"][mode]["S6_midpoint"]["pair2_straddle_ler"] for r in sub]))
            mid_disj = float(np.mean([r["modes"][mode]["S6_midpoint"]["disjoint_pairs_ler"] for r in sub]))

            # Contiguous 4-fold LSO sensitivity (blocks 1..8, excluding wrap-around {9,0} per Opus P1-3)
            lso_blk = np.array([r["modes"][mode]["S45_lso"]["block_errors"] for r in sub], dtype=np.float64)
            s5_blk = np.array([r["modes"][mode]["S5_lopo_25k"]["block_errors"] for r in sub], dtype=np.float64)
            lso_c4_ler = float(np.sum(lso_blk[:, 1:9]) / (len(sub) * 40000.0))
            s5_c4_ler = float(np.sum(s5_blk[:, 1:9]) / (len(sub) * 40000.0))

            split_contrasts[mode][str(d)] = {
                "all_rounds_s5_vs_s1": paired_log_ratio_bootstrap(e_s5, e_s1, ns, margins[d], n_boot, seed=40100 + d),
                "all_rounds_s5_vs_lso": paired_log_ratio_bootstrap(e_s5, e_lso, ns, margins[d], n_boot, seed=40200 + d),
                "all_rounds_lso_vs_s1": paired_log_ratio_bootstrap(e_lso, e_s1, ns, margins[d], n_boot, seed=40300 + d),
                "all_rounds_s1_vs_s0_25k": paired_log_ratio_bootstrap(e_s1, e_s0_25, ns, margins[d], n_boot, seed=40400 + d),
                "r10_s5_vs_s1": paired_log_ratio_bootstrap(e5_r10, e1_r10, ns_r10, margins[d], n_boot, seed=40500 + d),
                "lso_contig4_blocks1to8": {
                    "lso_ler": lso_c4_ler,
                    "s5_ler": s5_c4_ler,
                    "rel_diff_s5_vs_lso": float((s5_c4_ler - lso_c4_ler) / max(lso_c4_ler, 1e-12)),
                },
                "mean_ler_ladder": {
                    "S0_50k": float(np.sum(e_s0_50) / np.sum(ns)),
                    "S0_25k": float(np.sum(e_s0_25) / np.sum(ns)),
                    "S1_even_odd": float(np.sum(e_s1) / np.sum(ns)),
                    "S2_random_perm": float(np.sum(e_s2) / np.sum(ns)),
                    "S3_intra_block": float(np.sum(e_s3) / np.sum(ns)),
                    "S4_lco": float(np.sum(e_s4) / np.sum(ns)),
                    "S45_lso": float(np.sum(e_lso) / np.sum(ns)),
                    "S5_lopo_25k": float(np.sum(e_s5) / np.sum(ns)),
                    "S5_lopo_40k": float(np.sum(e_s5_40) / np.sum(ns)),
                    "S6_chrono_40k": s6c_ler,
                    "S6_nonchrono_40k": s6nc_ler,
                    "S6_midpoint_pair2_straddle": mid_p2,
                    "S6_midpoint_disjoint_pairs": mid_disj,
                },
                "mean_clipped_frac_s5": float(np.mean([r["modes"][mode]["S5_lopo_25k"]["clipped_frac"] for r in sub])),
            }

    # 3. RQ3 DEM LOPO comparison
    rq3_dem_agg = {}
    for d in (3, 5, 7):
        sub = [r for r in rows if r["distance"] == d and r.get("rq3_dem_lopo") is not None]
        if not sub:
            continue
        r0a = np.array([r["rq3_dem_lopo"]["rung0_word_blind_avg"]["pair_errors"] for r in sub], dtype=np.float64)
        r0p = np.array([r["rq3_dem_lopo"]["rung0_post_stratified"]["pair_errors"] for r in sub], dtype=np.float64)
        r1 = np.array([r["rq3_dem_lopo"]["rung1_raw_ancilla_dem"]["pair_errors"] for r in sub], dtype=np.float64)
        r2 = np.array([r["rq3_dem_lopo"]["rung2_stabilizer_frame_dem"]["pair_errors"] for r in sub], dtype=np.float64)
        ns = np.full_like(r0a, 10000.0)
        rq3_dem_agg[str(d)] = {
            "n_configs": len(sub),
            "rung0_avg_ler": float(np.sum(r0a) / np.sum(ns)),
            "rung0_post_strat_ler": float(np.sum(r0p) / np.sum(ns)),
            "rung1_raw_ancilla_ler": float(np.sum(r1) / np.sum(ns)),
            "rung2_frame_ler": float(np.sum(r2) / np.sum(ns)),
            "rung1_vs_rung0_boot": paired_log_ratio_bootstrap(r1, r0a, ns, margins[d], n_boot, seed=41000 + d),
            "rung2_vs_rung0_boot": paired_log_ratio_bootstrap(r2, r0a, ns, margins[d], n_boot, seed=41100 + d),
            "rung2_vs_rung1_boot": paired_log_ratio_bootstrap(r2, r1, ns, margins[d], n_boot, seed=41200 + d),
        }

    # 4. Shrinkage sweep summary
    shrink_agg = {}
    for d in (3, 5, 7):
        sub = [r for r in rows if r["distance"] == d and r.get("shrinkage_sweep")]
        shrink_agg[str(d)] = {}
        for lam in cfg_dict["tier_a_shrink_lambdas"]:
            lk = f"{lam:.2f}"
            l1 = float(np.mean([r["shrinkage_sweep"][lk]["S1_even_odd"]["ler"] for r in sub]))
            l5 = float(np.mean([r["shrinkage_sweep"][lk]["S5_lopo_25k"]["ler"] for r in sub]))
            shrink_agg[str(d)][lk] = {"S1_ler": l1, "S5_ler": l5, "rel_gap_pct": 100.0 * (l5 - l1) / max(l1, 1e-12)}

    # 5. Block-local 'drift-adaptive' DEM audit (Same-Block EO vs Same-Word Complement vs Adjacent-Pair Unseen)
    local_agg = {}
    for d in (3, 5, 7):
        sub = [r for r in rows if r["distance"] == d and r.get("local_adaptive") is not None]
        if not sub:
            continue
        eo_25 = float(np.mean([r["local_adaptive"]["same_block_eo_inner8_2500_ler"] for r in sub]))
        c_25 = float(np.mean([r["local_adaptive"]["same_word_complement_2500_ler"] for r in sub]))
        n_25 = float(np.mean([r["local_adaptive"]["adjacent_pair_unseen_2500_ler"] for r in sub]))
        c_50 = float(np.mean([r["local_adaptive"]["same_word_complement_5000_ler"] for r in sub]))
        n_50 = float(np.mean([r["local_adaptive"]["adjacent_pair_unseen_5000_ler"] for r in sub]))
        # Paired bootstrap over the 4 inner blocks grouped into 2 complement pairs + boundaries (use 5 pairs on full 50k EO vs comp, and 4 inner pairs on inner8!)
        # Exact paired bootstrap across blocks 1..8 grouped into 4 pair-boundary clusters (1,2), (3,4), (5,6), (7,8) -> reshape(4, 2) or 5-pair block sums
        b_eo = np.array([r["local_adaptive"]["same_block_eo_block_errors"] for r in sub], dtype=np.float64)
        b_c25 = np.array([r["local_adaptive"]["same_word_comp_2500_block_errors"] for r in sub], dtype=np.float64)
        b_n25 = np.array([r["local_adaptive"]["adjacent_pair_2500_block_errors"] for r in sub], dtype=np.float64)
        b_c50 = np.array([r["local_adaptive"]["same_word_comp_5000_block_errors"] for r in sub], dtype=np.float64)
        b_n50 = np.array([r["local_adaptive"]["adjacent_pair_5000_block_errors"] for r in sub], dtype=np.float64)
        # Group blocks 1..8 into 5 columns: pad? Better: use 5-pair arrays on inner8 by combining (1,2), (3,4), (5,6), (7,8), and block 0/9 excluded -> direct config-stratified 4-cluster bootstrap!
        rng_l = np.random.default_rng(43000 + d)
        c4_n25 = np.stack([b_n25[:, 1] + b_n25[:, 2], b_n25[:, 3] + b_n25[:, 4], b_n25[:, 5] + b_n25[:, 6], b_n25[:, 7] + b_n25[:, 8]], axis=1)
        c4_c25 = np.stack([b_c25[:, 1] + b_c25[:, 2], b_c25[:, 3] + b_c25[:, 4], b_c25[:, 5] + b_c25[:, 6], b_c25[:, 7] + b_c25[:, 8]], axis=1)
        c4_eo = np.stack([b_eo[:, 1] + b_eo[:, 2], b_eo[:, 3] + b_eo[:, 4], b_eo[:, 5] + b_eo[:, 6], b_eo[:, 7] + b_eo[:, 8]], axis=1)
        c4_n50 = np.stack([b_n50[:, 1] + b_n50[:, 2], b_n50[:, 3] + b_n50[:, 4], b_n50[:, 5] + b_n50[:, 6], b_n50[:, 7] + b_n50[:, 8]], axis=1)
        c4_c50 = np.stack([b_c50[:, 1] + b_c50[:, 2], b_c50[:, 3] + b_c50[:, 4], b_c50[:, 5] + b_c50[:, 6], b_c50[:, 7] + b_c50[:, 8]], axis=1)
        idx4 = rng_l.integers(0, 4, size=(n_boot, len(sub), 4))
        ci = np.arange(len(sub))[None, :, None]
        lr_25_n_vs_c = np.log(np.maximum(np.sum(c4_n25[ci, idx4], axis=(1, 2)), 1.0) / np.maximum(np.sum(c4_c25[ci, idx4], axis=(1, 2)), 1.0))
        lr_25_n_vs_eo = np.log(np.maximum(np.sum(c4_n25[ci, idx4], axis=(1, 2)), 1.0) / np.maximum(np.sum(c4_eo[ci, idx4], axis=(1, 2)), 1.0))
        lr_50_n_vs_c = np.log(np.maximum(np.sum(c4_n50[ci, idx4], axis=(1, 2)), 1.0) / np.maximum(np.sum(c4_c50[ci, idx4], axis=(1, 2)), 1.0))
        obs_25_nc = math.log(max(n_25, 1e-12) / max(c_25, 1e-12))
        obs_25_neo = math.log(max(n_25, 1e-12) / max(eo_25, 1e-12))
        obs_50_nc = math.log(max(n_50, 1e-12) / max(c_50, 1e-12))
        local_agg[str(d)] = {
            "n_configs": len(sub),
            "same_block_eo_2500_ler": eo_25,
            "same_word_complement_2500_ler": c_25,
            "adjacent_pair_unseen_2500_ler": n_25,
            "rel_diff_2500_unseen_vs_comp": float((n_25 - c_25) / max(c_25, 1e-12)),
            "rel_diff_2500_unseen_vs_eo": float((n_25 - eo_25) / max(eo_25, 1e-12)),
            "ci95_2500_unseen_vs_comp_log_ratio": [float(np.percentile(lr_25_n_vs_c, 2.5)), float(np.percentile(lr_25_n_vs_c, 97.5))],
            "p_gt0_2500_unseen_vs_comp": float((1 + np.sum((lr_25_n_vs_c - np.mean(lr_25_n_vs_c)) >= obs_25_nc)) / (n_boot + 1)),
            "p_gt0_2500_unseen_vs_eo": float((1 + np.sum((lr_25_n_vs_eo - np.mean(lr_25_n_vs_eo)) >= obs_25_neo)) / (n_boot + 1)),
            "same_word_complement_5000_ler": c_50,
            "adjacent_pair_unseen_5000_ler": n_50,
            "rel_diff_5000_unseen_vs_comp": float((n_50 - c_50) / max(c_50, 1e-12)),
            "ci95_5000_unseen_vs_comp_log_ratio": [float(np.percentile(lr_50_n_vs_c, 2.5)), float(np.percentile(lr_50_n_vs_c, 97.5))],
            "p_gt0_5000_unseen_vs_comp": float((1 + np.sum((lr_50_n_vs_c - np.mean(lr_50_n_vs_c)) >= obs_50_nc)) / (n_boot + 1)),
        }

    return {
        "baselines_eps": base_eps,
        "modes_eps": eps_table,
        "modes_lambda": lambda_table,
        "split_contrasts": split_contrasts,
        "local_adaptive": local_agg,
        "rq3_dem_lopo": rq3_dem_agg,
        "shrinkage_sweep": shrink_agg,
    }


def _aggregate_neural_and_rq3(
    bc_data: dict, b2_data: dict, b0_data: dict, rq3_n_data: dict, cfg_dict: dict
) -> dict[str, object]:
    bc_rows = bc_data["configs"]
    margins = {int(k): float(v) for k, v in cfg_dict["margins_by_distance"].items()}
    n_boot = int(cfg_dict["n_boot"])
    s0_key = str(cfg_dict["neural_primary_seed"])

    # Measure multi-seed variance on the 12-config 3-seed core per distance
    seed_var_by_d: dict[int, float] = {}
    for d in (3, 5, 7):
        core = [r for r in bc_rows if r["distance"] == d and len(r["tier_b_guided"]["S1_even_odd"]) == 3]
        etas = []
        for s in cfg_dict["neural_multiseeds"]:
            e5 = sum(r["tier_b_guided"]["S5_lopo_25k"][str(s)]["n_errors"] for r in core)
            e1 = sum(r["tier_b_guided"]["S1_even_odd"][str(s)]["n_errors"] for r in core)
            etas.append(math.log(max(e5, 1) / max(e1, 1)))
        seed_var_by_d[d] = float(np.var(etas, ddof=1)) if len(etas) > 1 else 0.0

    # Aggregate Tier B-Guided, C1_logistic, C2_mlp across all 48 configs
    tiers_bc: dict[str, dict[str, dict[str, object]]] = {}
    for tier in ("B_guided", "C1_logistic", "C2_mlp"):
        tiers_bc[tier] = {}
        for d in (3, 5, 7):
            sub = [r for r in bc_rows if r["distance"] == d]

            def _get_pe(r: dict, sn: str, t: str = tier) -> list[int]:
                if t == "B_guided":
                    return r["tier_b_guided"][sn][s0_key]["pair_errors"]
                return r["tier_c"][t][sn]["pair_errors"]

            def _get_ler(r: dict, sn: str, t: str = tier) -> float:
                if t == "B_guided":
                    return float(r["tier_b_guided"][sn][s0_key]["ler"])
                return float(r["tier_c"][t][sn]["ler"])

            e_s5 = np.array([_get_pe(r, "S5_lopo_25k") for r in sub], dtype=np.float64)
            e_s1 = np.array([_get_pe(r, "S1_even_odd") for r in sub], dtype=np.float64)
            e_s0 = np.array([_get_pe(r, "S0_25k") for r in sub], dtype=np.float64)
            e_s4 = np.array([_get_pe(r, "S4_lco") for r in sub], dtype=np.float64)
            e_lso = np.array([_get_pe(r, "S45_lso") for r in sub], dtype=np.float64)
            ns = np.full_like(e_s5, 10000.0)

            # Extended splits available on the 24-config representative core (100% d=7, 50% d=5, 33% d=3)
            sub_ext = [
                r for r in sub
                if ("S5_lopo_nested" in (r["tier_b_guided"] if tier == "B_guided" else r["tier_c"][tier]))
            ]
            e_s5n = np.array([_get_pe(r, "S5_lopo_nested") for r in sub_ext], dtype=np.float64)
            e_s1_ext = np.array([_get_pe(r, "S1_even_odd") for r in sub_ext], dtype=np.float64)
            e_s2_ext = np.array([_get_pe(r, "S2_random_perm") for r in sub_ext], dtype=np.float64)
            e_s3_ext = np.array([_get_pe(r, "S3_intra_block") for r in sub_ext], dtype=np.float64)
            ns_ext = np.full_like(e_s5n, 10000.0)

            s_add = seed_var_by_d[d] if tier == "B_guided" else 0.0
            # Fit Binomial MLE per-cycle eps on S1 vs S45_lso vs S5_lopo_25k (all 48 configs) + nested on core
            eps_by_sp = {}
            for sn in ("S1_even_odd", "S45_lso", "S5_lopo_25k"):
                by_pb = defaultdict(list)
                for r in sub:
                    err_cnt = sum(_get_pe(r, sn))
                    by_pb[(r["patch"], r["basis"])].append((int(r["rounds"]), err_cnt, 50000))
                emles = [
                    fit_binomial_mle_ler(
                        np.array([x[0] for x in pts]), np.array([x[1] for x in pts]), np.array([x[2] for x in pts])
                    )["eps_mle"]
                    for pts in by_pb.values()
                ]
                eps_by_sp[sn] = float(np.mean(emles))

            # Contiguous 4-fold LSO sensitivity (blocks 1..8, excluding wrap-around {9,0} per Opus P1-3)
            def _get_be(r: dict, sn: str, t: str = tier) -> list[int]:
                if t == "B_guided":
                    return r["tier_b_guided"][sn][s0_key]["block_errors"]
                return r["tier_c"][t][sn]["block_errors"]

            lso_b = np.array([_get_be(r, "S45_lso") for r in sub], dtype=np.float64)
            s5_b = np.array([_get_be(r, "S5_lopo_25k") for r in sub], dtype=np.float64)
            lso_c4_ler = float(np.sum(lso_b[:, 1:9]) / (len(sub) * 40000.0))
            s5_c4_ler = float(np.sum(s5_b[:, 1:9]) / (len(sub) * 40000.0))
            mean_flips_2p = float(
                np.mean([
                    (r["tier_b_guided"]["S5_lopo_25k"][s0_key].get("flips_vs_2p", 0) if tier == "B_guided"
                     else r["tier_c"][tier]["S5_lopo_25k"].get("flips_vs_2p", 0))
                    for r in sub
                ])
            )
            mean_flips_1p = float(
                np.mean([
                    (r["tier_b_guided"]["S5_lopo_25k"][s0_key].get("flips_vs_1p", 0) if tier == "B_guided"
                     else r["tier_c"][tier]["S5_lopo_25k"].get("flips_vs_1p", 0))
                    for r in sub
                ])
            )

            tiers_bc[tier][str(d)] = {
                "n_configs": len(sub),
                "n_configs_extended_splits": len(sub_ext),
                "mwpm_1p_ler": float(np.mean([r["baselines"]["mwpm_1p_si1000"] for r in sub])),
                "mwpm_2p_ler": float(np.mean([r["baselines"]["mwpm_2p_si1000"] for r in sub])),
                "shipped_corr_si1000_ler": float(np.mean([r["baselines"]["shipped_corr_si1000"] for r in sub])),
                "mean_flips_vs_2p_per_50k": mean_flips_2p,
                "mean_flips_vs_1p_per_50k": mean_flips_1p,
                "s5_vs_s1": paired_log_ratio_bootstrap(e_s5, e_s1, ns, margins[d], n_boot, seed=50100 + d, seed_var_add=s_add),
                "s5_nested_vs_s1": paired_log_ratio_bootstrap(e_s5n, e_s1_ext, ns_ext, margins[d], n_boot, seed=50200 + d, seed_var_add=s_add),
                "s5_vs_lso": paired_log_ratio_bootstrap(e_s5, e_lso, ns, margins[d], n_boot, seed=50300 + d, seed_var_add=s_add),
                "lso_vs_s1": paired_log_ratio_bootstrap(e_lso, e_s1, ns, margins[d], n_boot, seed=50400 + d, seed_var_add=s_add),
                "s1_vs_s0_25k": paired_log_ratio_bootstrap(e_s1, e_s0, ns, margins[d], n_boot, seed=50500 + d),
                "lso_contig4_blocks1to8": {
                    "lso_ler": lso_c4_ler,
                    "s5_ler": s5_c4_ler,
                    "rel_diff_s5_vs_lso": float((s5_c4_ler - lso_c4_ler) / max(lso_c4_ler, 1e-12)),
                },
                "mean_ler_ladder": {
                    "S0_25k": float(np.sum(e_s0) / np.sum(ns)),
                    "S1_even_odd": float(np.sum(e_s1) / np.sum(ns)),
                    "S2_random_perm_core": float(np.sum(e_s2_ext) / np.sum(ns_ext)),
                    "S3_intra_block_core": float(np.sum(e_s3_ext) / np.sum(ns_ext)),
                    "S4_lco": float(np.sum(e_s4) / np.sum(ns)),
                    "S45_lso": float(np.sum(e_lso) / np.sum(ns)),
                    "S5_lopo_25k": float(np.sum(e_s5) / np.sum(ns)),
                    "S5_lopo_nested_core": float(np.sum(e_s5n) / np.sum(ns_ext)),
                    "S6_chrono_40k_core": float(np.mean([_get_ler(r, "S6_chrono") for r in sub_ext])),
                    "S6_nonchrono_40k_core": float(np.mean([_get_ler(r, "S6_nonchrono") for r in sub_ext])),
                },
                "eps_mle_by_split": eps_by_sp,
                "seed_sd_log_ratio": float(math.sqrt(s_add)),
            }

    # Tier B2 multi-round per-patch
    b2_agg = {}
    for d in (3, 5, 7):
        sub_pb = [x for x in b2_data["patch_bases"] if x["distance"] == d]
        e5_list, e1_list, elso_list = [], [], []
        for pb in sub_pb:
            for rk in pb["splits"]["S1_even_odd"]:
                e1_list.append(pb["splits"]["S1_even_odd"][rk]["pair_errors"])
                e5_list.append(pb["splits"]["S5_lopo_25k"][rk]["pair_errors"])
                elso_list.append(pb["splits"]["S45_lso"][rk]["pair_errors"])
        e5, e1, elso = np.array(e5_list, dtype=np.float64), np.array(e1_list, dtype=np.float64), np.array(elso_list, dtype=np.float64)
        ns = np.full_like(e5, 10000.0)
        b2_agg[str(d)] = {
            "s5_vs_s1": paired_log_ratio_bootstrap(e5, e1, ns, margins[d], n_boot, seed=51000 + d),
            "s5_vs_lso": paired_log_ratio_bootstrap(e5, elso, ns, margins[d], n_boot, seed=51100 + d),
        }

    # Tier B0 standalone d=3
    e5_b0 = np.array([r["splits"]["S5_lopo_25k"]["pair_errors"] for r in b0_data["configs"]], dtype=np.float64)
    e1_b0 = np.array([r["splits"]["S1_even_odd"]["pair_errors"] for r in b0_data["configs"]], dtype=np.float64)
    elso_b0 = np.array([r["splits"]["S45_lso"]["pair_errors"] for r in b0_data["configs"]], dtype=np.float64)
    ns_b0 = np.full_like(e5_b0, 10000.0)
    b0_agg = {
        "n_configs": len(b0_data["configs"]),
        "s5_vs_s1": paired_log_ratio_bootstrap(e5_b0, e1_b0, ns_b0, margins[3], n_boot, seed=52001),
        "s5_vs_lso": paired_log_ratio_bootstrap(e5_b0, elso_b0, ns_b0, margins[3], n_boot, seed=52002),
    }

    # RQ3 neural 3-rung LOPO comparison
    rq3_n_agg = {}
    for d in (3, 5, 7):
        sub = [r for r in rq3_n_data["configs"] if r["distance"] == d]
        r0 = np.array([r["rungs"]["rung0_word_blind"]["S5_lopo_25k"]["pair_errors"] for r in sub], dtype=np.float64)
        r1 = np.array([r["rungs"]["rung1_raw_ancilla"]["S5_lopo_25k"]["pair_errors"] for r in sub], dtype=np.float64)
        r2f = np.array([r["rungs"]["rung2_frame_only"]["S5_lopo_25k"]["pair_errors"] for r in sub], dtype=np.float64)
        r2rf = np.array([r["rungs"]["rung2_raw_plus_frame"]["S5_lopo_25k"]["pair_errors"] for r in sub], dtype=np.float64)
        ns = np.full_like(r0, 10000.0)
        rq3_n_agg[str(d)] = {
            "n_configs": len(sub),
            "rung0_word_blind_ler": float(np.sum(r0) / np.sum(ns)),
            "rung1_raw_ancilla_ler": float(np.sum(r1) / np.sum(ns)),
            "rung2_frame_only_ler": float(np.sum(r2f) / np.sum(ns)),
            "rung2_raw_plus_frame_ler": float(np.sum(r2rf) / np.sum(ns)),
            "rung1_vs_rung0_boot": paired_log_ratio_bootstrap(r1, r0, ns, margins[d], n_boot, seed=53000 + d),
            "rung2_raw_plus_frame_vs_rung1_boot": paired_log_ratio_bootstrap(r2rf, r1, ns, margins[d], n_boot, seed=53100 + d),
            "rung2_frame_only_vs_rung0_boot": paired_log_ratio_bootstrap(r2f, r0, ns, margins[d], n_boot, seed=53200 + d),
        }

    return {
        "tiers_bc": tiers_bc,
        "tier_b2_multiround": b2_agg,
        "tier_b0_standalone_d3": b0_agg,
        "rq3_neural_lopo": rq3_n_agg,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/main_study.json")
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    cfg_dict = json.loads((root / args.config).read_text())
    res_dir = root / "results" / "main"

    rq1_data = json.loads((res_dir / "stage1_rq1_364.json").read_text())
    r01_data = json.loads((res_dir / "stage1_r01_28.json").read_text())
    ta_data = json.loads((res_dir / "stage2_tier_a_196.json").read_text())
    bc_data = json.loads((res_dir / "stage3a_tier_bc_48.json").read_text())
    b2_data = json.loads((res_dir / "stage3b_tier_b2_multiround.json").read_text())
    b0_data = json.loads((res_dir / "stage3c_tier_b0_standalone.json").read_text())
    rq3_n_data = json.loads((res_dir / "stage3d_rq3_neural_lopo.json").read_text())

    rq1_summary = _aggregate_rq1(rq1_data, r01_data, cfg_dict)
    ta_summary = _aggregate_tier_a(ta_data, cfg_dict)
    neural_summary = _aggregate_neural_and_rq3(bc_data, b2_data, b0_data, rq3_n_data, cfg_dict)

    # Global Holm-Bonferroni Families 2a (H2a leakage superiority) & 2b (H2b TOST equivalence) & 3 (RQ3)
    fam2a_raw: dict[str, float] = {}
    fam2b_raw: dict[str, float] = {}
    for d in ("3", "5", "7"):
        for m in ("A1_pair_mix", "A2_pair_avg", "A1_hyp", "A2_hyp"):
            sc = ta_summary["split_contrasts"][m][d]["all_rounds_s5_vs_s1"]
            fam2a_raw[f"{m}_d{d}"] = sc["p_h2a_gt_margin"]
            fam2b_raw[f"{m}_d{d}"] = sc["p_h2b_tost"]
        for t in ("B_guided", "C1_logistic", "C2_mlp"):
            sc = neural_summary["tiers_bc"][t][d]["s5_vs_s1"]
            fam2a_raw[f"{t}_d{d}"] = sc["p_h2a_gt_margin"]
            fam2b_raw[f"{t}_d{d}"] = sc["p_h2b_tost"]

    fam3_raw: dict[str, float] = {}
    for d in ("3", "5", "7"):
        # Exact one-sided improvement test (rung1 < rung0 => log_ratio < 0)
        b_dem = ta_summary["rq3_dem_lopo"][d]["rung1_vs_rung0_boot"]
        b_neu = neural_summary["rq3_neural_lopo"][d]["rung1_vs_rung0_boot"]
        fam3_raw[f"DEM_rung1_vs_0_d{d}"] = b_dem["p_detectable_lt_0"]
        fam3_raw[f"GRU_rung1_vs_0_d{d}"] = b_neu["p_detectable_lt_0"]

    summary = {
        "wall_clock_logged_sec": {
            "stage1_rq1_364": rq1_data["elapsed_sec"],
            "stage1_r01_28": r01_data["elapsed_sec"],
            "stage2_tier_a_196": ta_data["elapsed_sec"],
            "stage3a_tier_bc_48": bc_data["elapsed_sec"],
            "stage3b_tier_b2": b2_data["elapsed_sec"],
            "stage3c_tier_b0": b0_data["elapsed_sec"],
            "stage3d_rq3_neural": rq3_n_data["elapsed_sec"],
        },
        "rq1": rq1_summary,
        "tier_a": ta_summary,
        "neural_and_rq3": neural_summary,
        "holm_families": {
            "family1_h1_static": rq1_summary["family1_holm_static_gt_margin"],
            "family1_h1_alt_tost": rq1_summary["family1_holm_alt_marg_tost"],
            "family2a_h2a_leak_superiority": holm_bonferroni(fam2a_raw),
            "family2b_h2b_tost_equivalence": holm_bonferroni(fam2b_raw),
            "family3_rq3_raw_ancilla_improvement": holm_bonferroni(fam3_raw),
        },
    }
    out_path = res_dir / "analysis_summary.json"
    save_json(out_path, summary)
    print(f"ANALYSIS SUMMARY SAVED -> {out_path}")


if __name__ == "__main__":
    main()
