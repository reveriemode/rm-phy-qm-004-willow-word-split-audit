"""Compute verified supplementary diagnostics and council-mandated statistical upgrades
from locked Stage 1/2/3 JSONs and the Willow archive:
1. Identified Law-2 variance decomposition (sigma_stab^2 = (J_pair - J_comp)/2,
   non-word drift + boundary = 1 - word_share summing to 100%) with config-bootstrap
   95% CIs and per-depth (R) breakdowns + exact bulk detector fractions (R-1)(d^2-1).
2. Weight-4-matched S_w4 vs A_w4 readout/reset check + half-life NLS vs log-linear fits.
3. Exploratory round-1 S_rand transient localization & shipped circuit/DEM verification.
4. Rao-Wu sqrt(n/(n-1)) small-stratum bootstrap CIs across all 21 primary cells,
   single-seed variance propagation on B-Guided (36 single-seed configs), all four
   21-test Holm hypothesis families (margin exceedance, one-sided >0, two-sided !=0, TOST),
   per-cycle Delta eps_MLE paired bootstrap CIs, short-depth (R<=50) shifts,
   unconstrained 2-parameter Binomial MLE check, R=10 d=7 t_8 CIs, config/patch-basis
   clustered sensitivity checks, exact 4-pair Rao-Wu + config-clustered Local DEM tests,
   exact 6-test step-down Holm RQ3 DEM tests, and exact Appendix B bounds."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy import optimize as sp_opt
from scipy import stats as sp_stats

from willow_word_audit.circuit_physics import analyze_circuit_physics
from willow_word_audit.io import WillowArchive, parse_sweep_blocks
from willow_word_audit.rq1_physics import _half_block_rates_and_tl_edges, _signed_boundary_beta
from willow_word_audit.stats import fit_binomial_mle_ler, holm_bonferroni


def _rao_wu_pair_boot(
    e_a: np.ndarray,
    e_b: np.ndarray,
    margin_m: float = 0.015,
    n_boot: int = 10000,
    seed: int = 9901,
    seed_sd_add: float = 0.0,
) -> dict:
    """Stratified n-pair block bootstrap with exact Rao-Wu sqrt(n/(n-1)) small-stratum
    degrees-of-freedom scaling and optional pooled single-seed SD inflation."""
    rng = np.random.default_rng(seed)
    n_cfg, n_pairs = e_a.shape
    sa = float(e_a.sum())
    sb = float(e_b.sum())
    obs = math.log(max(sa, 1e-12) / max(sb, 1e-12))

    idx = rng.integers(0, n_pairs, size=(n_boot, n_cfg, n_pairs))
    c_idx = np.arange(n_cfg)[None, :, None]
    ba = e_a[c_idx, idx].sum(axis=(1, 2))
    bb = e_b[c_idx, idx].sum(axis=(1, 2))
    lr_raw = np.log(np.maximum(ba, 1e-12) / np.maximum(bb, 1e-12))

    rw_scale = math.sqrt(n_pairs / (n_pairs - 1.0))
    lr = obs + rw_scale * (lr_raw - obs)
    if seed_sd_add > 0.0:
        lr = lr + rng.normal(0.0, seed_sd_add, size=n_boot)

    se = float(np.std(lr, ddof=1))
    lo95, hi95 = np.quantile(lr, [0.025, 0.975])
    lo90, hi90 = np.quantile(lr, [0.05, 0.95])
    log_m = math.log(1.0 + margin_m)

    centered = lr - float(np.mean(lr))
    p_gt_0 = float((1 + np.sum(centered >= obs)) / (n_boot + 1))
    p_lt_0 = float((1 + np.sum(centered <= obs)) / (n_boot + 1))
    p_two = float(min(1.0, 2.0 * min(p_gt_0, p_lt_0)))
    p_gt_margin = float((1 + np.sum(centered >= (abs(obs) - log_m))) / (n_boot + 1))
    p_tost_lo = float((1 + np.sum(centered >= (obs + log_m))) / (n_boot + 1))
    p_tost_hi = float((1 + np.sum(centered <= (obs - log_m))) / (n_boot + 1))
    p_tost = float(max(p_tost_lo, p_tost_hi))

    return {
        "n_errors_a": round(sa),
        "n_errors_b": round(sb),
        "diff_errors": round(sa - sb),
        "log_ratio_pct": float(100.0 * obs),
        "n_pairs": int(n_pairs),
        "rw_scale": float(rw_scale),
        "rel_diff_pct": float(100.0 * (sa - sb) / max(sb, 1e-12)),
        "se_rw_pct": float(100.0 * se),
        "ci95_lo_pct": float(100.0 * lo95),
        "ci95_hi_pct": float(100.0 * hi95),
        "ci90_lo_pct": float(100.0 * lo90),
        "ci90_hi_pct": float(100.0 * hi90),
        "p_gt_0": p_gt_0,
        "p_two_sided": p_two,
        "p_gt_margin": p_gt_margin,
        "p_tost": p_tost,
        "tost_pass": bool(lo90 > -log_m and hi90 < log_m),
    }


def _t_dist_stratified_log_ratio(e_a: np.ndarray, e_b: np.ndarray) -> dict:
    """Exact stratified delta-method SE + Student-t CI with df = C*(n-1) for small C (e.g. R=10, d=7)."""
    n_cfg, n_pairs = e_a.shape
    sa = float(e_a.sum())
    sb = float(e_b.sum())
    obs = math.log(max(sa, 1e-12) / max(sb, 1e-12))
    # Linearized influence of each pair: z_{c,p} = e_a[c,p]/sa - e_b[c,p]/sb
    z = e_a / max(sa, 1e-12) - e_b / max(sb, 1e-12)
    # Within-config unbiased variance of sum over n_pairs pairs = n_pairs * var(z_c, ddof=1)
    var_est = float(sum(n_pairs * np.var(z[c], ddof=1) for c in range(n_cfg)))
    se = math.sqrt(max(var_est, 1e-18))
    df = n_cfg * (n_pairs - 1)
    t_crit = float(sp_stats.t.ppf(0.975, df))
    t_stat = obs / se
    p_two = float(2.0 * sp_stats.t.sf(abs(t_stat), df))
    return {
        "df": int(df),
        "log_ratio_pct": float(100.0 * obs),
        "rel_diff_pct": float(100.0 * (sa - sb) / max(sb, 1e-12)),
        "se_pct": float(100.0 * se),
        "t95_lo_pct": float(100.0 * (obs - t_crit * se)),
        "t95_hi_pct": float(100.0 * (obs + t_crit * se)),
        "p_two_sided": p_two,
        "diff_errors": round(sa - sb),
        "n_errors_a": round(sa),
        "n_errors_b": round(sb),
    }


def _cluster_se_log_ratio(e_a_by_cl: np.ndarray, e_b_by_cl: np.ndarray) -> dict:
    """Cluster-level delta-method SE & two-sided t p-value across G independent clusters."""
    g = len(e_a_by_cl)
    sa = float(e_a_by_cl.sum())
    sb = float(e_b_by_cl.sum())
    obs = math.log(max(sa, 1e-12) / max(sb, 1e-12))
    z = e_a_by_cl / max(sa, 1e-12) - e_b_by_cl / max(sb, 1e-12)
    se = math.sqrt(g * float(np.var(z, ddof=1))) if g > 1 else 0.0
    t_stat = obs / max(se, 1e-18)
    p_two = float(2.0 * sp_stats.t.sf(abs(t_stat), max(1, g - 1)))
    return {
        "n_clusters": int(g),
        "log_ratio_pct": float(100.0 * obs),
        "se_pct": float(100.0 * se),
        "p_two_sided": p_two,
    }


def _fit_unconstrained_binomial_mle(rounds: np.ndarray, n_errors: np.ndarray, n_shots: np.ndarray) -> dict:
    """Unconstrained 2-parameter Binomial MLE allowing F_0 > 1 (checking boundary clamp effect)."""
    r_arr = np.asarray(rounds, dtype=np.float64)
    k_arr = np.asarray(n_errors, dtype=np.float64)
    n_arr = np.asarray(n_shots, dtype=np.float64)

    def nll(theta: np.ndarray) -> float:
        f0, eps = float(theta[0]), float(theta[1])
        if eps <= 1e-7 or eps >= 0.499 or f0 <= 0.1 or f0 >= 1.5:
            return 1e15
        p_r = 0.5 * (1.0 - f0 * np.power(1.0 - 2.0 * eps, r_arr))
        if np.any(p_r <= 1e-12) or np.any(p_r >= 1.0 - 1e-12):
            return 1e15
        return -float(np.sum(k_arr * np.log(p_r) + (n_arr - k_arr) * np.log(1.0 - p_r)))

    clamped = fit_binomial_mle_ler(r_arr, k_arr, n_arr)
    res = sp_opt.minimize(
        nll,
        x0=np.array([1.01, max(1e-4, clamped["eps_mle"])], dtype=np.float64),
        method="Nelder-Mead",
        options={"xatol": 1e-9, "fatol": 1e-9, "maxiter": 4000},
    )
    return {
        "eps_clamped": float(clamped["eps_mle"]),
        "f0_clamped": float(clamped["f0_mle"]),
        "clamped_hit_boundary": bool(clamped["f0_mle"] >= 0.9999),
        "eps_unconstrained": float(res.x[1]),
        "f0_unconstrained": float(res.x[0]),
    }


def _vectorized_eps_mle_clamped(
    rounds: np.ndarray, k_mat: np.ndarray, n_arr: np.ndarray, init_eps: float
) -> np.ndarray:
    """Vectorized exact Binomial MLE (F0 <= 1) across B bootstrap draws (shape B x n_R).
    Since F0<=1 binds at F0=1 on 27-28/28 curves (and we run full 2-param Nelder-Mead
    unconstrained separately), we run exact vectorized 2D projected Newton on (F0, eps)
    in ~0.01 s for B=2,000 draws!"""
    r = rounds[None, :]  # (1, nR)
    n = n_arr[None, :]
    f0 = np.full(k_mat.shape[0], 0.9999, dtype=np.float64)
    eps = np.full(k_mat.shape[0], max(1e-4, min(0.25, init_eps)), dtype=np.float64)
    for _ in range(12):
        om = np.clip(1.0 - 2.0 * eps[:, None], 1e-9, 1.0 - 1e-9)
        pr = np.power(om, r)
        p = np.clip(0.5 * (1.0 - f0[:, None] * pr), 1e-12, 1.0 - 1e-12)
        # Derivatives wrt eps: dp/deps = f0 * r * om^(r-1)
        dp_de = f0[:, None] * r * np.power(om, r - 1.0)
        d2p_de2 = -2.0 * f0[:, None] * r * (r - 1.0) * np.power(om, r - 2.0)
        w1 = -(k_mat / p - (n - k_mat) / (1.0 - p))
        w2 = k_mat / (p * p) + (n - k_mat) / ((1.0 - p) ** 2)
        g_e = np.sum(w1 * dp_de, axis=1)
        h_e = np.maximum(np.sum(w2 * dp_de * dp_de + w1 * d2p_de2, axis=1), 1e-9)
        eps = np.clip(eps - g_e / h_e, 1e-6, 0.45)
        # Projected step on f0 in (0.5, 1.0]
        om = np.clip(1.0 - 2.0 * eps[:, None], 1e-9, 1.0 - 1e-9)
        pr = np.power(om, r)
        p = np.clip(0.5 * (1.0 - f0[:, None] * pr), 1e-12, 1.0 - 1e-12)
        dp_df = -0.5 * pr
        w1 = -(k_mat / p - (n - k_mat) / (1.0 - p))
        w2 = k_mat / (p * p) + (n - k_mat) / ((1.0 - p) ** 2)
        g_f = np.sum(w1 * dp_df, axis=1)
        h_f = np.maximum(np.sum(w2 * dp_df * dp_df, axis=1), 1e-9)
        f0 = np.clip(f0 - g_f / h_f, 0.5, 1.0)
    return eps


def _vectorized_eps_mle_unconstrained(
    rounds: np.ndarray, k_mat: np.ndarray, n_arr: np.ndarray, init_eps: float
) -> np.ndarray:
    """Vectorized unconstrained 2-parameter Binomial MLE via SPD Fisher scoring."""
    r = rounds[None, :]
    n = n_arr[None, :]
    f0 = np.full(k_mat.shape[0], 1.01, dtype=np.float64)
    eps = np.full(k_mat.shape[0], max(1e-4, min(0.25, init_eps)), dtype=np.float64)
    for _ in range(35):
        om = np.clip(1.0 - 2.0 * eps[:, None], 1e-9, 1.0 - 1e-9)
        pr = np.power(om, r)
        p = np.clip(0.5 * (1.0 - f0[:, None] * pr), 1e-12, 1.0 - 1e-12)
        dp_de = f0[:, None] * r * np.power(om, r - 1.0)
        dp_df = -0.5 * pr
        inv_var = 1.0 / (p * (1.0 - p))
        res = (k_mat - n * p) * inv_var
        w = n * inv_var
        s_e = np.sum(res * dp_de, axis=1)
        s_f = np.sum(res * dp_df, axis=1)
        i_ee = np.sum(w * dp_de * dp_de, axis=1)
        i_ff = np.sum(w * dp_df * dp_df, axis=1)
        i_ef = np.sum(w * dp_de * dp_df, axis=1)
        det = np.maximum(i_ee * i_ff - i_ef * i_ef, 1e-18)
        eps = np.clip(eps + (i_ff * s_e - i_ef * s_f) / det, 1e-6, 0.45)
        f0 = np.clip(f0 + (i_ee * s_f - i_ef * s_e) / det, 0.2, 1.4)
    return eps


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    zip_path = root / "data" / "google_105Q_surface_code_d3_d5_d7.zip"
    s1 = json.loads((root / "results" / "main" / "stage1_rq1_364.json").read_text())
    s2 = json.loads((root / "results" / "main" / "stage2_tier_a_196.json").read_text())
    s3a = json.loads((root / "results" / "main" / "stage3a_tier_bc_48.json").read_text())
    s3b = json.loads((root / "results" / "main" / "stage3b_tier_b2_multiround.json").read_text())
    s3c = json.loads((root / "results" / "main" / "stage3c_tier_b0_standalone.json").read_text())
    s3d = json.loads((root / "results" / "main" / "stage3d_rq3_neural_lopo.json").read_text())
    kt = json.loads((root / "results" / "kill_test" / "kill_test_results.json").read_text())
    summary = json.loads((root / "results" / "main" / "analysis_summary.json").read_text())

    out: dict = {}

    # -------------------------------------------------------------------------
    # 1. Identified Law-2 Variance Decomposition + Config-Bootstrap CIs + Per-R
    # -------------------------------------------------------------------------
    def _identified_var_decomp(rows: list[dict], grps: tuple[str, ...], n_boot: int = 10000, seed: int = 7701) -> dict:
        """Under Law 2 (sigma_comp^2 = 0 for t >= 1):
        sigma_bd^2 = J_comp - J_int, sigma_stab^2 = (J_pair - J_comp) / 2.
        word_share = (8/9)*sigma_stab^2 / v_sys; non_word_drift_share = 1 - word_share (sums to 100%)."""
        n_c = len(rows)
        vs_arr = np.zeros(n_c, dtype=np.float64)
        st_id_arr = np.zeros(n_c, dtype=np.float64)
        st_orig_arr = np.zeros(n_c, dtype=np.float64)
        cp_orig_arr = np.zeros(n_c, dtype=np.float64)
        for i, c in enumerate(rows):
            for g in grps:
                eq = c["full"]["equal_lag_decomp"][g]
                nc = float(eq["n_components"])
                vs_arr[i] += nc * float(eq["v_sys_blocks"])
                st_id_arr[i] += nc * (float(eq["j_pair"]) - float(eq["j_comp"])) / 2.0
                st_orig_arr[i] += nc * float(eq["sigma2_stab"])
                cp_orig_arr[i] += nc * float(eq["sigma2_comp"])

        vs_sum = float(vs_arr.sum())
        word_id = float((8.0 / 9.0) * st_id_arr.sum() / max(vs_sum, 1e-18))
        drift_id = float(1.0 - word_id)
        word_orig = float((8.0 / 9.0) * st_orig_arr.sum() / max(vs_sum, 1e-18))
        word_plus_comp = float(((8.0 / 9.0) * st_orig_arr.sum() + (10.0 / 9.0) * cp_orig_arr.sum()) / max(vs_sum, 1e-18))

        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_c, size=(n_boot, n_c))
        b_vs = np.maximum(vs_arr[idx].sum(axis=1), 1e-18)
        b_wid = (8.0 / 9.0) * st_id_arr[idx].sum(axis=1) / b_vs
        b_did = 1.0 - b_wid
        w_lo, w_hi = np.quantile(b_wid, [0.025, 0.975])
        d_lo, d_hi = np.quantile(b_did, [0.025, 0.975])
        return {
            "n_configs": n_c,
            "word_share_id": word_id,
            "word_share_id_ci95": [float(w_lo), float(w_hi)],
            "non_word_drift_share_id": drift_id,
            "non_word_drift_share_id_ci95": [float(d_lo), float(d_hi)],
            "stab_only_orig_share": word_orig,
            "stab_plus_comp_orig_share": word_plus_comp,
            "drift_after_comp_orig_share": float(1.0 - word_plus_comp),
        }

    var_decomp: dict[str, dict] = {}
    for d in (3, 5, 7):
        sub = [c for c in s1["configs"] if c["distance"] == d]
        tot_bulk_det = sum((c["rounds"] - 1) * (d * d - 1) for c in sub)
        tot_all_det = sum(c["rounds"] * (d * d - 1) for c in sub)
        n_st = (d - 1) + (d - 1) * (d - 3) // 2
        early_st_det = sum(min(10, c["rounds"] - 1) * n_st for c in sub)

        # Per-R breakdown of bulk_all_ancillas (and R<=50 vs R>=130)
        by_r: dict[str, dict] = {}
        for r_val in sorted({c["rounds"] for c in sub}):
            sub_r = [c for c in sub if c["rounds"] == r_val]
            by_r[str(r_val)] = _identified_var_decomp(
                sub_r, ("bulk_parity_static", "bulk_parity_alt", "bulk_parity_rand"), n_boot=2000, seed=7800 + d * 100 + r_val
            )
        sub_short = [c for c in sub if c["rounds"] <= 50]
        sub_long = [c for c in sub if c["rounds"] >= 130]

        # Switched vs unchanged static boundary jumps
        sw_jn, un_jn, ji_list = [], [], []
        for c in sub:
            bp = c["full"]["boundary_payload"]
            dY = np.asarray(bp["dY_r1_10"], dtype=np.float64)
            dy = np.asarray(bp["dy_pairs"], dtype=np.float64)
            m_st = np.asarray(bp["m_st_all"], dtype=bool)
            vb = float(c["full"]["equal_lag_decomp"]["early_static"]["v_binomial"])
            ji_list.append(float(c["full"]["equal_lag_decomp"]["early_static"]["jn_int"]))
            for k in range(4):
                for a in np.where(m_st)[0]:
                    val = float(dY[k, a] ** 2 / max(vb, 1e-12))
                    if abs(dy[k, a]) > 0.5:
                        sw_jn.append(val)
                    else:
                        un_jn.append(val)
        ji_mean = float(np.mean(ji_list))

        # 1-shot probe distribution + correlation with A2_hyp S5/S1
        bits_list = [float(c["heldout_ancilla_probe"]["static_bits_per_shot"]) for c in sub]
        s2_map = {c["config"]: c for c in s2["configs"]}
        matched_bits, matched_lr = [], []
        for c in sub:
            if c["config"] in s2_map:
                m = s2_map[c["config"]]["modes"]["A2_hyp"]
                lr = math.log(max(m["S5_lopo_25k"]["n_errors"], 1) / max(m["S1_even_odd"]["n_errors"], 1))
                matched_bits.append(float(c["heldout_ancilla_probe"]["static_bits_per_shot"]))
                matched_lr.append(lr)
        rho_b, p_b = sp_stats.spearmanr(matched_bits, matched_lr)

        rq1d = summary["rq1"]["by_distance"][str(d)]
        st_lo = float(rq1d["rerand_static_r1_10_full"]["ci95_lo_pp"])
        alt_ci_abs_max = max(
            abs(float(rq1d["rerand_alt_marg_r1_10"]["ci95_lo_pp"])),
            abs(float(rq1d["rerand_alt_marg_r1_10"]["ci95_hi_pp"])),
        )

        # Half-life fits: NLS on t in [1,25] vs log-linear OLS on t in [1,30]
        dc = rq1d["decay_curve_r30plus"]
        ts25 = np.array(dc["t"][1:26], dtype=np.float64)
        ys25 = np.array(dc["beta_static_pp"][1:26], dtype=np.float64)
        popt25, _ = sp_opt.curve_fit(lambda t, a0, lam: a0 * np.power(lam, t - 1.0), ts25, ys25, p0=[1.8, 0.93])
        hl_nls_25 = float(-math.log(2.0) / math.log(float(popt25[1])))
        ts30 = np.array(dc["t"][1:31], dtype=np.float64)
        ys30 = np.array(dc["beta_static_pp"][1:31], dtype=np.float64)
        pos = ys30 > 0
        slope_ols, _ = np.polyfit(ts30[pos], np.log(ys30[pos]), 1)
        hl_ols_30 = float(-math.log(2.0) / float(slope_ols))

        # Per-patch den-weighted slopes (unifying d=7 +1.072 vs unweighted +1.078)
        patch_den_w: dict[str, float] = {}
        patch_unw: dict[str, float] = {}
        for pname in sorted({c["patch"] for c in sub}):
            psub = [c for c in sub if c["patch"] == pname]
            num = sum(c["full"]["beta_by_window"]["r1_10"]["num_static"] for c in psub)
            den = sum(c["full"]["beta_by_window"]["r1_10"]["den_static"] for c in psub)
            patch_den_w[pname] = float(100.0 * num / max(den, 1e-12))
            patch_unw[pname] = float(100.0 * np.mean([c["full"]["beta_by_window"]["r1_10"]["beta_static"] for c in psub]))

        var_decomp[str(d)] = {
            "early_static_frac_bulk_detectors": float(early_st_det / tot_bulk_det),
            "early_static_frac_all_detectors": float(early_st_det / tot_all_det),
            "early_static": _identified_var_decomp(sub, ("early_static",), seed=7100 + d),
            "early_all_ancillas": _identified_var_decomp(sub, ("early_static", "early_alt", "early_rand"), seed=7200 + d),
            "bulk_static_only": _identified_var_decomp(sub, ("bulk_parity_static",), seed=7250 + d),
            "bulk_all_ancillas": _identified_var_decomp(
                sub, ("bulk_parity_static", "bulk_parity_alt", "bulk_parity_rand"), seed=7300 + d
            ),
            "bulk_short_r_le_50": _identified_var_decomp(
                sub_short, ("bulk_parity_static", "bulk_parity_alt", "bulk_parity_rand"), seed=7400 + d
            ),
            "bulk_long_r_ge_130": _identified_var_decomp(
                sub_long, ("bulk_parity_static", "bulk_parity_alt", "bulk_parity_rand"), seed=7500 + d
            ),
            "bulk_by_rounds": by_r,
            "switched_static_ratio_jn": float(np.mean(sw_jn) / max(ji_mean, 1e-12)),
            "unchanged_static_ratio_jn": float(np.mean(un_jn) / max(ji_mean, 1e-12)),
            "probe_1shot_mean_bits": float(np.mean(bits_list)),
            "probe_1shot_max_bits": float(np.max(bits_list)),
            "probe_1shot_frac_gt_0065": float(np.mean([b > 0.0065 for b in bits_list])),
            "probe_bits_vs_a2hyp_s5s1_spearman_r": float(rho_b),
            "probe_bits_vs_a2hyp_s5s1_p": float(p_b),
            "conservative_static_over_alt_ratio_lb": float(st_lo / max(alt_ci_abs_max, 1e-9)),
            "alt_ci95_pp": [
                float(rq1d["rerand_alt_marg_r1_10"]["ci95_lo_pp"]),
                float(rq1d["rerand_alt_marg_r1_10"]["ci95_hi_pp"]),
            ],
            "half_life_nls_t1_25": hl_nls_25,
            "half_life_loglin_t1_30": hl_ols_30,
            "patch_static_den_weighted_pp": patch_den_w,
            "patch_static_unweighted_pp": patch_unw,
        }
    out["rq1_full_scope"] = var_decomp

    # -------------------------------------------------------------------------
    # 2. Archive check: 420-file breakdown, weight-4-matched S_w4 vs A_w4,
    #    and exploratory S_rand t=1 localization
    # -------------------------------------------------------------------------
    t_split = {d: {lbl: {cls: [[], [], []] for cls in ("st", "alt", "rand")} for lbl in ("t1", "t2_10", "t1_10")} for d in (3, 5, 7)}
    t1_rand_per_cfg: dict[int, list[tuple[float, str]]] = {3: [], 5: [], 7: []}
    d7z_511_r1, d7z_412_y0 = [], []
    # Weight-4-matched time-like edge slope S_w4 vs A_w4 at d=5, 7 (and S_w2)
    tl_w = {d: {"num_w2": 0.0, "den_w2": 0.0, "num_w4": 0.0, "den_w4": 0.0, "num_alt": 0.0, "den_alt": 0.0} for d in (3, 5, 7)}

    with WillowArchive(zip_path) as rd:
        all_specs = rd.list_configs(benchmark_only=False)
        n_total = len(all_specs)
        n_r1 = sum(1 for sp in all_specs if sp.rounds == 1)
        n_r13 = sum(1 for sp in all_specs if sp.rounds == 13)
        n_bench = sum(1 for sp in all_specs if sp.rounds not in (1, 13))
        out["archive_file_accounting"] = {
            "total_configs": n_total,
            "benchmark_configs": n_bench,
            "r1_calibrator_configs": n_r1,
            "r13_total_configs": n_r13,
            "r13_retired_pilot_configs": 6,
            "r13_unused_configs": n_r13 - 6,
        }

        for sp in rd.list_configs(benchmark_only=True):
            ci = rd.read_ideal_circuit(sp)
            dt = rd.read_detection_events(sp)
            sw = rd.read_sweep_bits(sp)
            ph = analyze_circuit_physics(ci, parse_sweep_blocks(sw)["words"], sp.distance)
            hb = dt.reshape(20, 2500, -1).mean(axis=1)
            m_st = [a for a in range(ph.n_ancillas) if ph.is_commuting[a] and ph.is_static[a]]
            m_alt = [a for a in range(ph.n_ancillas) if ph.is_commuting[a] and not ph.is_static[a]]
            m_rn = [a for a in range(ph.n_ancillas) if not ph.is_commuting[a]]

            # Exact Spitz-Chen weight-matched time-like edge contrast over t in [1, 10]
            if sp.distance in (5, 7):
                _, tl_edge, _ = _half_block_rates_and_tl_edges(dt, ph)
                dy_p = np.zeros((4, ph.n_ancillas), dtype=np.float64)
                for k in range(4):
                    for a in range(ph.n_ancillas):
                        if ph.is_commuting[a]:
                            dy_p[k, a] = float(ph.y_comm_init[2 * k + 2, a] - ph.y_comm_init[2 * k, a])
                t1_hi = min(sp.rounds - 1, 10)
                tl_win = np.mean(tl_edge[:, 1 : t1_hi + 1, :], axis=1)
                _, nw2, dw2 = _signed_boundary_beta(tl_win, dy_p, np.array([c == "static_w2" for c in ph.ancilla_class], dtype=bool))
                _, nw4, dw4 = _signed_boundary_beta(tl_win, dy_p, np.array([c == "static_w4" for c in ph.ancilla_class], dtype=bool))
                t_sl = np.arange(1, t1_hi + 1)
                ev_t, od_t = t_sl[(t_sl % 2) == 0], t_sl[(t_sl % 2) == 1]
                alt_diff = 0.5 * (np.mean(tl_edge[:, ev_t, :], axis=1) - np.mean(tl_edge[:, od_t, :], axis=1))
                _, nalt, dalt = _signed_boundary_beta(alt_diff, dy_p, np.array([c == "alt_w4" for c in ph.ancilla_class], dtype=bool))
                tl_w[sp.distance]["num_w2"] += nw2; tl_w[sp.distance]["den_w2"] += dw2
                tl_w[sp.distance]["num_w4"] += nw4; tl_w[sp.distance]["den_w4"] += dw4
                tl_w[sp.distance]["num_alt"] += nalt; tl_w[sp.distance]["den_alt"] += dalt

            for lbl, sl in [("t1", slice(1, 2)), ("t2_10", slice(2, min(11, sp.rounds))), ("t1_10", slice(1, min(11, sp.rounds)))]:
                for cn, ancs in [("st", m_st), ("alt", m_alt), ("rand", m_rn)]:
                    vals = hb[:, ph.det_grid[sl, :][:, ancs]].mean(axis=1)
                    ji = float(np.mean((vals[1::2] - vals[0::2]) ** 2))
                    jc = float(np.mean((vals[2::4] - vals[1::4]) ** 2))
                    jp = float(np.mean((vals[4::4] - vals[3:-1:4]) ** 2))
                    t_split[sp.distance][lbl][cn][0].append(ji)
                    t_split[sp.distance][lbl][cn][1].append(jc)
                    t_split[sp.distance][lbl][cn][2].append(jp)
                    if lbl == "t1" and cn == "rand":
                        t1_rand_per_cfg[sp.distance].append((jp / max(ji, 1e-12), f"{sp.patch}/{sp.basis}/r{sp.rounds}"))
            if sp.distance == 7 and sp.basis == "Z":
                a511 = ph.ancilla_coords.index((5, 11))
                a412 = ph.ancilla_coords.index((4, 12))
                dt1 = ph.det_grid[1, a511]
                for b in range(10):
                    d7z_511_r1.append(float(dt[b * 5000 : (b + 1) * 5000, dt1].mean()))
                    d7z_412_y0.append(int(ph.y_comm_init[b, a412]))

    weight_matched_rt: dict = {}
    for d in (3, 5, 7):
        tw = tl_w[d]
        s_w2 = 100.0 * tw["num_w2"] / max(tw["den_w2"], 1.0)
        s_w4 = 100.0 * tw["num_w4"] / max(tw["den_w4"], 1.0) if tw["den_w4"] > 0 else None
        a_w4 = 100.0 * tw["num_alt"] / max(tw["den_alt"], 1.0)
        weight_matched_rt[str(d)] = {
            "S_w2_pp": float(s_w2),
            "S_w4_pp": float(s_w4) if s_w4 is not None else None,
            "A_w4_pp": float(a_w4),
            "DeltaR_w4_matched_pp": float(0.5 * (s_w4 + a_w4)) if s_w4 is not None else None,
            "DeltaT_w4_matched_pp": float(0.5 * (s_w4 - a_w4)) if s_w4 is not None else None,
        }
    out["weight_matched_readout_reset"] = weight_matched_rt

    t_split_out: dict = {}
    for d in (3, 5, 7):
        t_split_out[str(d)] = {}
        for lbl in ("t1", "t2_10", "t1_10"):
            t_split_out[str(d)][lbl] = {}
            for cn in ("st", "alt", "rand"):
                ji, jc, jp = [float(np.mean(x)) for x in t_split[d][lbl][cn]]
                t_split_out[str(d)][lbl][cn] = {
                    "jp_over_ji": float(jp / max(ji, 1e-12)),
                    "jc_over_ji": float(jc / max(ji, 1e-12)),
                }
        ratios = [x[0] for x in t1_rand_per_cfg[d]]
        t_split_out[str(d)]["t1_rand_median_cfg_ratio"] = float(np.median(ratios))
        t_split_out[str(d)]["t1_rand_frac_cfg_gt_5x"] = float(np.mean([r > 5.0 for r in ratios]))

    arr_r1 = np.asarray(d7z_511_r1) * 100.0
    arr_y0 = np.asarray(d7z_412_y0)
    r_511 = float(np.corrcoef(arr_r1, arr_y0)[0, 1])
    out["round1_srand_transient"] = {
        "by_distance": t_split_out,
        "d7_z_anc511_vs_y412": {
            "n_blocks": len(arr_r1),
            "n_shots": len(arr_r1) * 5000,
            "mean_pct_y0": float(arr_r1[arr_y0 == 0].mean()),
            "sd_pct_y0": float(arr_r1[arr_y0 == 0].std()),
            "n_blocks_y0": int((arr_y0 == 0).sum()),
            "mean_pct_y1": float(arr_r1[arr_y0 == 1].mean()),
            "sd_pct_y1": float(arr_r1[arr_y0 == 1].std()),
            "n_blocks_y1": int((arr_y0 == 1).sum()),
            "pearson_r": r_511,
            "r2": float(r_511 ** 2),
        },
    }

    # -------------------------------------------------------------------------
    # 3. Tier A: Rao-Wu 5-pair CIs, per-cycle Delta eps_MLE CIs, short-depth R<=50,
    #    R=10 t_8 CIs, unconstrained Binomial MLE, S6-Midpoint, 4-fold LSO,
    #    cluster sensitivity, and R>=130 error shares
    # -------------------------------------------------------------------------
    tier_a_rw: dict = {
        "primary_s5_vs_s1": {},
        "s5_vs_lso": {},
        "in_sample": {},
        "eps_mle_s5_vs_s1": {},
        "short_depth_r_le_50": {},
        "r10_t_ci": {},
        "cluster_sensitivity": {},
        "r_ge_130_error_share": {},
    }
    margins = {"3": 0.015, "5": 0.015, "7": 0.025}
    all21_p_gt_margin: dict[str, float] = {}
    all21_p_gt_0: dict[str, float] = {}
    all21_p_two: dict[str, float] = {}
    all21_p_tost: dict[str, float] = {}
    r10_pdict: dict[str, float] = {}

    # Track Appendix B universal bounds across all 15 Tier A cells
    midpoint_diffs: dict[str, dict[str, float]] = {}
    lso4_diffs_pp: dict[str, dict[str, float]] = {}

    for m in ("A1_pair_mix", "A1_pair_wb", "A2_pair_avg", "A1_hyp", "A2_hyp"):
        for k in ("primary_s5_vs_s1", "s5_vs_lso", "in_sample", "eps_mle_s5_vs_s1", "short_depth_r_le_50", "r10_t_ci", "r_ge_130_error_share"):
            tier_a_rw[k][m] = {}
        midpoint_diffs[m] = {}
        lso4_diffs_pp[m] = {}

        for d in (3, 5, 7):
            ds = str(d)
            sub = [c for c in s2["configs"] if c["distance"] == d]
            e5 = np.array([c["modes"][m]["S5_lopo_25k"]["pair_errors"] for c in sub], dtype=np.float64)
            e1 = np.array([c["modes"][m]["S1_even_odd"]["pair_errors"] for c in sub], dtype=np.float64)
            el = np.array([c["modes"][m]["S45_lso"]["pair_errors"] for c in sub], dtype=np.float64)
            e0_50 = np.array([c["modes"][m]["S0_50k"]["pair_errors"] for c in sub], dtype=np.float64)

            b51 = _rao_wu_pair_boot(e5, e1, margin_m=margins[ds], seed=11000 + d)
            b5l = _rao_wu_pair_boot(e5, el, margin_m=margins[ds], seed=12000 + d)
            tier_a_rw["primary_s5_vs_s1"][m][ds] = b51
            tier_a_rw["s5_vs_lso"][m][ds] = b5l

            if m != "A1_pair_wb":
                key21 = f"{m}_d{d}"
                all21_p_gt_margin[key21] = b51["p_gt_margin"]
                all21_p_gt_0[key21] = b51["p_gt_0"]
                all21_p_two[key21] = b51["p_two_sided"]
                all21_p_tost[key21] = b51["p_tost"]

            k0_50 = float(e0_50.sum())
            k1 = float(e1.sum())
            k0_25 = float(sum(c["modes"][m]["S0_25k"]["n_errors"] for c in sub))
            tier_a_rw["in_sample"][m][ds] = {
                "s1_vs_s0_50k_log_pct": float(100.0 * math.log(k1 / k0_50)),
                "s1_vs_s0_50k_rel_pct": float(100.0 * (k1 - k0_50) / k0_50),
                "s1_vs_s0_25k_log_pct": float(100.0 * math.log(k1 / k0_25)),
            }

            # Error share from R >= 130
            k_long = sum(c["modes"][m]["S5_lopo_25k"]["n_errors"] for c in sub if c["rounds"] >= 130)
            k_all = sum(c["modes"][m]["S5_lopo_25k"]["n_errors"] for c in sub)
            tier_a_rw["r_ge_130_error_share"][m][ds] = float(k_long / k_all)

            # Short-depth R <= 50 Rao-Wu bootstrap
            sub_s = [c for c in sub if c["rounds"] <= 50]
            e5s = np.array([c["modes"][m]["S5_lopo_25k"]["pair_errors"] for c in sub_s], dtype=np.float64)
            e1s = np.array([c["modes"][m]["S1_even_odd"]["pair_errors"] for c in sub_s], dtype=np.float64)
            tier_a_rw["short_depth_r_le_50"][m][ds] = _rao_wu_pair_boot(e5s, e1s, margin_m=margins[ds], seed=13000 + d)

            # R=10 Student-t stratified CI (df = C * 4)
            sub_r10 = [c for c in sub if c["rounds"] == 10]
            e5_10 = np.array([c["modes"][m]["S5_lopo_25k"]["pair_errors"] for c in sub_r10], dtype=np.float64)
            e1_10 = np.array([c["modes"][m]["S1_even_odd"]["pair_errors"] for c in sub_r10], dtype=np.float64)
            el_10 = np.array([c["modes"][m]["S45_lso"]["pair_errors"] for c in sub_r10], dtype=np.float64)
            t51 = _t_dist_stratified_log_ratio(e5_10, e1_10)
            t5l = _t_dist_stratified_log_ratio(e5_10, el_10)
            tier_a_rw["r10_t_ci"][m][ds] = {"n_configs": len(sub_r10), "s5_vs_s1": t51, "s5_vs_lso": t5l}
            r10_pdict[f"{m}_d{d}"] = t51["p_two_sided"]

            # Per-cycle Delta eps_MLE paired 5-pair bootstrap (Rao-Wu sqrt(5/4) scaled, B=500 fast exact MLE)
            by_pb: dict[tuple[str, str], list[dict]] = {}
            for c in sub:
                by_pb.setdefault((c["patch"], c["basis"]), []).append(c)
            pb_keys = sorted(by_pb.keys())
            eps5_obs_list, eps1_obs_list = [], []
            pb_structs = []
            for pb in pb_keys:
                rows_pb = sorted(by_pb[pb], key=lambda x: x["rounds"])
                rs = np.array([r["rounds"] for r in rows_pb], dtype=np.float64)
                n_arr = np.full(len(rs), 50000.0, dtype=np.float64)
                p5 = np.array([r["modes"][m]["S5_lopo_25k"]["pair_errors"] for r in rows_pb], dtype=np.float64)
                p1 = np.array([r["modes"][m]["S1_even_odd"]["pair_errors"] for r in rows_pb], dtype=np.float64)
                e5_obs = fit_binomial_mle_ler(rs, p5.sum(axis=1), n_arr)["eps_mle"]
                e1_obs = fit_binomial_mle_ler(rs, p1.sum(axis=1), n_arr)["eps_mle"]
                eps5_obs_list.append(e5_obs)
                eps1_obs_list.append(e1_obs)
                pb_structs.append((rs, n_arr, p5, p1, e5_obs, e1_obs))

            eps5_mean = float(np.mean(eps5_obs_list))
            eps1_mean = float(np.mean(eps1_obs_list))
            lr_eps_obs = math.log(eps5_mean / eps1_mean)
            # Paired 5-pair bootstrap (B=2000 vectorized) for per-cycle eps_MLE CI
            m_idx = ("A1_pair_mix", "A1_pair_wb", "A2_pair_avg", "A1_hyp", "A2_hyp").index(m)
            rng_e = np.random.default_rng(14000 + d * 100 + m_idx * 10)
            n_b_eps = 2000
            e5_mat = np.zeros((n_b_eps, len(pb_structs)), dtype=np.float64)
            e1_mat = np.zeros((n_b_eps, len(pb_structs)), dtype=np.float64)
            for j_pb, (rs, n_arr, p5, p1, e5_o, e1_o) in enumerate(pb_structs):
                idx_p = rng_e.integers(0, 5, size=(n_b_eps, len(rs), 5))
                r_idx = np.arange(len(rs))[None, :, None]
                k5_b = p5[r_idx, idx_p].sum(axis=2)
                k1_b = p1[r_idx, idx_p].sum(axis=2)
                e5_mat[:, j_pb] = _vectorized_eps_mle_clamped(rs, k5_b, n_arr, e5_o)
                e1_mat[:, j_pb] = _vectorized_eps_mle_clamped(rs, k1_b, n_arr, e1_o)
            b_lr_eps = np.log(e5_mat.mean(axis=1) / e1_mat.mean(axis=1))
            b_lr_eps_rw = lr_eps_obs + math.sqrt(5.0 / 4.0) * (b_lr_eps - lr_eps_obs)
            lo_e, hi_e = np.quantile(b_lr_eps_rw, [0.025, 0.975])
            tier_a_rw["eps_mle_s5_vs_s1"][m][ds] = {
                "eps_s5_pct": float(100.0 * eps5_mean),
                "eps_s1_pct": float(100.0 * eps1_mean),
                "log_ratio_pct": float(100.0 * lr_eps_obs),
                "rel_diff_pct": float(100.0 * (eps5_mean - eps1_mean) / eps1_mean),
                "ci95_lo_pct": float(100.0 * lo_e),
                "ci95_hi_pct": float(100.0 * hi_e),
            }

            # Appendix B: S6-Midpoint abs diff between Pair 2 and Disjoint pairs
            p2_ler = float(np.mean([c["modes"][m]["S6_midpoint"]["pair2_straddle_ler"] for c in sub]))
            dj_ler = float(np.mean([c["modes"][m]["S6_midpoint"]["disjoint_pairs_ler"] for c in sub]))
            midpoint_diffs[m][ds] = {
                "pair2_ler": p2_ler,
                "disjoint_ler": dj_ler,
                "abs_diff": float(abs(p2_ler - dj_ler)),
            }

            # Appendix B: 4-fold contiguous LSO (blocks 1..8) vs 5-fold LSO
            k5_in8 = sum(sum(c["modes"][m]["S5_lopo_25k"]["block_errors"][1:9]) for c in sub)
            kl_in8 = sum(sum(c["modes"][m]["S45_lso"]["block_errors"][1:9]) for c in sub)
            lr_4fold = 100.0 * math.log(k5_in8 / kl_in8)
            lr_5fold = b5l["log_ratio_pct"]
            lso4_diffs_pp[m][ds] = {
                "s5_vs_lso_4fold_pct": float(lr_4fold),
                "s5_vs_lso_5fold_pct": float(lr_5fold),
                "abs_diff_pp": float(abs(lr_4fold - lr_5fold)),
            }

            # Cluster sensitivity checks on A1_pair_wb and A2_hyp
            if m in ("A1_pair_wb", "A2_hyp"):
                c_e5 = np.array([c["modes"][m]["S5_lopo_25k"]["n_errors"] for c in sub], dtype=np.float64)
                c_e1 = np.array([c["modes"][m]["S1_even_odd"]["n_errors"] for c in sub], dtype=np.float64)
                pb_e5 = np.array([sum(r["modes"][m]["S5_lopo_25k"]["n_errors"] for r in by_pb[pb]) for pb in pb_keys], dtype=np.float64)
                pb_e1 = np.array([sum(r["modes"][m]["S1_even_odd"]["n_errors"] for r in by_pb[pb]) for pb in pb_keys], dtype=np.float64)
                tier_a_rw["cluster_sensitivity"].setdefault(m, {})[ds] = {
                    "pair_rw_se_pct": b51["se_rw_pct"],
                    "config_cluster": _cluster_se_log_ratio(c_e5, c_e1),
                    "patch_basis_cluster": _cluster_se_log_ratio(pb_e5, pb_e1),
                }

    holm_r10 = holm_bonferroni(r10_pdict)
    for m in ("A1_pair_mix", "A1_pair_wb", "A2_pair_avg", "A1_hyp", "A2_hyp"):
        for ds in ("3", "5", "7"):
            tier_a_rw["r10_t_ci"][m][ds]["s5_vs_s1"]["holm_p_15"] = float(holm_r10[f"{m}_d{ds}"])

    # Unconstrained 2-parameter Binomial MLE & Pooled-across-patches MLE check (A2_hyp & MWPM-2p & baselines)
    mle_check: dict = {}
    for label, fn_k in [
        ("MWPM_1p", lambda c: c["baselines"]["mwpm_1p_si1000"]["n_errors"]),
        ("MWPM_2p", lambda c: c["baselines"]["mwpm_2p_si1000"]["n_errors"]),
        ("A2_hyp_S5", lambda c: c["modes"]["A2_hyp"]["S5_lopo_25k"]["n_errors"]),
        ("A2_hyp_S1", lambda c: c["modes"]["A2_hyp"]["S1_even_odd"]["n_errors"]),
        ("Corr_SI1000", lambda c: c["baselines"]["shipped_corr_si1000"]["n_errors"]),
        ("Libra_RL", lambda c: c["baselines"]["shipped_libra_rl"]["n_errors"]),
    ]:
        mle_check[label] = {}
        n_hit_total = 0
        n_curves_total = 0
        for d in (3, 5, 7):
            sub = [c for c in s2["configs"] if c["distance"] == d]
            by_pb: dict[tuple[str, str], list[dict]] = {}
            for c in sub:
                by_pb.setdefault((c["patch"], c["basis"]), []).append(c)
            cl_eps, unc_eps, unc_f0 = [], [], []
            for rows in by_pb.values():
                rows.sort(key=lambda x: x["rounds"])
                rs = np.array([r["rounds"] for r in rows], dtype=np.float64)
                ks = np.array([fn_k(r) for r in rows], dtype=np.float64)
                ns = np.full(len(rs), 50000.0, dtype=np.float64)
                fc = _fit_unconstrained_binomial_mle(rs, ks, ns)
                cl_eps.append(fc["eps_clamped"])
                unc_eps.append(fc["eps_unconstrained"])
                unc_f0.append(fc["f0_unconstrained"])
                n_curves_total += 1
                if fc["clamped_hit_boundary"]:
                    n_hit_total += 1
            # Single pooled fit across all patches at distance d
            by_r_pool: dict[int, list[int]] = {}
            for c in sub:
                by_r_pool.setdefault(c["rounds"], []).append(fn_k(c))
            rs_p = np.array(sorted(by_r_pool.keys()), dtype=np.float64)
            ks_p = np.array([sum(by_r_pool[int(r)]) for r in rs_p], dtype=np.float64)
            ns_p = np.array([50000.0 * len(by_r_pool[int(r)]) for r in rs_p], dtype=np.float64)
            pool_fit = _fit_unconstrained_binomial_mle(rs_p, ks_p, ns_p)
            mle_check[label][str(d)] = {
                "eps_clamped_pct": float(100.0 * np.mean(cl_eps)),
                "eps_unconstrained_pct": float(100.0 * np.mean(unc_eps)),
                "mean_f0_unconstrained": float(np.mean(unc_f0)),
                "eps_pooled_clamped_pct": float(100.0 * pool_fit["eps_clamped"]),
                "eps_pooled_unconstrained_pct": float(100.0 * pool_fit["eps_unconstrained"]),
            }
        mle_check[label]["clamped_boundary_hits"] = f"{n_hit_total}/{n_curves_total}"

    # Unconstrained A2_hyp S5/S1 log-ratio shift
    for ds in ("3", "5", "7"):
        e5u = mle_check["A2_hyp_S5"][ds]["eps_unconstrained_pct"]
        e1u = mle_check["A2_hyp_S1"][ds]["eps_unconstrained_pct"]
        mle_check["A2_hyp_S5"][ds]["unconstrained_s5_vs_s1_log_pct"] = float(100.0 * math.log(e5u / e1u))

    # Burst outlier d3_at_q8_5/Z/r30
    sub3 = [c for c in s2["configs"] if c["distance"] == 3]
    tot_wb = sum(c["modes"]["A1_pair_wb"]["S5_lopo_25k"]["n_errors"] - c["modes"]["A1_pair_wb"]["S1_even_odd"]["n_errors"] for c in sub3)
    q85 = next(c for c in sub3 if c["config"] == "d3_at_q8_5/Z/r30")
    q85_diff = int(q85["modes"]["A1_pair_wb"]["S5_lopo_25k"]["n_errors"] - q85["modes"]["A1_pair_wb"]["S1_even_odd"]["n_errors"])
    tier_a_rw["a1_pair_wb_d3_outlier"] = {
        "config": "d3_at_q8_5/Z/r30",
        "config_diff_errors": q85_diff,
        "total_d3_diff_errors": int(tot_wb),
    }
    tier_a_rw["midpoint_bounds"] = {
        "per_mode": midpoint_diffs,
        "max_abs_diff": float(max(midpoint_diffs[m][ds]["abs_diff"] for m in midpoint_diffs for ds in ("3", "5", "7"))),
        "n_gt_0005": int(sum(1 for m in midpoint_diffs for ds in ("3", "5", "7") if midpoint_diffs[m][ds]["abs_diff"] > 0.0005)),
    }
    tier_a_rw["lso_4fold_bounds"] = {
        "per_mode": lso4_diffs_pp,
        "max_abs_diff_pp": float(max(lso4_diffs_pp[m][ds]["abs_diff_pp"] for m in lso4_diffs_pp for ds in ("3", "5", "7"))),
    }
    # Unconstrained Binomial MLE split shifts (with Rao-Wu CI + drop-burst sensitivity)
    unc_split_rw: dict = {}
    for m, d, init_e in [("A1_pair_mix", 3, 0.01), ("A2_pair_avg", 3, 0.01), ("A2_hyp", 7, 0.0024)]:
        key_u = f"{m}_d{d}"
        sub = [c for c in s2["configs"] if c["distance"] == d]
        by_pb: dict[tuple[str, str], list[dict]] = {}
        for c in sub:
            by_pb.setdefault((c["patch"], c["basis"]), []).append(c)
        pb_list = []
        for pb in sorted(by_pb):
            rows = sorted(by_pb[pb], key=lambda x: x["rounds"])
            rs = np.array([r["rounds"] for r in rows], dtype=np.float64)
            ns = np.full(len(rs), 50000.0)
            p5 = np.array([r["modes"][m]["S5_lopo_25k"]["pair_errors"] for r in rows], dtype=np.float64)
            p1 = np.array([r["modes"][m]["S1_even_odd"]["pair_errors"] for r in rows], dtype=np.float64)
            pl = np.array([r["modes"][m]["S45_lso"]["pair_errors"] for r in rows], dtype=np.float64)
            pb_list.append((rs, ns, p5, p1, pl))
        e5_o = float(np.mean([_vectorized_eps_mle_unconstrained(rs, p5.sum(1)[None, :], ns, init_e)[0] for rs, ns, p5, p1, pl in pb_list]))
        e1_o = float(np.mean([_vectorized_eps_mle_unconstrained(rs, p1.sum(1)[None, :], ns, init_e)[0] for rs, ns, p5, p1, pl in pb_list]))
        el_o = float(np.mean([_vectorized_eps_mle_unconstrained(rs, pl.sum(1)[None, :], ns, init_e)[0] for rs, ns, p5, p1, pl in pb_list]))
        obs_lr = math.log(e5_o / e1_o)
        obs_lso = math.log(e5_o / el_o)
        rng_u = np.random.default_rng(88000 + d + (10 if m == "A2_pair_avg" else 0))
        n_bu = 2000
        e5m = np.zeros((n_bu, len(pb_list)))
        e1m = np.zeros((n_bu, len(pb_list)))
        for j, (rs, ns, p5, p1, pl) in enumerate(pb_list):
            idx = rng_u.integers(0, 5, size=(n_bu, len(rs), 5))
            ri = np.arange(len(rs))[None, :, None]
            e5m[:, j] = _vectorized_eps_mle_unconstrained(rs, p5[ri, idx].sum(2), ns, e5_o)
            e1m[:, j] = _vectorized_eps_mle_unconstrained(rs, p1[ri, idx].sum(2), ns, e1_o)
        lr = np.log(e5m.mean(1) / e1m.mean(1))
        lr_rw = obs_lr + math.sqrt(5.0 / 4.0) * (lr - obs_lr)
        c_lr = lr_rw - lr_rw.mean()
        p2 = float(min(1.0, 2.0 * min((1 + np.sum(c_lr >= obs_lr)) / (n_bu + 1), (1 + np.sum(c_lr <= obs_lr)) / (n_bu + 1))))
        rec_u = {
            "s5_vs_s1_log_pct": float(100.0 * obs_lr),
            "ci95_lo_pct": float(100.0 * np.quantile(lr_rw, 0.025)),
            "ci95_hi_pct": float(100.0 * np.quantile(lr_rw, 0.975)),
            "p_two_sided": p2,
            "s5_vs_lso_log_pct": float(100.0 * obs_lso),
        }
        if d == 3:
            sub_nb = [c for c in sub if c["config"] != "d3_at_q8_5/Z/r30"]
            by_pb_nb: dict[tuple[str, str], list[dict]] = {}
            for c in sub_nb:
                by_pb_nb.setdefault((c["patch"], c["basis"]), []).append(c)
            e5_nb, e1_nb = [], []
            for rows in by_pb_nb.values():
                rows.sort(key=lambda x: x["rounds"])
                rs = np.array([r["rounds"] for r in rows], dtype=np.float64)
                ns = np.full(len(rs), 50000.0)
                k5 = np.array([r["modes"][m]["S5_lopo_25k"]["n_errors"] for r in rows], dtype=np.float64)[None, :]
                k1 = np.array([r["modes"][m]["S1_even_odd"]["n_errors"] for r in rows], dtype=np.float64)[None, :]
                e5_nb.append(_vectorized_eps_mle_unconstrained(rs, k5, ns, init_e)[0])
                e1_nb.append(_vectorized_eps_mle_unconstrained(rs, k1, ns, init_e)[0])
            rec_u["drop_q85_s5_vs_s1_log_pct"] = float(100.0 * math.log(np.mean(e5_nb) / np.mean(e1_nb)))
        unc_split_rw[key_u] = rec_u

    mle_check["unconstrained_split_rw"] = unc_split_rw
    tier_a_rw["binomial_mle_sensitivity"] = mle_check
    out["tier_a_extended"] = tier_a_rw

    # -------------------------------------------------------------------------
    # 4. Matched 48-config Neural (Rao-Wu + Single-Seed Propagation!), B2, B0
    # -------------------------------------------------------------------------
    s2_by_name = {c["config"]: c for c in s2["configs"]}
    matched48: dict = {}
    for d in (3, 5, 7):
        ds = str(d)
        sub = [c for c in s3a["configs"] if c["distance"] == d]
        names = [c["config"] for c in sub]

        def _b_seed_mean(c_rec: dict, split: str) -> float:
            ent = c_rec["tier_b_guided"][split]
            return float(np.mean([v["ler"] for v in ent.values()]))

        def _b_seed_mean_pairs(c_rec: dict, split: str) -> np.ndarray:
            ent = c_rec["tier_b_guided"][split]
            return np.mean([np.asarray(v["pair_errors"], dtype=np.float64) for v in ent.values()], axis=0)

        def _b_seed_mean_flips(c_rec: dict, split: str) -> float:
            ent = c_rec["tier_b_guided"][split]
            return float(np.mean([v["flips_vs_2p"] for v in ent.values()]))

        # Estimate per-config single-seed log-ratio variance from the 4 three-seed configs,
        # then propagate across both 3-seed (var/3) and 1-seed (var/1) configs by error weight!
        seed_vars = []
        for c in sub:
            e5_d = c["tier_b_guided"]["S5_lopo_25k"]
            e1_d = c["tier_b_guided"]["S1_even_odd"]
            if len(e5_d) >= 3:
                lrs_s = [math.log(max(e5_d[sk]["n_errors"], 1) / max(e1_d[sk]["n_errors"], 1)) for sk in sorted(e5_d.keys())]
                seed_vars.append(float(np.var(lrs_s, ddof=1)))
        sigma2_seed_cfg = float(np.mean(seed_vars)) if seed_vars else 0.0
        cfg_errs = np.array([float(_b_seed_mean_pairs(c, "S1_even_odd").sum()) for c in sub], dtype=np.float64)
        w_cfg = cfg_errs / cfg_errs.sum()
        n_seeds_cfg = np.array([len(c["tier_b_guided"]["S5_lopo_25k"]) for c in sub], dtype=np.float64)
        var_seed_pooled = float(sigma2_seed_cfg * np.sum((w_cfg ** 2) / n_seeds_cfg))
        sd_seed_pooled = math.sqrt(var_seed_pooled)

        e5_b = np.array([_b_seed_mean_pairs(c, "S5_lopo_25k") for c in sub])
        e1_b = np.array([_b_seed_mean_pairs(c, "S1_even_odd") for c in sub])
        el_b = np.array([_b_seed_mean_pairs(c, "S45_lso") for c in sub])

        b51_rw = _rao_wu_pair_boot(e5_b, e1_b, margin_m=margins[ds], seed=21000 + d, seed_sd_add=sd_seed_pooled)
        b5l_rw = _rao_wu_pair_boot(e5_b, el_b, margin_m=margins[ds], seed=22000 + d, seed_sd_add=sd_seed_pooled)

        all21_p_gt_margin[f"B_guided_d{d}"] = b51_rw["p_gt_margin"]
        all21_p_gt_0[f"B_guided_d{d}"] = b51_rw["p_gt_0"]
        all21_p_two[f"B_guided_d{d}"] = b51_rw["p_two_sided"]
        all21_p_tost[f"B_guided_d{d}"] = b51_rw["p_tost"]

        # Tier C Rao-Wu bootstraps
        tier_c_rw = {}
        for ck in ("C1_logistic", "C2_mlp"):
            e5_c = np.array([c["tier_c"][ck]["S5_lopo_25k"]["pair_errors"] for c in sub], dtype=np.float64)
            e1_c = np.array([c["tier_c"][ck]["S1_even_odd"]["pair_errors"] for c in sub], dtype=np.float64)
            el_c = np.array([c["tier_c"][ck]["S45_lso"]["pair_errors"] for c in sub], dtype=np.float64)
            e0_c = np.array([c["tier_c"][ck]["S0_25k"]["pair_errors"] for c in sub], dtype=np.float64)
            c51 = _rao_wu_pair_boot(e5_c, e1_c, margin_m=margins[ds], seed=23000 + d + (100 if ck == "C2_mlp" else 0))
            c5l = _rao_wu_pair_boot(e5_c, el_c, margin_m=margins[ds], seed=24000 + d + (100 if ck == "C2_mlp" else 0))
            k1_c, k0_c = float(e1_c.sum()), float(e0_c.sum())
            tier_c_rw[ck] = {
                "s0_ler": float(k0_c / (len(sub) * 50000.0)),
                "s1_ler": float(k1_c / (len(sub) * 50000.0)),
                "s5_ler": float(e5_c.sum() / (len(sub) * 50000.0)),
                "s5_vs_s1": c51,
                "s5_vs_lso": c5l,
                "s1_vs_s0_log_pct": float(100.0 * math.log(k1_c / k0_c)),
                "s1_vs_s0_rel_pct": float(100.0 * (k1_c - k0_c) / k0_c),
                "flips_s5_mean": float(np.mean([c["tier_c"][ck]["S5_lopo_25k"]["flips_vs_2p"] for c in sub])),
            }
            all21_p_gt_margin[f"{ck}_d{d}"] = c51["p_gt_margin"]
            all21_p_gt_0[f"{ck}_d{d}"] = c51["p_gt_0"]
            all21_p_two[f"{ck}_d{d}"] = c51["p_two_sided"]
            all21_p_tost[f"{ck}_d{d}"] = c51["p_tost"]

        b_s5 = float(np.mean([_b_seed_mean(c, "S5_lopo_25k") for c in sub]))
        b_s1 = float(np.mean([_b_seed_mean(c, "S1_even_odd") for c in sub]))
        b_s0 = float(np.mean([_b_seed_mean(c, "S0_25k") for c in sub]))
        m1 = float(np.mean([s2_by_name[n]["baselines"]["mwpm_1p_si1000"]["ler"] for n in names]))
        m2 = float(np.mean([s2_by_name[n]["baselines"]["mwpm_2p_si1000"]["ler"] for n in names]))
        a2h = float(np.mean([s2_by_name[n]["modes"]["A2_hyp"]["S5_lopo_25k"]["ler"] for n in names]))
        sc = float(np.mean([s2_by_name[n]["baselines"]["shipped_corr_si1000"]["ler"] for n in names]))
        sl = float(np.mean([s2_by_name[n]["baselines"]["shipped_libra_rl"]["ler"] for n in names]))

        def _matched_eps(ler_fn, rows_sub: list[dict] = sub) -> float:
            by_pb_m: dict[tuple[str, str], list[tuple[int, int, int]]] = {}
            for c in rows_sub:
                pb = (c["patch"], c["basis"])
                k_val = round(float(ler_fn(c)) * 50000)
                by_pb_m.setdefault(pb, []).append((c["rounds"], k_val, 50000))
            eps_vals = []
            for rows in by_pb_m.values():
                rows.sort()
                rs = np.array([r[0] for r in rows])
                ks = np.array([r[1] for r in rows])
                ns = np.array([r[2] for r in rows])
                eps_vals.append(fit_binomial_mle_ler(rs, ks, ns)["eps_mle"])
            return float(np.mean(eps_vals))

        eps48 = {
            "mwpm_1p": float(100.0 * _matched_eps(lambda c: s2_by_name[c["config"]]["baselines"]["mwpm_1p_si1000"]["ler"])),
            "mwpm_2p": float(100.0 * _matched_eps(lambda c: s2_by_name[c["config"]]["baselines"]["mwpm_2p_si1000"]["ler"])),
            "a2_pair_avg": float(100.0 * _matched_eps(lambda c: s2_by_name[c["config"]]["modes"]["A2_pair_avg"]["S5_lopo_25k"]["ler"])),
            "a2_hyp": float(100.0 * _matched_eps(lambda c: s2_by_name[c["config"]]["modes"]["A2_hyp"]["S5_lopo_25k"]["ler"])),
            "b_guided": float(100.0 * _matched_eps(lambda c: _b_seed_mean(c, "S5_lopo_25k"))),
            "ship_corr_si1000": float(100.0 * _matched_eps(lambda c: s2_by_name[c["config"]]["baselines"]["shipped_corr_si1000"]["ler"])),
            "ship_libra_rl": float(100.0 * _matched_eps(lambda c: s2_by_name[c["config"]]["baselines"]["shipped_libra_rl"]["ler"])),
        }

        flips_b = float(np.mean([_b_seed_mean_flips(c, "S5_lopo_25k") for c in sub]))
        flips_b_s1 = float(np.mean([_b_seed_mean_flips(c, "S1_even_odd") for c in sub]))
        flips_c1 = tier_c_rw["C1_logistic"]["flips_s5_mean"]
        flips_c1_s1 = float(np.mean([c["tier_c"]["C1_logistic"]["S1_even_odd"]["flips_vs_2p"] for c in sub]))
        flips_c2 = tier_c_rw["C2_mlp"]["flips_s5_mean"]
        flips_c2_s1 = float(np.mean([c["tier_c"]["C2_mlp"]["S1_even_odd"]["flips_vs_2p"] for c in sub]))
        err_2p_per_cfg = 50000.0 * m2

        core = [c for c in sub if "S2_random_perm" in c["tier_c"]["C2_mlp"]]
        c2_s1_core = float(np.mean([c["tier_c"]["C2_mlp"]["S1_even_odd"]["ler"] for c in core]))
        c2_s2_core = float(np.mean([c["tier_c"]["C2_mlp"]["S2_random_perm"]["ler"] for c in core]))

        matched48[ds] = {
            "n_configs": len(sub),
            "n_3seed_configs": int(sum(1 for x in n_seeds_cfg if x >= 3)),
            "sigma_seed_cfg_pct": float(100.0 * math.sqrt(sigma2_seed_cfg)),
            "sd_seed_pooled_pct": float(100.0 * sd_seed_pooled),
            "mwpm_1p_ler": m1,
            "mwpm_2p_ler": m2,
            "b_guided_s0_mean": b_s0,
            "b_guided_s1_mean": b_s1,
            "b_guided_s5_mean": b_s5,
            "b_guided_s5_vs_s1_rw": b51_rw,
            "b_guided_s5_vs_lso_rw": b5l_rw,
            "b_guided_s1_vs_s0_log_pct": float(100.0 * math.log(b_s1 / b_s0)),
            "b_guided_s1_vs_s0_rel_pct": float(100.0 * (b_s1 - b_s0) / b_s0),
            "b_guided_flips_s5_mean": flips_b,
            "b_guided_wins_vs_2p": int(sum(_b_seed_mean(c, "S5_lopo_25k") < s2_by_name[c["config"]]["baselines"]["mwpm_2p_si1000"]["ler"] for c in sub)),
            "b_guided_wins_vs_ship_corr": int(sum(_b_seed_mean(c, "S5_lopo_25k") < s2_by_name[c["config"]]["baselines"]["shipped_corr_si1000"]["ler"] for c in sub)),
            "b_guided_vs_ship_corr_pooled_ler_pct": float(100.0 * (b_s5 - sc) / sc),
            "b_guided_vs_ship_corr_eps_pct": float(100.0 * (eps48["b_guided"] - eps48["ship_corr_si1000"]) / eps48["ship_corr_si1000"]),
            "b_guided_vs_mwpm_2p_pooled_ler_pct": float(100.0 * (b_s5 - m2) / m2),
            "a2_hyp_s5_ler": a2h,
            "ship_corr_si1000_ler": sc,
            "ship_libra_rl_ler": sl,
            "eps_mle_matched48_pct": eps48,
            "tier_c_rw": tier_c_rw,
            "max_possible_shift_pct": {
                "B_guided": float(100.0 * (flips_b + flips_b_s1) / err_2p_per_cfg),
                "C1_logistic": float(100.0 * (flips_c1 + flips_c1_s1) / err_2p_per_cfg),
                "C2_mlp": float(100.0 * (flips_c2 + flips_c2_s1) / err_2p_per_cfg),
            },
            "c2_mlp_core_s2_vs_s1_log_pct": float(100.0 * math.log(c2_s2_core / c2_s1_core)),
            "c2_mlp_core_s2_vs_s1_rel_pct": float(100.0 * (c2_s2_core - c2_s1_core) / c2_s1_core),
        }
    out["matched48_neural"] = matched48

    # Complete 21-cell primary Holm families (under Rao-Wu + single-seed variance)
    h_gt_margin = holm_bonferroni(all21_p_gt_margin)
    h_gt_0 = holm_bonferroni(all21_p_gt_0)
    h_two = holm_bonferroni(all21_p_two)
    h_tost = holm_bonferroni(all21_p_tost)
    out["primary_21_holm"] = {
        "max_holm_tost": float(max(h_tost.values())),
        "min_holm_gt_margin": float(min(h_gt_margin.values())),
        "min_holm_gt_0": float(min(h_gt_0.values())),
        "min_holm_gt_0_cell": min(h_gt_0, key=h_gt_0.get),
        "sig_two_sided_cells": {k: float(v) for k, v in h_two.items() if v < 0.05},
        "by_cell": {
            k: {
                "raw_p_gt_0": float(all21_p_gt_0[k]),
                "holm_p_gt_0": float(h_gt_0[k]),
                "raw_p_two": float(all21_p_two[k]),
                "holm_p_two": float(h_two[k]),
                "holm_p_gt_margin": float(h_gt_margin[k]),
                "holm_p_tost": float(h_tost[k]),
            }
            for k in sorted(all21_p_tost.keys())
        },
    }

    # Matched 12-config B0 (with Rao-Wu!)
    b0_names = [c["config"] for c in s3c["configs"]]
    b0_m2 = float(np.mean([s2_by_name[n]["baselines"]["mwpm_2p_si1000"]["ler"] for n in b0_names]))
    b0_m1 = float(np.mean([s2_by_name[n]["baselines"]["mwpm_1p_si1000"]["ler"] for n in b0_names]))
    e5_b0 = np.array([c["splits"]["S5_lopo_25k"]["pair_errors"] for c in s3c["configs"]], dtype=np.float64)
    e1_b0 = np.array([c["splits"]["S1_even_odd"]["pair_errors"] for c in s3c["configs"]], dtype=np.float64)
    el_b0 = np.array([c["splits"]["S45_lso"]["pair_errors"] for c in s3c["configs"]], dtype=np.float64)
    b0_s5 = float(e5_b0.sum() / (len(b0_names) * 50000.0))
    b0_s1 = float(e1_b0.sum() / (len(b0_names) * 50000.0))
    out["matched12_b0"] = {
        "n_configs": len(b0_names),
        "mwpm_1p_ler": b0_m1,
        "mwpm_2p_ler": b0_m2,
        "b0_s1_ler": b0_s1,
        "b0_s5_ler": b0_s5,
        "b0_s5_vs_s1_rw": _rao_wu_pair_boot(e5_b0, e1_b0, margin_m=0.015, seed=25003),
        "b0_s5_vs_lso_rw": _rao_wu_pair_boot(e5_b0, el_b0, margin_m=0.015, seed=25103),
        "b0_s5_vs_mwpm_2p_pct": float(100.0 * (b0_s5 - b0_m2) / b0_m2),
        "b0_s5_vs_mwpm_1p_pct": float(100.0 * (b0_s5 - b0_m1) / b0_m1),
    }

    # B2 multi-round Rao-Wu (nested by round inside splits[split])
    b2_rw: dict = {}
    for d in (3, 5, 7):
        sub_b2 = [pb for pb in s3b["patch_bases"] if pb["distance"] == d]
        e5_list, e1_list, nsh_list = [], [], []
        for pb in sub_b2:
            for rk in sorted(pb["splits"]["S5_lopo_25k"].keys()):
                rec5 = pb["splits"]["S5_lopo_25k"][rk]
                rec1 = pb["splits"]["S1_even_odd"][rk]
                e5_list.append(rec5["pair_errors"])
                e1_list.append(rec1["pair_errors"])
                nsh_list.append(round(rec5["n_errors"] / max(rec5["ler"], 1e-12)))
        e5_2 = np.array(e5_list, dtype=np.float64)
        e1_2 = np.array(e1_list, dtype=np.float64)
        n_sh = sum(nsh_list)
        b2_rw[str(d)] = {
            "n_configs": len(e5_list),
            "s1_ler": float(e1_2.sum() / n_sh),
            "s5_ler": float(e5_2.sum() / n_sh),
            "s5_vs_s1_rw": _rao_wu_pair_boot(e5_2, e1_2, margin_m=margins[str(d)], seed=26000 + d),
        }
    out["tier_b2_rw"] = b2_rw

    # -------------------------------------------------------------------------
    # 5. Block-Local 2.5k DEM (4-straddle-pair Rao-Wu + config-clustered two-sided!)
    #    & RQ3 DEM (6-test step-down Holm) & RQ3 Co-GRU (9-test step-down Holm)
    # -------------------------------------------------------------------------
    local_rw: dict = {}
    for d in (3, 5, 7):
        sub = [c for c in s2["configs"] if c["distance"] == d]
        # Inner 8 blocks (1..8) grouped into 4 straddle pairs (1,2), (3,4), (5,6), (7,8)
        def _to_4pairs(field: str, rows: list[dict] = sub) -> np.ndarray:
            arr = np.zeros((len(rows), 4), dtype=np.float64)
            for i, c in enumerate(rows):
                be = c["local_adaptive"][field]
                if len(be) == 10:
                    be = be[1:9]
                arr[i] = [be[0] + be[1], be[2] + be[3], be[4] + be[5], be[6] + be[7]]
            return arr

        e_eo = _to_4pairs("same_block_eo_block_errors")
        e_cp = _to_4pairs("same_word_comp_2500_block_errors")
        e_un = _to_4pairs("adjacent_pair_2500_block_errors")
        n_sh = len(sub) * 8 * 5000.0
        u_vs_eo_rw = _rao_wu_pair_boot(e_un, e_eo, margin_m=margins[str(d)], seed=27000 + d)
        u_vs_cp_rw = _rao_wu_pair_boot(e_un, e_cp, margin_m=margins[str(d)], seed=27100 + d)
        u_vs_eo_cl = _cluster_se_log_ratio(e_un.sum(axis=1), e_eo.sum(axis=1))
        u_vs_cp_cl = _cluster_se_log_ratio(e_un.sum(axis=1), e_cp.sum(axis=1))
        local_rw[str(d)] = {
            "n_configs": len(sub),
            "same_eo_inner8_ler": float(e_eo.sum() / n_sh),
            "comp_2500_ler": float(e_cp.sum() / n_sh),
            "unseen_2500_ler": float(e_un.sum() / n_sh),
            "unseen_vs_eo_rw": u_vs_eo_rw,
            "unseen_vs_comp_rw": u_vs_cp_rw,
            "unseen_vs_eo_config_cluster": u_vs_eo_cl,
            "unseen_vs_comp_config_cluster": u_vs_cp_cl,
        }
    out["local_adaptive_rw"] = local_rw

    # RQ3 DEM (112 configs, Rao-Wu 5-pair + exact 6-test step-down Holm!)
    rq3_dem_rw: dict = {}
    rq3_dem_p_lt0: dict[str, float] = {}
    rq3_dem_p_two: dict[str, float] = {}
    rq3_ps_p_lt0: dict[str, float] = {}
    for d in (3, 5, 7):
        ds = str(d)
        sub = [c for c in s2["configs"] if c["distance"] == d and c["rounds"] in (10, 30, 50, 90)]
        e0 = np.array([c["rq3_dem_lopo"]["rung0_word_blind_avg"]["pair_errors"] for c in sub], dtype=np.float64)
        e0_ps = np.array([c["rq3_dem_lopo"]["rung0_post_stratified"]["pair_errors"] for c in sub], dtype=np.float64)
        e1 = np.array([c["rq3_dem_lopo"]["rung1_raw_ancilla_dem"]["pair_errors"] for c in sub], dtype=np.float64)
        e2 = np.array([c["rq3_dem_lopo"]["rung2_stabilizer_frame_dem"]["pair_errors"] for c in sub], dtype=np.float64)
        r1 = _rao_wu_pair_boot(e1, e0, margin_m=margins[ds], seed=28000 + d)
        r2 = _rao_wu_pair_boot(e2, e0, margin_m=margins[ds], seed=28100 + d)
        r1_ps = _rao_wu_pair_boot(e1, e0_ps, margin_m=margins[ds], seed=28200 + d)
        r2_ps = _rao_wu_pair_boot(e2, e0_ps, margin_m=margins[ds], seed=28300 + d)
        m2_ler = float(np.mean([c["baselines"]["mwpm_2p_si1000"]["ler"] for c in sub]))
        a2h_ler = float(np.mean([c["modes"]["A2_hyp"]["S5_lopo_25k"]["ler"] for c in sub]))
        r0_ler = float(e0.sum() / (len(sub) * 50000.0))
        rq3_dem_rw[ds] = {
            "n_configs": len(sub),
            "rung0_ler": r0_ler,
            "mwpm_2p_ler": m2_ler,
            "a2_hyp_s5_ler": a2h_ler,
            "rung0_vs_mwpm_2p_pct": float(100.0 * (r0_ler - m2_ler) / m2_ler),
            "rung1_vs_rung0": r1,
            "rung2_vs_rung0": r2,
            "rung1_vs_post_stratified": r1_ps,
            "rung2_vs_post_stratified": r2_ps,
        }
        rq3_dem_p_two[f"r1_d{d}"] = r1["p_two_sided"]
        rq3_dem_p_two[f"r2_d{d}"] = r2["p_two_sided"]
        rq3_dem_p_lt0[f"r1_d{d}"] = 0.5 * r1["p_two_sided"] if r1["log_ratio_pct"] < 0 else 1.0
        rq3_dem_p_lt0[f"r2_d{d}"] = 0.5 * r2["p_two_sided"] if r2["log_ratio_pct"] < 0 else 1.0
        rq3_ps_p_lt0[f"r1_d{d}"] = 0.5 * r1_ps["p_two_sided"] if r1_ps["log_ratio_pct"] < 0 else 1.0
        rq3_ps_p_lt0[f"r2_d{d}"] = 0.5 * r2_ps["p_two_sided"] if r2_ps["log_ratio_pct"] < 0 else 1.0
    h_rq3_two = holm_bonferroni(rq3_dem_p_two)
    h_rq3_imp = holm_bonferroni(rq3_dem_p_lt0)
    h_rq3_ps = holm_bonferroni(rq3_ps_p_lt0)
    for d in (3, 5, 7):
        ds = str(d)
        rq3_dem_rw[ds]["rung1_vs_rung0"]["holm6_p_two"] = float(h_rq3_two[f"r1_d{d}"])
        rq3_dem_rw[ds]["rung2_vs_rung0"]["holm6_p_two"] = float(h_rq3_two[f"r2_d{d}"])
        rq3_dem_rw[ds]["rung1_vs_rung0"]["holm6_p_imp"] = float(h_rq3_imp[f"r1_d{d}"])
        rq3_dem_rw[ds]["rung2_vs_rung0"]["holm6_p_imp"] = float(h_rq3_imp[f"r2_d{d}"])
        rq3_dem_rw[ds]["rung1_vs_post_stratified"]["holm6_p_imp"] = float(h_rq3_ps[f"r1_d{d}"])
        rq3_dem_rw[ds]["rung2_vs_post_stratified"]["holm6_p_imp"] = float(h_rq3_ps[f"r2_d{d}"])
    out["rq3_dem_rw"] = rq3_dem_rw

    # RQ3 Co-GRU (24 configs, all 3 arms, Rao-Wu 5-pair + 9-test Holm improvement & two-sided!)
    rq3_gru_all: dict = {}
    gru_p_imp: dict[str, float] = {}
    gru_p_two: dict[str, float] = {}
    for d in (3, 5, 7):
        ds = str(d)
        sub = [c for c in s3d["configs"] if c["distance"] == d]
        e0 = np.array([c["rungs"]["rung0_word_blind"]["S5_lopo_25k"]["pair_errors"] for c in sub], dtype=np.float64)
        rq3_gru_all[ds] = {"rung0_ler": float(e0.sum() / (len(sub) * 50000.0))}
        for a_i, arm in enumerate(("rung1_raw_ancilla", "rung2_frame_only", "rung2_raw_plus_frame")):
            ea = np.array([c["rungs"][arm]["S5_lopo_25k"]["pair_errors"] for c in sub], dtype=np.float64)
            res = _rao_wu_pair_boot(ea, e0, margin_m=margins[ds], seed=29000 + d * 10 + a_i)
            rq3_gru_all[ds][arm] = res
            gru_p_imp[f"{arm}_d{d}"] = 1.0 if res["log_ratio_pct"] >= 0 else 0.5 * res["p_two_sided"]
            gru_p_two[f"{arm}_d{d}"] = res["p_two_sided"]
    h_gru = holm_bonferroni(gru_p_imp)
    h_gru_two = holm_bonferroni(gru_p_two)
    for d in (3, 5, 7):
        for arm in ("rung1_raw_ancilla", "rung2_frame_only", "rung2_raw_plus_frame"):
            rq3_gru_all[str(d)][arm]["holm9_p_imp"] = float(h_gru[f"{arm}_d{d}"])
            rq3_gru_all[str(d)][arm]["holm9_p_two"] = float(h_gru_two[f"{arm}_d{d}"])
    out["rq3_gru_all_arms_s5_25k"] = rq3_gru_all

    # Pilot disclosure (A2_hyp d=5) + R=1 correlation p-value
    p_d5 = [c for c in kt["per_config"] if c["distance"] == 5]
    kt_a2_d5 = kt["k2_split_audit"]["A2_hyp"]["5"]
    r_r01 = float(summary["rq1"]["r01_out_of_sample_calibration"]["pearson_r_r01_vs_main_static"])
    n_r01 = int(summary["rq1"]["r01_out_of_sample_calibration"]["n_shared_physical_ancillas"])
    t_r01 = r_r01 * math.sqrt((n_r01 - 2) / max(1.0 - r_r01 ** 2, 1e-12))
    out["pilot_and_r01_notes"] = {
        "pilot_a2_hyp_d5": {
            "k_s5": int(sum(round(c["tier_a"]["A2_hyp"]["S5_lopo_25k"]["ler"] * 50000) for c in p_d5)),
            "k_s1": int(sum(round(c["tier_a"]["A2_hyp"]["S1_even_odd"]["ler"] * 50000) for c in p_d5)),
            "k_lso": int(sum(round(c["tier_a"]["A2_hyp"]["S45_lso"]["ler"] * 50000) for c in p_d5)),
            "s5_vs_s1_log_pct": float(100.0 * kt_a2_d5["s5_vs_s1"]["log_ratio"]),
            "s5_vs_s1_ci95_pct": [
                float(100.0 * kt_a2_d5["s5_vs_s1"]["ci95_lo_log_ratio"]),
                float(100.0 * kt_a2_d5["s5_vs_s1"]["ci95_hi_log_ratio"]),
            ],
            "s5_vs_s1_holm_p": float(kt["k2_holm_pvals_detectable"]["A2_hyp_d5"]),
            "s5_vs_lso_log_pct": float(100.0 * kt_a2_d5["s5_vs_lso"]["log_ratio"]),
        },
        "r01_pearson_p": float(2.0 * sp_stats.t.sf(abs(t_r01), n_r01 - 2)),
    }

    out_path = root / "results" / "main" / "audit_supplements.json"
    out_path.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("WROTE:", out_path)
    # Print concise verification summary
    print("\n=== IDENTIFIED LAW-2 VARIANCE SHARES (SUM TO 100%) ===")
    for ds in ("3", "5", "7"):
        r = out["rq1_full_scope"][ds]
        es = r["early_static"]
        bk = r["bulk_all_ancillas"]
        sh = r["bulk_short_r_le_50"]
        lg = r["bulk_long_r_ge_130"]
        print(
            f"d={ds}: early_st_frac={100*r['early_static_frac_bulk_detectors']:.2f}% | "
            f"early_st word={100*es['word_share_id']:.1f}% [{100*es['word_share_id_ci95'][0]:.1f},{100*es['word_share_id_ci95'][1]:.1f}] | "
            f"full_bulk word={100*bk['word_share_id']:.1f}% drift+bd={100*bk['non_word_drift_share_id']:.1f}% "
            f"[{100*bk['non_word_drift_share_id_ci95'][0]:.1f},{100*bk['non_word_drift_share_id_ci95'][1]:.1f}] | "
            f"R<=50 drift+bd={100*sh['non_word_drift_share_id']:.1f}% R>=130 drift+bd={100*lg['non_word_drift_share_id']:.1f}%"
        )
    print("\n=== WEIGHT-4 MATCHED S vs A ===")
    print(json.dumps(out["weight_matched_readout_reset"], indent=2))
    print("\n=== 21-CELL PRIMARY HOLM SUMMARY ===")
    print(json.dumps({k: v for k, v in out["primary_21_holm"].items() if k != "by_cell"}, indent=2))
    print("\n=== R=10 d=7 t_8 CIs ===")
    for m in ("A1_pair_mix", "A1_hyp", "A2_hyp"):
        print(m, out["tier_a_extended"]["r10_t_ci"][m]["7"])
    print("\n=== B-GUIDED RAO-WU + SINGLE-SEED CIs ===")
    for ds in ("3", "5", "7"):
        m4 = out["matched48_neural"][ds]
        print(f"d={ds}: seed_sd_pooled={m4['sd_seed_pooled_pct']:.3f}% | S5/S1={m4['b_guided_s5_vs_s1_rw']['log_ratio_pct']:+.2f}% [{m4['b_guided_s5_vs_s1_rw']['ci95_lo_pct']:+.2f}, {m4['b_guided_s5_vs_s1_rw']['ci95_hi_pct']:+.2f}] | vs_corr_eps={m4['b_guided_vs_ship_corr_eps_pct']:+.2f}%")
    print("\n=== BINOMIAL MLE SENSITIVITY ===")
    print(json.dumps(out["tier_a_extended"]["binomial_mle_sensitivity"], indent=2))
    print("\n=== LOCAL DEM RAO-WU & CONFIG-CLUSTER ===")
    for ds in ("3", "5", "7"):
        lc = out["local_adaptive_rw"][ds]
        print(f"d={ds}: U/EO={lc['unseen_vs_eo_rw']['log_ratio_pct']:+.2f}% (RW p_two={lc['unseen_vs_eo_rw']['p_two_sided']:.4f}, cl_p={lc['unseen_vs_eo_config_cluster']['p_two_sided']:.4f}) | U/C={lc['unseen_vs_comp_rw']['log_ratio_pct']:+.2f}% (cl_p={lc['unseen_vs_comp_config_cluster']['p_two_sided']:.4f})")
    print("\n=== RQ3 DEM 6-TEST HOLM ===")
    for ds in ("3", "5", "7"):
        q = out["rq3_dem_rw"][ds]
        print(f"d={ds}: R0_vs_2p={q['rung0_vs_mwpm_2p_pct']:+.1f}% | R1={q['rung1_vs_rung0']['log_ratio_pct']:+.2f}% (p_two={q['rung1_vs_rung0']['p_two_sided']:.4f}, holm6_imp={q['rung1_vs_rung0']['holm6_p_imp']:.4f}) | R2={q['rung2_vs_rung0']['log_ratio_pct']:+.2f}% (p_two={q['rung2_vs_rung0']['p_two_sided']:.4f}, holm6_imp={q['rung2_vs_rung0']['holm6_p_imp']:.4f})")


if __name__ == "__main__":
    main()
