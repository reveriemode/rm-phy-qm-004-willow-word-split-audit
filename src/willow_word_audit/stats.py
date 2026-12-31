"""Exact Binomial MLE per-cycle LER fitting, cluster/block bootstraps, TOST,
Holm-Bonferroni adjustment, and strict RFC-8259 JSON serialization."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import minimize


def _sanitize_rfc8259(obj: object) -> object:
    if isinstance(obj, dict):
        return {str(k): _sanitize_rfc8259(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_rfc8259(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite float encountered in JSON serialization: {v}")
        return v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_rfc8259(obj.tolist())
    return obj


def save_json(path: Path | str, payload: dict) -> None:
    """Write strictly RFC-8259 compliant JSON (allow_nan=False)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    clean = _sanitize_rfc8259(payload)
    txt = json.dumps(clean, indent=2, sort_keys=False, allow_nan=False)
    p.write_text(txt + "\n", encoding="utf-8")


def holm_bonferroni(raw_pvals: dict[str, float]) -> dict[str, float]:
    """Step-down Holm-Bonferroni FWER-adjusted p-values."""
    items = sorted(raw_pvals.items(), key=lambda kv: float(kv[1]))
    m = len(items)
    adj: dict[str, float] = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        running_max = max(running_max, min(1.0, float(p) * float(m - idx)))
        adj[k] = running_max
    return adj


def fit_binomial_mle_ler(
    rounds: np.ndarray,
    n_errors: np.ndarray,
    n_shots: np.ndarray,
) -> dict[str, float]:
    """Exact Binomial MLE for F(R) = F_0 * (1 - 2*eps)^R, p_R = 0.5 * (1 - F(R)).

    Never evaluates log(F_hat(R)), avoiding F_hat <= 0 singularities and Jensen log bias
    at high-R saturation (Neon P0-5). Also returns secondary WLS check restricted to
    F_hat >= 5 * SE (Opus P1-7).
    """
    r_arr = np.asarray(rounds, dtype=np.float64)
    k_arr = np.asarray(n_errors, dtype=np.float64)
    n_arr = np.asarray(n_shots, dtype=np.float64)

    def nll_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
        # theta = [logit_F0, logit_2eps] -> F0 in (0, 1), two_eps in (0, 1)
        u0, u1 = float(theta[0]), float(theta[1])
        f0 = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, u0))))
        two_eps = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, u1))))
        one_minus_2e = max(1e-12, 1.0 - two_eps)
        pow_r = np.power(one_minus_2e, r_arr)
        f_r = f0 * pow_r
        p_r = np.clip(0.5 * (1.0 - f_r), 1e-12, 1.0 - 1e-12)
        nll = -float(np.sum(k_arr * np.log(p_r) + (n_arr - k_arr) * np.log(1.0 - p_r)))

        # d(nll)/dp_r = -(k/p - (n-k)/(1-p))
        dnll_dp = -(k_arr / p_r - (n_arr - k_arr) / (1.0 - p_r))
        # dp/df0 = -0.5 * pow_r; df0/du0 = f0 * (1 - f0)
        g0 = float(np.sum(dnll_dp * (-0.5 * pow_r))) * f0 * (1.0 - f0)
        # dp/d(two_eps) = +0.5 * f0 * r * (1 - 2e)^(r - 1); d(two_eps)/du1 = two_eps * (1 - two_eps)
        dp_d2e = 0.5 * f0 * r_arr * np.power(one_minus_2e, r_arr - 1.0)
        g1 = float(np.sum(dnll_dp * dp_d2e)) * two_eps * (1.0 - two_eps)
        return nll, np.array([g0, g1], dtype=np.float64)

    # Multi-start initialization from rough single-point eps
    p_hat = np.clip(k_arr / np.maximum(n_arr, 1.0), 1e-6, 0.4999)
    f_hat = np.clip(1.0 - 2.0 * p_hat, 1e-4, 0.9999)
    rough_eps = float(np.median(0.5 * (1.0 - np.power(f_hat, 1.0 / np.maximum(r_arr, 1.0)))))
    rough_eps = max(1e-5, min(0.25, rough_eps))

    best_res = None
    for init_f0 in (0.98, 0.92):
        for mult in (0.7, 1.0, 1.4):
            e0 = max(1e-5, min(0.45, rough_eps * mult))
            u0 = math.log(init_f0 / (1.0 - init_f0))
            u1 = math.log((2.0 * e0) / (1.0 - 2.0 * e0))
            res = minimize(
                nll_and_grad,
                x0=np.array([u0, u1], dtype=np.float64),
                jac=True,
                method="L-BFGS-B",
                bounds=[(-10.0, 10.0), (-14.0, 6.0)],
            )
            if best_res is None or res.fun < best_res.fun:
                best_res = res

    assert best_res is not None
    u0_opt, u1_opt = float(best_res.x[0]), float(best_res.x[1])
    f0_mle = 1.0 / (1.0 + math.exp(-u0_opt))
    eps_mle = 0.5 / (1.0 + math.exp(-u1_opt))

    # Secondary WLS check on ln(F_hat) restricted to F_hat >= 5 * SE (Opus P1-7)
    se_f = 2.0 * np.sqrt(np.maximum(p_hat * (1.0 - p_hat), 1e-12) / np.maximum(n_arr, 1.0))
    valid_wls = (1.0 - 2.0 * (k_arr / np.maximum(n_arr, 1.0))) >= (5.0 * se_f)
    if int(np.sum(valid_wls)) >= 2:
        rv = r_arr[valid_wls]
        fv = 1.0 - 2.0 * (k_arr[valid_wls] / n_arr[valid_wls])
        pv = k_arr[valid_wls] / n_arr[valid_wls]
        var_logf = 4.0 * np.maximum(pv * (1.0 - pv), 1e-12) / (n_arr[valid_wls] * fv * fv)
        w = 1.0 / var_logf
        y = np.log(fv)
        sw = float(np.sum(w))
        sr = float(np.sum(w * rv))
        sy = float(np.sum(w * y))
        srr = float(np.sum(w * rv * rv))
        sry = float(np.sum(w * rv * y))
        denom = sw * srr - sr * sr
        if denom > 1e-18:
            slope = (sw * sry - sr * sy) / denom
            intercept = (sy - slope * sr) / sw
            eps_wls = float(0.5 * (1.0 - math.exp(min(0.0, slope))))
            f0_wls = float(min(1.0, math.exp(intercept)))
        else:
            eps_wls, f0_wls = eps_mle, f0_mle
    else:
        eps_wls, f0_wls = eps_mle, f0_mle

    return {
        "eps_mle": float(eps_mle),
        "f0_mle": float(f0_mle),
        "eps_wls": float(eps_wls),
        "f0_wls": float(f0_wls),
        "n_valid_wls": int(np.sum(valid_wls)),
        "neg_log_lik": float(best_res.fun),
    }


def webb6_wild_cluster_bootstrap(
    cluster_vals: np.ndarray,
    null_margin: float = 0.0,
    n_boot: int = 10000,
    seed: int = 20261231,
) -> dict[str, float]:
    """Webb 6-point wild cluster bootstrap for small cluster counts (e.g., G = 9 d=3 patches)."""
    x = np.asarray(cluster_vals, dtype=np.float64)
    g = len(x)
    mean_x = float(np.mean(x))
    sd_x = float(np.std(x, ddof=1)) if g > 1 else 0.0
    se_x = sd_x / math.sqrt(g) if g > 1 else 0.0

    # Webb (2023) 6-point distribution: +/- sqrt(1.5), +/- 1, +/- sqrt(0.5)
    webb_pts = np.array(
        [-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    w = rng.choice(webb_pts, size=(n_boot, g))

    # Confidence interval via centered wild perturbations around sample mean
    resid = x - mean_x
    boot_means = mean_x + np.mean(w * resid[None, :], axis=1)
    ci95_lo, ci95_hi = np.percentile(boot_means, [2.5, 97.5])
    ci90_lo, ci90_hi = np.percentile(boot_means, [5.0, 95.0])

    # One-sided p-value testing H0: mu <= null_margin via wild t-statistic
    if se_x > 1e-15:
        t_obs = (mean_x - null_margin) / se_x
        resid_h0 = x - null_margin
        b_samples = null_margin + w * resid_h0[None, :]
        b_means = np.mean(b_samples, axis=1)
        b_se = np.std(b_samples, axis=1, ddof=1) / math.sqrt(g)
        b_t = np.where(b_se > 1e-15, (b_means - null_margin) / b_se, 0.0)
        p_greater = float((1 + np.sum(b_t >= t_obs)) / (n_boot + 1))
        p_less = float((1 + np.sum(b_t <= t_obs)) / (n_boot + 1))
    else:
        t_obs = 0.0
        p_greater = 0.0 if mean_x > null_margin else 1.0
        p_less = 0.0 if mean_x < null_margin else 1.0

    return {
        "n_clusters": int(g),
        "mean": mean_x,
        "sd": sd_x,
        "se": se_x,
        "t_obs": float(t_obs),
        "ci95_lo": float(ci95_lo),
        "ci95_hi": float(ci95_hi),
        "ci90_lo": float(ci90_lo),
        "ci90_hi": float(ci90_hi),
        "p_greater": p_greater,
        "p_less": p_less,
    }


def paired_log_ratio_bootstrap(
    err_s5_by_block: np.ndarray,
    err_s1_by_block: np.ndarray,
    n_shots_by_block: np.ndarray,
    margin_m: float,
    n_boot: int = 10000,
    seed: int = 20261231,
    seed_var_add: float = 0.0,
) -> dict[str, float]:
    """Config-stratified word-pair block bootstrap for log(LER_S5 / LER_S1) with TOST &
    optional additive seed-variance inflation (Opus P0-7, Neon P0-3, P0-4).

    Inputs have shape (n_configs, 5) representing the 5 independent 10,000-shot word pairs.
    """
    e5 = np.asarray(err_s5_by_block, dtype=np.float64)
    e1 = np.asarray(err_s1_by_block, dtype=np.float64)
    ns = np.asarray(n_shots_by_block, dtype=np.float64)
    n_cfg, n_pairs = e5.shape
    assert n_pairs == 5

    ler5 = float(np.sum(e5) / np.sum(ns))
    ler1 = float(np.sum(e1) / np.sum(ns))
    log_ratio_obs = math.log(max(ler5, 1e-12) / max(ler1, 1e-12))
    rel_diff_obs = (ler5 - ler1) / max(ler1, 1e-12)

    rng = np.random.default_rng(seed)
    # Draw (n_boot, n_cfg, 5) indices in 0..4 with replacement per config
    idx = rng.integers(0, n_pairs, size=(n_boot, n_cfg, n_pairs))
    cfg_idx = np.arange(n_cfg)[None, :, None]
    b_e5 = np.sum(e5[cfg_idx, idx], axis=(1, 2))
    b_e1 = np.sum(e1[cfg_idx, idx], axis=(1, 2))
    b_ns = np.sum(ns[cfg_idx, idx], axis=(1, 2))
    b_eta = np.log(np.maximum(b_e5 / b_ns, 1e-12) / np.maximum(b_e1 / b_ns, 1e-12))

    if seed_var_add > 0.0:
        b_eta = b_eta + rng.normal(0.0, math.sqrt(seed_var_add), size=n_boot)

    se_eta = float(np.std(b_eta, ddof=1))
    ci95_lo, ci95_hi = np.percentile(b_eta, [2.5, 97.5])
    ci90_lo, ci90_hi = np.percentile(b_eta, [5.0, 95.0])
    log_m = math.log(1.0 + margin_m)

    # Centered bootstrap distribution under H0 shifts
    centered = b_eta - np.mean(b_eta)
    p_gt_0 = float((1 + np.sum(centered >= log_ratio_obs)) / (n_boot + 1))
    p_lt_0 = float((1 + np.sum(centered <= log_ratio_obs)) / (n_boot + 1))
    p_gt_margin = float((1 + np.sum(centered >= (log_ratio_obs - log_m))) / (n_boot + 1))
    p_tost_lo = float((1 + np.sum(centered >= (log_ratio_obs + log_m))) / (n_boot + 1))
    p_tost_hi = float((1 + np.sum(centered <= (log_ratio_obs - log_m))) / (n_boot + 1))
    p_tost = max(p_tost_lo, p_tost_hi)

    return {
        "ler_s5": ler5,
        "ler_s1": ler1,
        "abs_diff": float(ler5 - ler1),
        "rel_diff": float(rel_diff_obs),
        "log_ratio": float(log_ratio_obs),
        "se_log_ratio": se_eta,
        "half_width_95_log_ratio": float(0.5 * (ci95_hi - ci95_lo)),
        "ci95_lo_log_ratio": float(ci95_lo),
        "ci95_hi_log_ratio": float(ci95_hi),
        "ci90_lo_log_ratio": float(ci90_lo),
        "ci90_hi_log_ratio": float(ci90_hi),
        "margin_m": float(margin_m),
        "p_detectable_gt_0": p_gt_0,
        "p_detectable_lt_0": p_lt_0,
        "p_h2a_gt_margin": p_gt_margin,
        "p_h2b_tost": float(p_tost),
        "tost_pass_unadjusted": bool(ci90_lo > -log_m and ci90_hi < log_m),
    }
