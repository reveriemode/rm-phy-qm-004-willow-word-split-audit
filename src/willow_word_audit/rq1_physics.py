"""RQ1 physics engine: exact signed within-boundary readout/reset contrasts,
word re-randomization tests, exponential word-lock fade, chronology autocorrelation,
burst filtering, equal-lag variance decomposition, and held-out per-ancilla word probes."""

from __future__ import annotations

import math

import numpy as np

from .circuit_physics import CircuitPhysics


def compute_chronology_autocorr(
    det: np.ndarray,
    lags: tuple[int, ...] = (1, 2, 5, 10, 50, 200, 1000),
) -> dict[str, float]:
    """Label-free within-block shot-order autocorrelation of per-shot detection counts (Opus P0-5e)."""
    counts = np.sum(det, axis=1, dtype=np.float64).reshape(10, 5000)
    out: dict[str, float] = {}
    for lag in lags:
        corrs = []
        for b in range(10):
            x = counts[b, :-lag]
            y = counts[b, lag:]
            x0 = x - np.mean(x)
            y0 = y - np.mean(y)
            denom = math.sqrt(float(np.sum(x0 * x0) * np.sum(y0 * y0)))
            if denom > 1e-12:
                corrs.append(float(np.sum(x0 * y0) / denom))
        out[f"lag_{lag}"] = float(np.mean(corrs)) if corrs else 0.0
    return out


def build_burst_keep_mask(det: np.ndarray, mad_mult: float = 6.0, min_run: int = 3, buf: int = 50) -> np.ndarray:
    """Flag runs of >= min_run shots with c_s > median_b + mad_mult * MAD_b with +/- buf buffer (Opus P1-8)."""
    counts = np.sum(det, axis=1, dtype=np.float64)
    n = len(counts)
    flagged = np.zeros(n, dtype=bool)
    for b in range(10):
        s0, s1 = b * 5000, (b + 1) * 5000
        cb = counts[s0:s1]
        med = float(np.median(cb))
        mad = float(np.median(np.abs(cb - med)))
        # Guard against MAD == 0 on very low-noise d=3 r10 blocks using std fallback
        scale = mad if mad > 0.0 else max(1.0, float(np.std(cb)))
        thresh = med + mad_mult * scale
        flagged[s0:s1] = cb > thresh

    cut = np.zeros(n, dtype=bool)
    i = 0
    while i < n:
        if flagged[i]:
            j = i
            while j < n and flagged[j]:
                j += 1
            if (j - i) >= min_run:
                cut[max(0, i - buf) : min(n, j + buf)] = True
            i = j
        else:
            i += 1
    return ~cut


def _half_block_rates_and_tl_edges(
    det: np.ndarray,
    phys: CircuitPhysics,
    keep_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-half-block (20, R+1, M) marginal detector rates and (20, R, M) time-like
    edge probabilities p_tl(t, t+1) via exact 2-point spin-moment inversion."""
    rounds = phys.rounds
    n_anc = phys.n_ancillas
    det_grid = phys.det_grid  # (R+1, M)

    # Map detectors cleanly into (50000, R+1, M) with valid mask
    valid_det = det_grid >= 0
    safe_idx = np.where(valid_det, det_grid, 0)
    # Only compute half-block averages (never allocate giant float64 (50000, R+1, M)!)
    marg = np.zeros((20, rounds + 1, n_anc), dtype=np.float64)
    tl_edge = np.zeros((20, rounds, n_anc), dtype=np.float64)
    n_eff = np.zeros(20, dtype=np.float64)

    # Adjacent time-like pairs exist where det_grid[t, a] >= 0 and det_grid[t+1, a] >= 0
    valid_tl = valid_det[:-1, :] & valid_det[1:, :]  # (R, M)
    idx_t = np.where(valid_tl, det_grid[:-1, :], 0)
    idx_tp1 = np.where(valid_tl, det_grid[1:, :], 0)

    for hb in range(20):
        s0, s1 = hb * 2500, (hb + 1) * 2500
        if keep_mask is not None:
            m_hb = keep_mask[s0:s1]
            sub = det[s0:s1][m_hb]
        else:
            sub = det[s0:s1]
        nh = float(sub.shape[0])
        n_eff[hb] = nh
        if nh < 10.0:
            continue
        p_vec = np.mean(sub, axis=0, dtype=np.float64)  # (N_det,)
        p_grid = p_vec[safe_idx]
        p_grid = np.where(valid_det, p_grid, 0.0)
        marg[hb] = p_grid

        # Pairwise coincidence <d_t * d_{t+1}> strictly along time-like edges (R, M)
        # Flatten valid time-like pairs for vectorized computation
        ts, as_ = np.nonzero(valid_tl)
        d0 = idx_t[ts, as_]
        d1 = idx_tp1[ts, as_]
        coinc = np.mean(sub[:, d0] & sub[:, d1], axis=0, dtype=np.float64)
        p0 = p_vec[d0]
        p1 = p_vec[d1]
        # Exact Spitz-Chen 2-point spin-moment inversion:
        # m0 = 1 - 2 p0, m1 = 1 - 2 p1, m01 = 1 - 2(p0 + p1) + 4*coinc
        # (1 - 2*p_edge)^2 = (m0 * m1) / m01
        m0 = 1.0 - 2.0 * p0
        m1 = 1.0 - 2.0 * p1
        m01 = np.maximum(1e-9, 1.0 - 2.0 * (p0 + p1) + 4.0 * coinc)
        ratio = np.clip((m0 * m1) / m01, 1e-9, 1.0)
        p_e = 0.5 - 0.5 * np.sqrt(ratio)
        tl_edge[hb, ts, as_] = p_e

    return marg, tl_edge, n_eff


def _signed_boundary_beta(
    rate_hb: np.ndarray,
    dy_pairs: np.ndarray,
    anc_mask: np.ndarray,
) -> tuple[float, float, float]:
    """Compute boundary-batch-free signed slope beta = sum(dy * dY_dem) / sum(dy^2) across the
    4 pair boundaries k=0..3 (transitions hb 3->4, 7->8, 11->12, 15->16; Opus P0-5b).

    rate_hb: (20, M) array of rates per half-block and ancilla
    dy_pairs: (4, M) array of y(w_{2k+2}) - y(w_{2k}) in {-1, 0, +1}
    anc_mask: bool (M,) mask of target ancillas
    Returns (beta, num, denom) so betas aggregate linearly across configs with exact weights.
    """
    bp_prev = np.array([3, 7, 11, 15], dtype=np.int32)
    bp_next = bp_prev + 1
    dY = rate_hb[bp_next] - rate_hb[bp_prev]  # (4, M)

    num = 0.0
    denom = 0.0
    for k in range(4):
        dy_k = dy_pairs[k]
        # Demean by boundary-k mean over ALL ancillas with dy == 0 (S_rand + unchanged S_comm)
        zero_mask = (dy_k == 0)
        shift_k = float(np.mean(dY[k, zero_mask])) if np.any(zero_mask) else 0.0
        dY_dem = dY[k] - shift_k
        m = anc_mask & (dy_k != 0)
        if np.any(m):
            num += float(np.sum(dy_k[m] * dY_dem[m]))
            denom += float(np.sum(dy_k[m] * dy_k[m]))
    beta = (num / denom) if denom > 0.0 else 0.0
    return beta, num, denom


def _equal_lag_decomposition(
    Y_hb: np.ndarray,
    p_pool: np.ndarray,
    n_half: float = 2500.0,
) -> dict[str, float]:
    """Exact corrected equal-lag (2,500-shot) jump & nested 10-block variance decomposition
    (Neon P0-1, P0-2; Opus P0-5)."""
    # Y_hb: (20, K), p_pool: (K,)
    K = max(1, Y_hb.shape[1])
    # Deterministic 50k binomial single-step variance baseline per component
    v_e = float(np.mean(2.0 * p_pool * (1.0 - p_pool) / n_half))
    v_e = max(v_e, 1e-12)

    int_idx = np.arange(0, 20, 2)  # 10 interior transitions (2b -> 2b+1)
    int_no0_idx = np.arange(2, 20, 2)  # 9 interior transitions excluding Block 0 warmup
    comp_idx = np.array([1, 5, 9, 13, 17])  # 5 within-pair complement boundaries
    comp_no0_idx = np.array([5, 9, 13, 17])  # 4 excluding Block 0->1
    pair_idx = np.array([3, 7, 11, 15])  # 4 between-pair boundaries

    j_int = float(np.mean((Y_hb[int_idx + 1] - Y_hb[int_idx]) ** 2))
    j_int_no0 = float(np.mean((Y_hb[int_no0_idx + 1] - Y_hb[int_no0_idx]) ** 2))
    j_comp = float(np.mean((Y_hb[comp_idx + 1] - Y_hb[comp_idx]) ** 2))
    j_comp_no0 = float(np.mean((Y_hb[comp_no0_idx + 1] - Y_hb[comp_no0_idx]) ** 2))
    j_pair = float(np.mean((Y_hb[pair_idx + 1] - Y_hb[pair_idx]) ** 2))

    # Normalized by binomial baseline (Neon P0-2)
    jn_int = j_int / v_e
    jn_int_no0 = j_int_no0 / v_e
    jn_comp = j_comp / v_e
    jn_comp_no0 = j_comp_no0 / v_e
    jn_pair = j_pair / v_e

    # Orthogonal unbiased variance components (Neon P0-1):
    # E[J_comp - J_int] = 4*sigma2_comp (+ sigma2_bd)
    # E[J_pair - J_int] = 2*sigma2_stab + 2*sigma2_comp (+ sigma2_bd)
    # Boundary-batch-free stabilizer contrast: E[J_pair - J_comp] = 2*sigma2_stab - 2*sigma2_comp
    sigma2_comp = 0.25 * (j_comp - j_int)
    sigma2_stab = 0.5 * j_pair - 0.25 * j_comp - 0.25 * j_int
    # Shot-noise-free cross-half systematic 10-block variance (Neon P0-1)
    y0 = Y_hb[0::2]  # (10, K)
    y1 = Y_hb[1::2]  # (10, K)
    y0_c = y0 - np.mean(y0, axis=0, keepdims=True)
    y1_c = y1 - np.mean(y1, axis=0, keepdims=True)
    v_sys_blocks = float(np.mean(np.sum(y0_c * y1_c, axis=0) / 9.0))
    v_drift_blocks = v_sys_blocks - (8.0 / 9.0) * sigma2_stab - (10.0 / 9.0) * sigma2_comp

    # 10% trimmed mean & median of standardized chi^2_1 components (Opus P1-8)
    z2_pair = ((Y_hb[pair_idx + 1] - Y_hb[pair_idx]) ** 2) / v_e
    z2_int = ((Y_hb[int_idx + 1] - Y_hb[int_idx]) ** 2) / v_e
    flat_p = np.sort(z2_pair.ravel())
    flat_i = np.sort(z2_int.ravel())
    t_p = max(1, len(flat_p) // 10)
    t_i = max(1, len(flat_i) // 10)
    trim_pair = float(np.mean(flat_p[t_p:-t_p])) if len(flat_p) > 2 * t_p else float(np.mean(flat_p))
    trim_int = float(np.mean(flat_i[t_i:-t_i])) if len(flat_i) > 2 * t_i else float(np.mean(flat_i))

    return {
        "n_components": int(K),
        "v_binomial": float(v_e),
        "j_int": j_int,
        "j_comp": j_comp,
        "j_pair": j_pair,
        "jn_int": jn_int,
        "jn_int_no0": jn_int_no0,
        "jn_comp": jn_comp,
        "jn_comp_no0": jn_comp_no0,
        "jn_pair": jn_pair,
        "jn_pair_minus_comp": float(jn_pair - jn_comp),
        "sigma2_comp": float(sigma2_comp),
        "sigma2_stab": float(sigma2_stab),
        "v_sys_blocks": float(v_sys_blocks),
        "v_drift_blocks": float(v_drift_blocks),
        "trim10_z2_pair": trim_pair,
        "trim10_z2_int": trim_int,
        "median_z2_pair": float(np.median(flat_p)),
        "median_z2_int": float(np.median(flat_i)),
    }


def _compute_raw_measurement_fade(
    meas: np.ndarray,
    phys: CircuitPhysics,
    max_lag: int = 30,
) -> dict[str, list[float]]:
    """Label-free within-block word-lock fade estimator E[(-1)^(m(t0)^m(t)^y(t0)^y(t))] (Opus P0-3)."""
    rounds = phys.rounds
    if rounds < 3:
        return {"lags": [], "comm_static": [], "comm_alt": [], "rand_all": []}
    # Extract ancilla measurements (50000, R, M) strictly from meas_anc_grid
    anc_m = meas[:, phys.meas_anc_grid]  # uint8 (50000, R, M)
    # Reshape by 10 blocks: (10, 5000, R, M)
    anc_b = anc_m.reshape(10, 5000, rounds, phys.n_ancillas)
    y_comm = phys.y_comm_traj  # (10, R, M), 0/1 for S_comm, -1 for S_rand

    lags = [lag for lag in (1, 2, 3, 4, 6, 8, 10, 15, 20, 30, 50, 80) if lag < rounds - 1]
    if not lags:
        lags = list(range(1, min(rounds, max_lag + 1)))

    st_mask = np.array([c in ("static_w2", "static_w4") for c in phys.ancilla_class], dtype=bool)
    alt_mask = np.array([c == "alt_w4" for c in phys.ancilla_class], dtype=bool)
    rand_mask = ~phys.is_commuting

    res_st: list[float] = []
    res_alt: list[float] = []
    res_rand: list[float] = []
    # Anchor at t0 = 0 for S_comm (comparing against noiseless y(t)) and t0 = 1 for S_rand
    for lag in lags:
        # S_comm: E[(-1)^(m(t) ^ y(t))] directly measures lambda^t * (1 - 2*q_bar)
        t = lag
        if t < rounds:
            match_comm = (anc_b[:, :, t, :] == y_comm[:, None, t, :]).astype(np.float64)
            spin_comm = 2.0 * match_comm - 1.0  # +1 if m(t)==y(t), -1 else
            res_st.append(float(np.mean(spin_comm[:, :, st_mask])) if np.any(st_mask) else 0.0)
            res_alt.append(float(np.mean(spin_comm[:, :, alt_mask])) if np.any(alt_mask) else 0.0)
        # S_rand: anchored at t0 = 1 using parity flip law (static vs alt)
        t_r = 1 + lag
        if t_r < rounds and np.any(rand_mask):
            # Expected noiseless delta parity for rand_alt is (lag % 2), for rand_static is 0
            r_idx = np.nonzero(rand_mask)[0]
            flip_exp = np.array([0 if phys.is_static[a] else (lag % 2) for a in r_idx], dtype=np.uint8)
            diff_m = anc_b[:, :, 1, :][:, :, r_idx] ^ anc_b[:, :, t_r, :][:, :, r_idx]
            spin_r = np.where(diff_m == flip_exp[None, None, :], 1.0, -1.0)
            res_rand.append(float(np.mean(spin_r)))
        else:
            res_rand.append(0.0)

    return {
        "lags": [int(x) for x in lags],
        "comm_static": res_st,
        "comm_alt": res_alt,
        "rand_all": res_rand,
    }


def _compute_heldout_ancilla_word_probe(
    det: np.ndarray,
    phys: CircuitPhysics,
) -> dict[str, float]:
    """Drift-immune held-out LOPO per-ancilla binary word-state probe (Opus P1-6, Neon P0-7).

    Predicts binary y_a(w_k) in {0, 1} on held-out pair k from syndromes alone (50% chance):
      - Static S_comm: per-shot mean early-bulk detection rate on ancilla a (t in [1, min(10, R-1)])
      - Alternating S_comm: drift-canceling within-shot alternating time-like coincidence parity
        Delta_e_a^alt = mean_{t even}(d_t & d_{t+1}) - mean_{t odd}(d_t & d_{t+1})!
      - S_rand placebo: random binary pair labels on S_rand ancillas (exact 50% / 0 bits control).
    Reports held-out information (bits/shot over ln 2) and 1-shot, 50-shot, and 250-shot accuracy.
    """
    rounds = phys.rounds
    t_hi = min(10, rounds - 1)
    if t_hi < 1:
        return {
            "static_bits_per_shot": 0.0,
            "static_acc_1shot": 0.5,
            "static_acc_50shot": 0.5,
            "static_acc_250shot": 0.5,
            "alt_tl_bits_per_shot": 0.0,
            "alt_tl_acc_50shot": 0.5,
            "rand_placebo_bits_per_shot": 0.0,
            "rand_placebo_acc_50shot": 0.5,
        }

    # Build per-shot scalar feature per ancilla across 5 pairs (5, 10000)
    st_idx = [a for a, c in enumerate(phys.ancilla_class) if c in ("static_w2", "static_w4")]
    alt_idx = [a for a, c in enumerate(phys.ancilla_class) if c == "alt_w4"]
    rand_idx = [a for a in range(phys.n_ancillas) if not phys.is_commuting[a]]

    def _eval_lopo_binary(feats_5x10k: np.ndarray, labels_5: np.ndarray) -> tuple[float, float, float, float]:
        # feats_5x10k: (5, 10000), labels_5: (5,) in {0, 1}
        ll_gains = []
        acc1, acc50, acc250 = [], [], []
        for k in range(5):
            tr_p = [j for j in range(5) if j != k]
            tr_y = labels_5[tr_p]
            if len(set(tr_y.tolist())) < 2:
                continue
            x_tr = feats_5x10k[tr_p]  # (4, 10000)
            m0 = float(np.mean(x_tr[tr_y == 0]))
            m1 = float(np.mean(x_tr[tr_y == 1]))
            v0 = max(1e-6, float(np.var(x_tr[tr_y == 0])))
            v1 = max(1e-6, float(np.var(x_tr[tr_y == 1])))
            # Gaussian log-likelihood ratio on held-out pair k
            xk = feats_5x10k[k]
            yk = int(labels_5[k])
            # Pool variance for stable linear discriminant log-odds
            vp = 0.5 * (v0 + v1)
            llr = ((m1 - m0) / vp) * (xk - 0.5 * (m0 + m1))
            llr = np.clip(llr, -8.0, 8.0)
            p1 = 1.0 / (1.0 + np.exp(-llr))
            p_true = p1 if yk == 1 else (1.0 - p1)
            # Information gain in bits over 0.5 chance
            bits = float(np.mean(np.log2(np.clip(p_true, 1e-9, 1.0)) + 1.0))
            ll_gains.append(bits)
            acc1.append(float(np.mean((llr > 0.0) == (yk == 1))))
            # 50-shot & 250-shot windowed LLR sums (exact Bayes aggregation across independent shots)
            w50 = np.sum(llr.reshape(200, 50), axis=1)
            w250 = np.sum(llr.reshape(40, 250), axis=1)
            acc50.append(float(np.mean((w50 > 0.0) == (yk == 1))))
            acc250.append(float(np.mean((w250 > 0.0) == (yk == 1))))
        if not ll_gains:
            return 0.0, 0.5, 0.5, 0.5
        return float(np.mean(ll_gains)), float(np.mean(acc1)), float(np.mean(acc50)), float(np.mean(acc250))

    # 1. Static S_comm
    st_metrics = []
    for a in st_idx:
        d_ids = [int(phys.det_grid[t, a]) for t in range(1, t_hi + 1) if phys.det_grid[t, a] >= 0]
        feat = np.mean(det[:, d_ids], axis=1, dtype=np.float64).reshape(5, 10000)
        lbl = phys.y_comm_init[0::2, a].astype(np.int32)
        st_metrics.append(_eval_lopo_binary(feat, lbl))

    # 2. Alternating S_comm via drift-canceling even-vs-odd time-like coincidence parity
    alt_metrics = []
    t_tl_hi = min(10, rounds - 1)
    for a in alt_idx:
        even_c = np.zeros(50000, dtype=np.float64)
        odd_c = np.zeros(50000, dtype=np.float64)
        ne, no = 0, 0
        for t in range(t_tl_hi):
            i0, i1 = int(phys.det_grid[t, a]), int(phys.det_grid[t + 1, a])
            if i0 >= 0 and i1 >= 0:
                c_vec = (det[:, i0] & det[:, i1]).astype(np.float64)
                if t % 2 == 0:
                    even_c += c_vec
                    ne += 1
                else:
                    odd_c += c_vec
                    no += 1
        if ne > 0 and no > 0:
            feat = (even_c / ne - odd_c / no).reshape(5, 10000)
            lbl = phys.phase_alt[0::2, a].astype(np.int32)
            alt_metrics.append(_eval_lopo_binary(feat, lbl))

    # 3. S_rand placebo using deterministic arbitrary pair labels from S_comm[0..len(rand)]
    rng = np.random.default_rng(13273331 + phys.distance * 100 + phys.rounds)
    rand_metrics = []
    for a in rand_idx:
        d_ids = [int(phys.det_grid[t, a]) for t in range(1, t_hi + 1) if phys.det_grid[t, a] >= 0]
        feat = np.mean(det[:, d_ids], axis=1, dtype=np.float64).reshape(5, 10000)
        lbl = rng.integers(0, 2, size=5, dtype=np.int32)
        rand_metrics.append(_eval_lopo_binary(feat, lbl))

    def _agg(ms: list[tuple[float, float, float, float]]) -> tuple[float, float, float, float]:
        if not ms:
            return 0.0, 0.5, 0.5, 0.5
        arr = np.asarray(ms, dtype=np.float64)
        return tuple(float(x) for x in np.mean(arr, axis=0))  # type: ignore[return-value]

    sb, s1, s50, s250 = _agg(st_metrics)
    ab, _, a50, _ = _agg(alt_metrics)
    rb, _, r50, _ = _agg(rand_metrics)
    return {
        "static_bits_per_shot": sb,
        "static_acc_1shot": s1,
        "static_acc_50shot": s50,
        "static_acc_250shot": s250,
        "alt_tl_bits_per_shot": ab,
        "alt_tl_acc_50shot": a50,
        "rand_placebo_bits_per_shot": rb,
        "rand_placebo_acc_50shot": r50,
    }


def analyze_rq1_config(
    det: np.ndarray,
    meas: np.ndarray | None,
    obs_actual: np.ndarray,
    phys: CircuitPhysics,
    shipped_preds: dict[str, np.ndarray] | None = None,
    run_burst_sensitivity: bool = True,
) -> dict[str, object]:
    """Full RQ1 analysis for one 50,000-shot Willow configuration."""
    rounds = phys.rounds
    n_anc = phys.n_ancillas
    classes = np.array(phys.ancilla_class)
    m_st_w2 = classes == "static_w2"
    m_st_w4 = classes == "static_w4"
    m_st_all = m_st_w2 | m_st_w4
    m_alt = classes == "alt_w4"
    m_comm = phys.is_commuting
    m_rand = ~m_comm

    # Signed pair-boundary word diffs dy_pairs: (4, M) in {-1, 0, +1}
    # For static S_comm: y_init[2k+2] - y_init[2k]
    # For alt_w4: phase_alt[2k+2] - phase_alt[2k]
    # For S_rand: 0
    y_pair = np.zeros((5, n_anc), dtype=np.int32)
    for k in range(5):
        for a in range(n_anc):
            if m_comm[a]:
                y_pair[k, a] = int(phys.y_comm_init[2 * k, a])
    dy_pairs = y_pair[1:] - y_pair[:-1]  # (4, M)

    # Chronology & burst diagnostics
    chron = compute_chronology_autocorr(det)
    keep_mask = build_burst_keep_mask(det) if run_burst_sensitivity else None
    burst_cut_frac = float(1.0 - np.mean(keep_mask)) if keep_mask is not None else 0.0

    def _compute_for_mask(km: np.ndarray | None) -> dict[str, object]:
        marg, tl_edge, n_eff = _half_block_rates_and_tl_edges(det, phys, km)

        # Round windows for signed boundary contrasts beta (in raw probability units; x100 = pp)
        windows = {
            "r0": (0, 0),
            "r1_10": (1, min(10, rounds - 1)),
            "r11_30": (11, min(30, rounds - 1)),
            "r31_100": (31, min(100, rounds - 1)),
            "r101_end": (101, rounds - 1),
            "bulk_all": (2, rounds - 1),
            "terminal": (rounds, rounds),
        }
        beta_by_win: dict[str, dict[str, float]] = {}
        for wname, (t0, t1) in windows.items():
            if t0 > t1:
                continue
            r_win = np.mean(marg[:, t0 : t1 + 1, :], axis=1)  # (20, M)
            b_st, num_st, den_st = _signed_boundary_beta(r_win, dy_pairs, m_st_all)
            b_w2, num_w2, den_w2 = _signed_boundary_beta(r_win, dy_pairs, m_st_w2)
            b_w4, num_w4, den_w4 = _signed_boundary_beta(r_win, dy_pairs, m_st_w4)
            b_alt, num_alt, den_alt = _signed_boundary_beta(r_win, dy_pairs, m_alt)

            # Time-like edge contrasts S = DeltaR + DeltaT (static) and A = DeltaR - DeltaT (alt)
            # For alternating ancillas, tl_edge(t, t+1) has sign (+1 if t even else -1) * (2*phase - 1)!
            tl_t0 = max(0, t0)
            tl_t1 = min(rounds - 1, t1)
            if wname == "terminal" or tl_t0 > tl_t1:
                b_tl_st, num_tl_st, den_tl_st = 0.0, 0.0, 0.0
                b_tl_alt, num_tl_alt, den_tl_alt = 0.0, 0.0, 0.0
            else:
                tl_st_win = np.mean(tl_edge[:, tl_t0 : tl_t1 + 1, :], axis=1)  # (20, M)
                b_tl_st, num_tl_st, den_tl_st = _signed_boundary_beta(tl_st_win, dy_pairs, m_st_all)
                # Phase-aligned alternating edge difference: mean_{even t} q_t - mean_{odd t} q_t
                # Note: at even t, y_a(t) = phase_a; at odd t, y_a(t) = 1 - phase_a.
                # So q_even - q_odd = (2*phase_a - 1) * (DeltaR - DeltaT) -> slope wrt dy_phase is 2*(DeltaR - DeltaT)!
                # Divide by 2 to get direct A = DeltaR - DeltaT!
                t_slice = np.arange(tl_t0, tl_t1 + 1)
                ev_t = t_slice[(t_slice % 2) == 0]
                od_t = t_slice[(t_slice % 2) == 1]
                if len(ev_t) > 0 and len(od_t) > 0:
                    alt_diff = 0.5 * (
                        np.mean(tl_edge[:, ev_t, :], axis=1) - np.mean(tl_edge[:, od_t, :], axis=1)
                    )
                    b_tl_alt, num_tl_alt, den_tl_alt = _signed_boundary_beta(alt_diff, dy_pairs, m_alt)
                else:
                    b_tl_alt, num_tl_alt, den_tl_alt = 0.0, 0.0, 0.0

            beta_by_win[wname] = {
                "beta_static": b_st,
                "num_static": num_st,
                "den_static": den_st,
                "beta_static_w2": b_w2,
                "num_static_w2": num_w2,
                "den_static_w2": den_w2,
                "beta_static_w4": b_w4,
                "num_static_w4": num_w4,
                "den_static_w4": den_w4,
                "beta_alt_marg": b_alt,
                "num_alt_marg": num_alt,
                "den_alt_marg": den_alt,
                "beta_tl_static": b_tl_st,
                "num_tl_static": num_tl_st,
                "den_tl_static": den_tl_st,
                "beta_tl_alt": b_tl_alt,
                "num_tl_alt": num_tl_alt,
                "den_tl_alt": den_tl_alt,
            }

        # Round-by-round static marginal contrast curve for t = 0..min(30, R)
        max_t_curve = min(30, rounds)
        curve_t = []
        curve_beta_st = []
        curve_beta_alt = []
        for t in range(max_t_curve + 1):
            bs, _, _ = _signed_boundary_beta(marg[:, t, :], dy_pairs, m_st_all)
            ba, _, _ = _signed_boundary_beta(marg[:, t, :], dy_pairs, m_alt)
            curve_t.append(int(t))
            curve_beta_st.append(float(bs))
            curve_beta_alt.append(float(ba))

        # Per-ancilla contrast vector for within-qubit cross-role & cross-basis analysis (Opus P1-1)
        # Uses early-bulk window [1, min(10, R-1)] plus r0 (t=0)
        t_eb_hi = min(10, rounds - 1)
        per_anc_records = []
        r_eb = np.mean(marg[:, 1 : t_eb_hi + 1, :], axis=1) if t_eb_hi >= 1 else marg[:, 0, :]
        r_r0 = marg[:, 0, :]
        bp_prev = np.array([3, 7, 11, 15], dtype=np.int32)
        bp_next = bp_prev + 1
        dY_eb = r_eb[bp_next] - r_eb[bp_prev]
        dY_r0 = r_r0[bp_next] - r_r0[bp_prev]
        # Demean each boundary by dy==0 ancillas
        for k in range(4):
            zmask = dy_pairs[k] == 0
            if np.any(zmask):
                dY_eb[k] -= float(np.mean(dY_eb[k, zmask]))
                dY_r0[k] -= float(np.mean(dY_r0[k, zmask]))
        for a in range(n_anc):
            dy_a = dy_pairs[:, a]
            den_a = float(np.sum(dy_a * dy_a))
            b_eb_a = float(np.sum(dy_a * dY_eb[:, a]) / den_a) if den_a > 0 else 0.0
            b_r0_a = float(np.sum(dy_a * dY_r0[:, a]) / den_a) if den_a > 0 else 0.0
            per_anc_records.append(
                {
                    "coord": [int(phys.ancilla_coords[a][0]), int(phys.ancilla_coords[a][1])],
                    "class": phys.ancilla_class[a],
                    "dy_den": den_a,
                    "beta_r1_10": b_eb_a,
                    "beta_r0": b_r0_a,
                }
            )

        # Equal-lag variance decompositions across:
        #   - early_bulk [1, min(10, R-1)] static S_comm, alt S_comm, and S_rand control
        #   - bulk_all [2, R-1] cycle-parity-stratified (Carbon P0-3) vs cycle-collapsed
        #   - r0 (t=0) and terminal (t=R)
        decomp: dict[str, dict[str, float]] = {}
        if t_eb_hi >= 1:
            t_eb_n = float(np.mean(n_eff)) * float(t_eb_hi)
            for tag, amask in (
                ("early_static", m_st_all),
                ("early_alt", m_alt),
                ("early_rand", m_rand),
            ):
                if np.any(amask):
                    Y_sub = r_eb[:, amask]
                    p_sub = np.mean(Y_sub, axis=0)
                    decomp[tag] = _equal_lag_decomposition(Y_sub, p_sub, n_half=t_eb_n)
        if rounds >= 3:
            # Cycle-parity-stratified bulk [2, R-1]: separate even t and odd t!
            ev_ts = [t for t in range(2, rounds) if t % 2 == 0]
            od_ts = [t for t in range(2, rounds) if t % 2 == 1]
            n_hb_mean = float(np.mean(n_eff))
            for tag, amask in (("bulk_parity_static", m_st_all), ("bulk_parity_alt", m_alt), ("bulk_parity_rand", m_rand)):
                if np.any(amask) and ev_ts and od_ts:
                    Y_ev = np.mean(marg[:, ev_ts, :][:, :, amask], axis=1)
                    Y_od = np.mean(marg[:, od_ts, :][:, :, amask], axis=1)
                    Y_both = np.concatenate([Y_ev, Y_od], axis=1)
                    p_both = np.mean(Y_both, axis=0)
                    decomp[tag] = _equal_lag_decomposition(
                        Y_both, p_both, n_half=n_hb_mean * 0.5 * (len(ev_ts) + len(od_ts))
                    )
            # Cycle-collapsed bulk [2, R-1]
            Y_col = np.mean(marg[:, 2:rounds, :][:, :, m_st_all], axis=1)
            decomp["bulk_collapsed_static"] = _equal_lag_decomposition(
                Y_col, np.mean(Y_col, axis=0), n_half=n_hb_mean * float(rounds - 2)
            )
            # Round-0 (t=0) commuting ancillas
            Y_r0 = marg[:, 0, :][:, m_comm]
            decomp["r0_comm"] = _equal_lag_decomposition(Y_r0, np.mean(Y_r0, axis=0), n_half=n_hb_mean)

        # Store raw (4, M) boundary rate deltas on r1_10 & r0 so multi-config exact word re-randomization
        # can draw 10,000 uniform F_2^{M/2} patterns instantaneously without touching .b8 files!
        # Also store time-like edge boundary deltas for static & alt!
        tl_eb_st = np.mean(tl_edge[:, 1 : t_eb_hi + 1, :], axis=1) if t_eb_hi >= 1 else tl_edge[:, 0, :]
        dY_tl_st = tl_eb_st[bp_next] - tl_eb_st[bp_prev]
        t_sl = np.arange(1, t_eb_hi + 1)
        ev_sl, od_sl = t_sl[t_sl % 2 == 0], t_sl[t_sl % 2 == 1]
        if len(ev_sl) > 0 and len(od_sl) > 0:
            alt_tl_hb = 0.5 * (np.mean(tl_edge[:, ev_sl, :], axis=1) - np.mean(tl_edge[:, od_sl, :], axis=1))
            dY_tl_alt = alt_tl_hb[bp_next] - alt_tl_hb[bp_prev]
        else:
            dY_tl_alt = np.zeros_like(dY_tl_st)

        return {
            "beta_by_window": beta_by_win,
            "decay_curve": {
                "t": curve_t,
                "beta_static": curve_beta_st,
                "beta_alt_marg": curve_beta_alt,
            },
            "per_ancilla": per_anc_records,
            "equal_lag_decomp": decomp,
            "boundary_payload": {
                "dY_r1_10": dY_eb.tolist(),
                "dY_r0": dY_r0.tolist(),
                "dY_tl_st": dY_tl_st.tolist(),
                "dY_tl_alt": dY_tl_alt.tolist(),
                "dy_pairs": dy_pairs.tolist(),
                "m_st_all": m_st_all.astype(int).tolist(),
                "m_alt": m_alt.astype(int).tolist(),
                "m_comm": m_comm.astype(int).tolist(),
            },
        }

    full_res = _compute_for_mask(None)
    burst_res = _compute_for_mask(keep_mask) if keep_mask is not None else None

    # Shipped decoder half-block LER & logical bias diagnostic (Opus P0-10)
    shipped_stats: dict[str, dict[str, float]] = {}
    if shipped_preds:
        for pw_name, pred in shipped_preds.items():
            err = (pred != obs_actual).astype(np.float64)
            err_hb = err.reshape(20, 2500)
            ler_hb = np.mean(err_hb, axis=1, keepdims=True)  # (20, 1)
            ler_blk = np.mean(err.reshape(10, 5000), axis=1)  # (10,)
            # Sign-aligned logical bias b_log = mean_k [sign(l0(w_{2k})) * (LER(2k) - LER(2k+1))]
            signs = np.where(phys.obs_eigenvalue_per_block[0::2] == 1, 1.0, -1.0)
            b_log = float(np.mean(signs * (ler_blk[0::2] - ler_blk[1::2])))
            dec_ler = _equal_lag_decomposition(ler_hb, np.array([float(np.mean(err))]), n_half=2500.0)
            shipped_stats[pw_name] = {
                "overall_ler": float(np.mean(err)),
                "logical_bias_b_log": b_log,
                "jn_int": dec_ler["jn_int"],
                "jn_comp": dec_ler["jn_comp"],
                "jn_pair": dec_ler["jn_pair"],
                "sigma2_comp": dec_ler["sigma2_comp"],
                "sigma2_stab": dec_ler["sigma2_stab"],
                "v_sys_blocks": dec_ler["v_sys_blocks"],
                "v_drift_blocks": dec_ler["v_drift_blocks"],
            }

    fade = _compute_raw_measurement_fade(meas, phys) if meas is not None else None
    word_probe = _compute_heldout_ancilla_word_probe(det, phys)

    return {
        "distance": int(phys.distance),
        "rounds": int(phys.rounds),
        "class_counts_comm": phys.class_counts_comm,
        "chronology_autocorr": chron,
        "burst_cut_fraction": burst_cut_frac,
        "full": full_res,
        "burst_cut": burst_res,
        "raw_measurement_fade": fade,
        "heldout_ancilla_probe": word_probe,
        "shipped_decoders": shipped_stats,
    }


def exact_word_rerandomization_test(
    config_payloads: list[dict],
    channel: str = "dY_r1_10",
    target_mask_key: str = "m_st_all",
    margin_pp: float = 0.0,
    n_draws: int = 10000,
    seed: int = 20261231,
) -> dict[str, float]:
    """Exact finite-sample word re-randomization test (Opus P0-5c).

    Redraws each config's 5 pair stabilizer patterns uniformly over F_2^{M/2} (10,000 draws)
    while holding all observed hardware rate jumps dY fixed, yielding exact p-values under
    arbitrary drift, recalibration, batch shifts, or cosmic-ray bursts!
    """
    rng = np.random.default_rng(seed)

    # Pre-extract observed boundary jumps and masks across configs
    dYs = [np.asarray(p[channel], dtype=np.float64) for p in config_payloads]
    dys_obs = [np.asarray(p["dy_pairs"], dtype=np.float64) for p in config_payloads]
    tmasks = [np.asarray(p[target_mask_key], dtype=bool) for p in config_payloads]
    cmasks = [np.asarray(p["m_comm"], dtype=bool) for p in config_payloads]

    # Observed pooled slope across configs (in percentage points: * 100)
    obs_num = 0.0
    obs_den = 0.0
    for dY, dy, tm in zip(dYs, dys_obs, tmasks):
        for k in range(4):
            zm = dy[k] == 0
            sh = float(np.mean(dY[k, zm])) if np.any(zm) else 0.0
            dYd = dY[k] - sh
            m = tm & (dy[k] != 0)
            obs_num += float(np.sum(dy[k, m] * dYd[m]))
            obs_den += float(np.sum(dy[k, m] * dy[k, m]))
    obs_beta_pp = 100.0 * (obs_num / obs_den) if obs_den > 0.0 else 0.0

    # Vectorized 10,000 redraws of uniform F_2^{M/2} pair patterns per config,
    # computing the EXACT same dy==0 demeaning function T(dY, dy) as the observed slope!
    null_num = np.zeros(n_draws, dtype=np.float64)
    null_den = np.zeros(n_draws, dtype=np.float64)
    for dY, tm, cm in zip(dYs, tmasks, cmasks):
        n_comm = int(np.sum(cm))
        # Draw (n_draws, 5, n_comm) in {0, 1}, compute diff (n_draws, 4, n_comm) in {-1, 0, +1}
        y_draw = rng.integers(0, 2, size=(n_draws, 5, n_comm), dtype=np.int8)
        dy_c = (y_draw[:, 1:, :] - y_draw[:, :-1, :]).astype(np.float64)  # (B, 4, n_comm)
        # S_rand always has dy == 0 across every draw; S_comm has dy == 0 wherever dy_c == 0
        rand_sum = np.sum(dY[:, ~cm], axis=1)  # (4,)
        rand_cnt = float(np.sum(~cm))
        dY_c = dY[:, cm]  # (4, n_comm)
        z_c = (dy_c == 0.0).astype(np.float64)  # (B, 4, n_comm)
        z_sum = rand_sum[None, :] + np.sum(z_c * dY_c[None, :, :], axis=2)  # (B, 4)
        z_cnt = rand_cnt + np.sum(z_c, axis=2)  # (B, 4)
        shift_b = z_sum / np.maximum(z_cnt, 1.0)  # (B, 4)
        dY_dem = dY_c[None, :, :] - shift_b[:, :, None]  # (B, 4, n_comm)
        tm_in_c = tm[cm]  # (n_comm,)
        dy_t = dy_c[:, :, tm_in_c]
        dY_t = dY_dem[:, :, tm_in_c]
        null_num += np.sum(dy_t * dY_t, axis=(1, 2))
        null_den += np.sum(dy_t * dy_t, axis=(1, 2))

    null_beta_pp = np.divide(
        100.0 * null_num, null_den, out=np.zeros_like(null_num), where=null_den > 0.0
    )
    se_pp = float(np.std(null_beta_pp, ddof=1))
    # One-sided test H0: beta <= margin_pp
    p_gt_0 = float((1 + np.sum(null_beta_pp >= obs_beta_pp)) / (n_draws + 1))
    p_gt_margin = float((1 + np.sum(null_beta_pp >= (obs_beta_pp - margin_pp))) / (n_draws + 1))
    # Two-sided TOST against +/- margin_pp
    p_tost_lo = float((1 + np.sum(null_beta_pp >= (obs_beta_pp + margin_pp))) / (n_draws + 1))
    p_tost_hi = float((1 + np.sum(null_beta_pp <= (obs_beta_pp - margin_pp))) / (n_draws + 1))
    ci95_lo = obs_beta_pp + float(np.percentile(null_beta_pp, 2.5))
    ci95_hi = obs_beta_pp + float(np.percentile(null_beta_pp, 97.5))
    ci90_lo = obs_beta_pp + float(np.percentile(null_beta_pp, 5.0))
    ci90_hi = obs_beta_pp + float(np.percentile(null_beta_pp, 95.0))

    return {
        "obs_beta_pp": float(obs_beta_pp),
        "se_pp": se_pp,
        "ci95_lo_pp": float(ci95_lo),
        "ci95_hi_pp": float(ci95_hi),
        "ci90_lo_pp": float(ci90_lo),
        "ci90_hi_pp": float(ci90_hi),
        "margin_pp": float(margin_pp),
        "p_gt_0": p_gt_0,
        "p_gt_margin": p_gt_margin,
        "p_tost": float(max(p_tost_lo, p_tost_hi)),
    }
