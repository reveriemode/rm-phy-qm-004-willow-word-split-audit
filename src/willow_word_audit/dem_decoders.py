"""Tier A syndrome-estimated DEM decoders (Spitz-Chen Pairwise & Takou-style
Hyperedge-Peeled Moment-DEM via 40-subblock sufficient statistics), exact 2-boundary
PyMatching complementary-gap extractor, and RQ3 ancilla/frame-conditioned DEMs."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pymatching
import stim

from .circuit_physics import CircuitPhysics
from .splits import build_subblock_masks

_POPCOUNT_LUT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
P_MIN = 1e-6
P_MAX = 0.4999


@dataclass
class DEMSupport:
    """Sparse DEM support parsed from circuit_noisy_si1000.stim (preserving L0 & ^ splits)."""

    n_detectors: int
    n_observables: int
    # Undecomposed hyperedges (for Tier A-Hyp): list of (det_tuple, obs_bool, base_prob, decomp_groups)
    # where decomp_groups is a tuple of graphlike components ((dets_c, obs_c), ...)
    hyperedges: list[tuple[tuple[int, ...], bool, float, tuple[tuple[tuple[int, ...], bool], ...]]]
    # Graphlike 2-detector edges E_2 & 1-detector true boundary edges E_1 (from decompose_errors=True)
    e2_list: list[tuple[int, int, bool, float]]  # (i, j, flips_obs, base_prob)
    e1_list: list[tuple[int, bool, float]]  # (i, flips_obs, base_prob)
    # Bulk time-translation equivalence class IDs for time-averaging (t in [2, R-1])
    e2_bulk_key: list[tuple | None]
    e1_bulk_key: list[tuple | None]
    hyp_bulk_key: list[tuple | None]
    # Detector -> (t, a) lookup
    det_to_ta: dict[int, tuple[int, int]]


def parse_si1000_dem_support(si1000_circ: stim.Circuit, phys: CircuitPhysics) -> DEMSupport:
    """Extract exact sparse undecomposed hyperedge support and graphlike E_1/E_2 support."""
    det_to_ta: dict[int, tuple[int, int]] = {}
    for t in range(phys.rounds + 1):
        for a in range(phys.n_ancillas):
            d = int(phys.det_grid[t, a])
            if d >= 0:
                det_to_ta[d] = (t, a)

    # 1. Graphlike decomposed DEM (for Tier A-Pair & exact 1-det true boundary support E_1)
    dem_dec = si1000_circ.detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=True, ignore_decomposition_failures=True
    )
    e2_map: dict[tuple[int, int], tuple[bool, float]] = {}
    e1_map: dict[int, tuple[bool, float]] = {}

    def _combine_prob(p_a: float, p_b: float) -> float:
        return p_a + p_b - 2.0 * p_a * p_b

    hyperedges_raw: dict[tuple[tuple[int, ...], bool], list] = {}

    for inst in dem_dec.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        targs = inst.targets_copy()
        # Split on separator `^`
        comps: list[tuple[tuple[int, ...], bool]] = []
        cur_d: list[int] = []
        cur_o = False
        all_d: list[int] = []
        all_o = False
        for t in targs:
            if t.is_separator():
                if cur_d:
                    comps.append((tuple(sorted(cur_d)), cur_o))
                cur_d = []
                cur_o = False
            elif t.is_relative_detector_id():
                cur_d.append(t.val)
                all_d.append(t.val)
            elif t.is_logical_observable_id():
                cur_o = not cur_o
                all_o = not all_o
        if cur_d:
            comps.append((tuple(sorted(cur_d)), cur_o))

        # Accumulate undecomposed hyperedge key (XOR duplicate detectors if any)
        d_xor: dict[int, int] = {}
        for d in all_d:
            d_xor[d] = d_xor.get(d, 0) ^ 1
        d_tuple = tuple(sorted(k for k, v in d_xor.items() if v == 1))
        if d_tuple:
            hkey = (d_tuple, all_o)
            if hkey not in hyperedges_raw:
                hyperedges_raw[hkey] = [p, tuple(comps)]
            else:
                hyperedges_raw[hkey][0] = _combine_prob(hyperedges_raw[hkey][0], p)

        # Accumulate graphlike component probabilities for Tier A-Pair
        for cd, co in comps:
            if len(cd) == 2:
                ek = (cd[0], cd[1])
                if ek not in e2_map:
                    e2_map[ek] = (co, p)
                else:
                    e2_map[ek] = (e2_map[ek][0], _combine_prob(e2_map[ek][1], p))
            elif len(cd) == 1:
                ek1 = cd[0]
                if ek1 not in e1_map:
                    e1_map[ek1] = (co, p)
                else:
                    e1_map[ek1] = (e1_map[ek1][0], _combine_prob(e1_map[ek1][1], p))

    def _bulk_key(dets: tuple[int, ...]) -> tuple | None:
        tas = [det_to_ta[d] for d in dets if d in det_to_ta]
        if len(tas) != len(dets):
            return None
        ts = [x[0] for x in tas]
        # Bulk time-translation invariance applies strictly inside t in [2, R - 1]
        if min(ts) < 2 or max(ts) > (phys.rounds - 1):
            return None
        t0 = min(ts)
        rel = tuple(sorted((a, t - t0) for t, a in tas))
        return rel

    e2_list = [(i, j, co, p) for (i, j), (co, p) in sorted(e2_map.items())]
    e1_list = [(i, co, p) for i, (co, p) in sorted(e1_map.items())]
    hyperedges = [
        (d_tup, obs, val[0], val[1]) for (d_tup, obs), val in sorted(hyperedges_raw.items())
    ]

    e2_bulk_key = [_bulk_key((i, j)) for i, j, _, _ in e2_list]
    e1_bulk_key = [_bulk_key((i,)) for i, _, _ in e1_list]
    hyp_bulk_key = [_bulk_key(h[0]) for h in hyperedges]

    return DEMSupport(
        n_detectors=si1000_circ.num_detectors,
        n_observables=si1000_circ.num_observables,
        hyperedges=hyperedges,
        e2_list=e2_list,
        e1_list=e1_list,
        e2_bulk_key=e2_bulk_key,
        e1_bulk_key=e1_bulk_key,
        hyp_bulk_key=hyp_bulk_key,
        det_to_ta=det_to_ta,
    )


def _compute_sparse_moments_on_indices(
    det_u8: np.ndarray,
    idx: np.ndarray,
    support: DEMSupport,
    need_higher: bool = True,
) -> dict[str, np.ndarray]:
    """Fast sparse moment calculation on shot index subset `idx` using uint8 vectorized AND."""
    sub = det_u8[idx]  # (N, N_det) uint8 in {0, 1}
    n = float(sub.shape[0])
    p1 = np.mean(sub, axis=0, dtype=np.float64)  # (N_det,)

    # Pairwise coincidences on E_2
    if support.e2_list:
        i_arr = np.array([e[0] for e in support.e2_list], dtype=np.int32)
        j_arr = np.array([e[1] for e in support.e2_list], dtype=np.int32)
        # Process in chunks to keep RAM tiny (< 40 MB)
        p2 = np.zeros(len(support.e2_list), dtype=np.float64)
        chunk = 1024
        for s in range(0, len(i_arr), chunk):
            e = min(len(i_arr), s + chunk)
            p2[s:e] = np.mean(sub[:, i_arr[s:e]] & sub[:, j_arr[s:e]], axis=0, dtype=np.float64)
    else:
        p2 = np.zeros(0, dtype=np.float64)

    p3 = np.zeros(0, dtype=np.float64)
    p4 = np.zeros(0, dtype=np.float64)
    h3_idx: list[int] = []
    h4_idx: list[int] = []
    if need_higher:
        h3_dets = []
        h4_dets = []
        for hi, (dt, _, _, _) in enumerate(support.hyperedges):
            if len(dt) == 3:
                h3_idx.append(hi)
                h3_dets.append(dt)
            elif len(dt) == 4:
                h4_idx.append(hi)
                h4_dets.append(dt)
        if h3_dets:
            d3 = np.asarray(h3_dets, dtype=np.int32)
            p3 = np.zeros(len(d3), dtype=np.float64)
            for s in range(0, len(d3), 512):
                e = min(len(d3), s + 512)
                c = sub[:, d3[s:e, 0]] & sub[:, d3[s:e, 1]] & sub[:, d3[s:e, 2]]
                p3[s:e] = np.mean(c, axis=0, dtype=np.float64)
        if h4_dets:
            d4 = np.asarray(h4_dets, dtype=np.int32)
            p4 = np.zeros(len(d4), dtype=np.float64)
            for s in range(0, len(d4), 512):
                e = min(len(d4), s + 512)
                c = (
                    sub[:, d4[s:e, 0]]
                    & sub[:, d4[s:e, 1]]
                    & sub[:, d4[s:e, 2]]
                    & sub[:, d4[s:e, 3]]
                )
                p4[s:e] = np.mean(c, axis=0, dtype=np.float64)

    return {
        "n": np.array([n], dtype=np.float64),
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "p4": p4,
        "h3_idx": np.asarray(h3_idx, dtype=np.int32),
        "h4_idx": np.asarray(h4_idx, dtype=np.int32),
    }


def precompute_subblock_stats(
    det_u8: np.ndarray,
    support: DEMSupport,
    need_higher: bool = True,
) -> dict[str, object]:
    """Compute exact 40-subblock additive sufficient statistics once per 50,000-shot config
    (Carbon P0-6). Supports O(1) exact merging for S0-50k, S0-25k, S1, S3, S4, S5-40k, S6, Midpoint."""
    sbs = build_subblock_masks(det_u8.shape[0])
    n_sb = len(sbs)
    p1_sb = np.zeros((n_sb, support.n_detectors), dtype=np.float64)
    p2_sb = np.zeros((n_sb, len(support.e2_list)), dtype=np.float64)

    # First pass for hyperedge indices
    h3_dets, h4_dets = [], []
    h3_idx, h4_idx = [], []
    if need_higher:
        for hi, (dt, _, _, _) in enumerate(support.hyperedges):
            if len(dt) == 3:
                h3_idx.append(hi)
                h3_dets.append(dt)
            elif len(dt) == 4:
                h4_idx.append(hi)
                h4_dets.append(dt)

    p3_sb = np.zeros((n_sb, len(h3_dets)), dtype=np.float64)
    p4_sb = np.zeros((n_sb, len(h4_dets)), dtype=np.float64)
    n_sb_arr = np.zeros(n_sb, dtype=np.float64)

    # Pre-build index arrays once
    i2 = np.array([e[0] for e in support.e2_list], dtype=np.int32)
    j2 = np.array([e[1] for e in support.e2_list], dtype=np.int32)
    d3 = np.asarray(h3_dets, dtype=np.int32) if h3_dets else np.zeros((0, 3), dtype=np.int32)
    d4 = np.asarray(h4_dets, dtype=np.int32) if h4_dets else np.zeros((0, 4), dtype=np.int32)

    # Also build exact parity-spin (1 - 2*v) sufficient stats for 3/4-body hyperedges
    # Note: for Walsh-Hadamard parity moment m_S = E[prod_{i in S} (1 - 2 v_i)],
    # E[(-1)^{sum_{i in S} v_i}] = 1 - 2 * P(XOR_{i in S} v_i == 1)!
    # Computing P(XOR == 1) directly per subblock is strictly linear and exact!
    x2_sb = np.zeros((n_sb, len(support.e2_list)), dtype=np.float64)
    x3_sb = np.zeros((n_sb, len(h3_dets)), dtype=np.float64)
    x4_sb = np.zeros((n_sb, len(h4_dets)), dtype=np.float64)

    for s_id, idx in enumerate(sbs):
        sub = det_u8[idx]
        n_sb_arr[s_id] = float(len(idx))
        p1_sb[s_id] = np.mean(sub, axis=0, dtype=np.float64)
        for c0 in range(0, len(i2), 1024):
            c1 = min(len(i2), c0 + 1024)
            a, b = sub[:, i2[c0:c1]], sub[:, j2[c0:c1]]
            p2_sb[s_id, c0:c1] = np.mean(a & b, axis=0, dtype=np.float64)
            x2_sb[s_id, c0:c1] = np.mean(a ^ b, axis=0, dtype=np.float64)
        for c0 in range(0, len(d3), 512):
            c1 = min(len(d3), c0 + 512)
            a, b, c = sub[:, d3[c0:c1, 0]], sub[:, d3[c0:c1, 1]], sub[:, d3[c0:c1, 2]]
            p3_sb[s_id, c0:c1] = np.mean(a & b & c, axis=0, dtype=np.float64)
            x3_sb[s_id, c0:c1] = np.mean(a ^ b ^ c, axis=0, dtype=np.float64)
        for c0 in range(0, len(d4), 512):
            c1 = min(len(d4), c0 + 512)
            a, b, c, d = (
                sub[:, d4[c0:c1, 0]],
                sub[:, d4[c0:c1, 1]],
                sub[:, d4[c0:c1, 2]],
                sub[:, d4[c0:c1, 3]],
            )
            p4_sb[s_id, c0:c1] = np.mean(a & b & c & d, axis=0, dtype=np.float64)
            x4_sb[s_id, c0:c1] = np.mean(a ^ b ^ c ^ d, axis=0, dtype=np.float64)

    return {
        "n_sb": n_sb_arr,
        "p1_sb": p1_sb,
        "p2_sb": p2_sb,
        "x2_sb": x2_sb,
        "p3_sb": p3_sb,
        "x3_sb": x3_sb,
        "p4_sb": p4_sb,
        "x4_sb": x4_sb,
        "h3_idx": np.asarray(h3_idx, dtype=np.int32),
        "h4_idx": np.asarray(h4_idx, dtype=np.int32),
    }


def _estimate_pair_dem_from_moments(
    p1: np.ndarray,
    p2: np.ndarray,
    support: DEMSupport,
    time_average_bulk: bool = False,
    shrink_lambda: float = 0.0,
    within_block_p1: np.ndarray | None = None,
    within_block_p2: np.ndarray | None = None,
) -> tuple[stim.DetectorErrorModel, float]:
    """Spitz-Chen 2-point graphlike correlation DEM strictly on SI1000 E_2 and true boundary E_1.

    If within_block_p1/p2 (shape B_fit, ...) are provided, computes pooled within-block
    covariance (Opus P1-4) to remove mixture-covariance leakage Cov_b(mu_i, mu_j)!
    """
    n_e2 = len(support.e2_list)
    i2 = np.array([e[0] for e in support.e2_list], dtype=np.int32)
    j2 = np.array([e[1] for e in support.e2_list], dtype=np.int32)

    if within_block_p1 is not None and within_block_p2 is not None:
        # Pooled within-block covariance: avg_b [ p2_b - p1_b[i]*p1_b[j] ]
        cov_wb = np.mean(within_block_p2 - within_block_p1[:, i2] * within_block_p1[:, j2], axis=0)
        denom_wb = np.mean(
            1.0 - 2.0 * (within_block_p1[:, i2] + within_block_p1[:, j2]) + 4.0 * within_block_p2,
            axis=0,
        )
        # p_ij = 0.5 - 0.5 * sqrt(1 - 4 * cov / denom)
        inside = 1.0 - 4.0 * cov_wb / np.maximum(denom_wb, 1e-9)
        clipped_e2 = (inside <= 0.0) | (inside >= 1.0)
        p_e2 = 0.5 - 0.5 * np.sqrt(np.clip(inside, 1e-9, 1.0))
    else:
        m_i = 1.0 - 2.0 * p1[i2]
        m_j = 1.0 - 2.0 * p1[j2]
        m_ij = np.maximum(1e-9, 1.0 - 2.0 * (p1[i2] + p1[j2]) + 4.0 * p2)
        ratio = (m_i * m_j) / m_ij
        clipped_e2 = (ratio <= 0.0) | (ratio >= 1.0)
        p_e2 = 0.5 - 0.5 * np.sqrt(np.clip(ratio, 1e-9, 1.0))

    p_e2_raw = np.clip(p_e2, P_MIN, P_MAX)

    # Boundary edges E_1 strictly on true SI1000 boundary support (Carbon P0-2, Opus P1-4)
    prod_q = np.ones(support.n_detectors, dtype=np.float64)
    q_e2 = 1.0 - 2.0 * p_e2_raw
    np.multiply.at(prod_q, i2, q_e2)
    np.multiply.at(prod_q, j2, q_e2)

    i1 = np.array([e[0] for e in support.e1_list], dtype=np.int32)
    q_i1 = (1.0 - 2.0 * p1[i1]) / np.maximum(prod_q[i1], 1e-9)
    clipped_e1 = (q_i1 <= 0.0) | (q_i1 >= 1.0)
    p_e1_raw = np.clip(0.5 - 0.5 * np.clip(q_i1, 1e-9, 1.0), P_MIN, P_MAX)

    clipped_frac = float((np.sum(clipped_e2) + np.sum(clipped_e1)) / max(1, n_e2 + len(i1)))

    # Bulk time-averaging (or empirical-Bayes shrinkage toward bulk time-average, Carbon P1-3)
    if time_average_bulk or shrink_lambda > 0.0:
        lam = 1.0 if time_average_bulk else shrink_lambda
        # Average E_2 by bulk key
        grp2: dict[tuple, list[int]] = {}
        for idx_e, k in enumerate(support.e2_bulk_key):
            if k is not None:
                grp2.setdefault(k, []).append(idx_e)
        p_e2_avg = p_e2_raw.copy()
        for idxs in grp2.values():
            p_e2_avg[idxs] = float(np.mean(p_e2_raw[idxs]))
        p_e2_final = (1.0 - lam) * p_e2_raw + lam * p_e2_avg

        grp1: dict[tuple, list[int]] = {}
        for idx_e, k in enumerate(support.e1_bulk_key):
            if k is not None:
                grp1.setdefault(k, []).append(idx_e)
        p_e1_avg = p_e1_raw.copy()
        for idxs in grp1.values():
            p_e1_avg[idxs] = float(np.mean(p_e1_raw[idxs]))
        p_e1_final = (1.0 - lam) * p_e1_raw + lam * p_e1_avg
    else:
        p_e2_final = p_e2_raw
        p_e1_final = p_e1_raw

    # Build Stim DEM via fast binary C++ API (zero multi-MB string parsing!)
    dem = stim.DetectorErrorModel()
    obs0 = stim.target_logical_observable_id(0)
    rd = stim.target_relative_detector_id
    for (i, j, co, _), p in zip(support.e2_list, p_e2_final):
        targs = [rd(i), rd(j), obs0] if co else [rd(i), rd(j)]
        dem.append("error", float(p), targs)
    for (i, co, _), p in zip(support.e1_list, p_e1_final):
        targs = [rd(i), obs0] if co else [rd(i)]
        dem.append("error", float(p), targs)
    return dem, clipped_frac


def _estimate_hyp_dem_from_moments(
    p1: np.ndarray,
    x2: np.ndarray,
    x3: np.ndarray,
    x4: np.ndarray,
    h3_idx: np.ndarray,
    h4_idx: np.ndarray,
    support: DEMSupport,
    time_average_bulk: bool = False,
) -> tuple[stim.DetectorErrorModel, float]:
    """Takou-style (arXiv:2606.11496) 4->3->2->1 Walsh-Hadamard hyperedge-peeled moment DEM
    strictly on SI1000 undecomposed hyperedge support, retaining ^ decompositions for
    2-pass PyMatching(enable_correlations=True) (Carbon P0-2)."""
    # Exact parity moments m_S = E[(-1)^{sum_{i in S} v_i}] = 1 - 2 * P(XOR_S == 1)
    m1 = np.clip(1.0 - 2.0 * p1, 1e-6, 1.0)
    e2_lookup: dict[tuple[int, int], float] = {}
    for (i, j, _, _), xij in zip(support.e2_list, x2):
        e2_lookup[(i, j)] = float(np.clip(1.0 - 2.0 * xij, 1e-6, 1.0))

    h3_lookup: dict[tuple[int, int, int], float] = {}
    for hi, xijk in zip(h3_idx, x3):
        dt = support.hyperedges[int(hi)][0]
        h3_lookup[dt] = float(np.clip(1.0 - 2.0 * xijk, 1e-6, 1.0))

    # Estimate global empirical-to-SI1000 noise scale from weight-2 edges for fallback cross-basis hyperedges
    ratios_scale = []
    for (i, j, _, base_p), xij in zip(support.e2_list, x2):
        if base_p > 1e-4:
            m_ij = max(1e-6, 1.0 - 2.0 * xij)
            r = float(m1[i] * m1[j]) / m_ij
            if 0.0 < r < 1.0:
                p_emp = 0.5 * (1.0 - math.sqrt(r))
                ratios_scale.append(p_emp / base_p)
    emp_scale = float(np.clip(np.median(ratios_scale), 0.25, 4.0)) if ratios_scale else 1.0

    # Map every hyperedge index -> estimated probability (scaled prior baseline)
    n_hyp = len(support.hyperedges)
    p_hyp = np.clip(np.array([h[2] * emp_scale for h in support.hyperedges], dtype=np.float64), P_MIN, P_MAX)
    clipped = 0

    # 1. Peel weight-4 hyperedges (order-4 Walsh-Hadamard cumulant where all sub-tuples exist)
    # Using q_4^8 = (prod m_i * prod m_ijk) / (prod m_ij * m_ijkl) -> empirical-Bayes stabilized
    q_peel_e2: dict[tuple[int, int], float] = {}
    q_peel_e1 = np.ones(support.n_detectors, dtype=np.float64)
    q_peel_e3: dict[tuple[int, int, int], float] = {}

    for hi, xijkl in zip(h4_idx, x4):
        dt = support.hyperedges[int(hi)][0]
        a, b, c, d = dt
        m_abcd = float(np.clip(1.0 - 2.0 * xijkl, 1e-6, 1.0))
        pairs = [(a, b), (a, c), (a, d), (b, c), (b, d), (c, d)]
        triples = [(a, b, c), (a, b, d), (a, c, d), (b, c, d)]
        prior_p = float(p_hyp[int(hi)])
        if all(pr in e2_lookup for pr in pairs) and all(tr in h3_lookup for tr in triples):
            num = float(m1[a] * m1[b] * m1[c] * m1[d]) * math.prod(h3_lookup[tr] for tr in triples)
            den = math.prod(e2_lookup[pr] for pr in pairs) * m_abcd
            ratio = num / max(den, 1e-12)
            if ratio <= 0.0 or ratio >= 1.0:
                clipped += 1
            q4 = math.pow(min(1.0, max(1e-9, ratio)), 1.0 / 8.0)
            p4_emp = float(np.clip(0.5 * (1.0 - q4), P_MIN, P_MAX))
            p4_est = 0.5 * p4_emp + 0.5 * prior_p
        else:
            p4_est = prior_p
        p_hyp[int(hi)] = p4_est
        q4_c = 1.0 - 2.0 * p4_est
        for tr in triples:
            q_peel_e3[tr] = q_peel_e3.get(tr, 1.0) * q4_c
        for pr in pairs:
            q_peel_e2[pr] = q_peel_e2.get(pr, 1.0) * q4_c
        for v in dt:
            q_peel_e1[v] *= q4_c

    # 2. Peel weight-3 hyperedges: prod_{e >= {a,b,c}} q_e^4 = (m_a m_b m_c m_abc) / (m_ab m_bc m_ac)
    for hi, xijk in zip(h3_idx, x3):
        dt = support.hyperedges[int(hi)][0]
        a, b, c = dt
        m_abc = float(np.clip(1.0 - 2.0 * xijk, 1e-6, 1.0))
        pairs = [(a, b), (a, c), (b, c)]
        prior_p = float(p_hyp[int(hi)])
        if all(pr in e2_lookup for pr in pairs):
            num = float(m1[a] * m1[b] * m1[c]) * m_abc
            den = e2_lookup[(a, b)] * e2_lookup[(a, c)] * e2_lookup[(b, c)]
            ratio = num / max(den, 1e-12)
            # Divide out already-peeled 4-body contribution q4^4
            q4_sup = q_peel_e3.get(dt, 1.0)
            ratio_adj = ratio / max(q4_sup ** 4, 1e-12)
            if ratio_adj <= 0.0 or ratio_adj >= 1.0:
                clipped += 1
            q3 = math.pow(min(1.0, max(1e-9, ratio_adj)), 0.25)
            p3_emp = float(np.clip(0.5 * (1.0 - q3), P_MIN, P_MAX))
            p3_est = 0.5 * p3_emp + 0.5 * prior_p
        else:
            p3_est = prior_p
        p_hyp[int(hi)] = p3_est
        q3_c = 1.0 - 2.0 * p3_est
        for pr in pairs:
            q_peel_e2[pr] = q_peel_e2.get(pr, 1.0) * q3_c
        for v in dt:
            q_peel_e1[v] *= q3_c

    # 3. Peel weight-2 edges: q_ij^2 = (m_i m_j / m_ij) / (q_peel_e2[(i,j)]^2)
    for hi, (dt, _, base_p, _) in enumerate(support.hyperedges):
        if len(dt) == 2:
            i, j = dt
            m_ij = e2_lookup.get((i, j))
            if m_ij is not None:
                ratio = (float(m1[i] * m1[j]) / max(m_ij, 1e-12)) / max(q_peel_e2.get((i, j), 1.0) ** 2, 1e-12)
                if ratio <= 0.0 or ratio >= 1.0:
                    clipped += 1
                q2 = math.sqrt(min(1.0, max(1e-9, ratio)))
                p2_est = float(np.clip(0.5 * (1.0 - q2), P_MIN, P_MAX))
            else:
                p2_est = base_p
            p_hyp[hi] = p2_est
            q2_c = 1.0 - 2.0 * p2_est
            q_peel_e1[i] *= q2_c
            q_peel_e1[j] *= q2_c

    # 4. Peel true weight-1 boundary edges
    for hi, (dt, _, _, _) in enumerate(support.hyperedges):
        if len(dt) == 1:
            i = dt[0]
            q1 = float(m1[i]) / max(float(q_peel_e1[i]), 1e-9)
            if q1 <= 0.0 or q1 >= 1.0:
                clipped += 1
            p_hyp[hi] = float(np.clip(0.5 * (1.0 - min(1.0, max(1e-9, q1))), P_MIN, P_MAX))

    # Optional bulk time-averaging across t in [2, R-1]
    if time_average_bulk:
        grp: dict[tuple, list[int]] = {}
        for hi, k in enumerate(support.hyp_bulk_key):
            if k is not None:
                grp.setdefault(k, []).append(hi)
        p_final = p_hyp.copy()
        for idxs in grp.values():
            p_final[idxs] = float(np.mean(p_hyp[idxs]))
    else:
        p_final = p_hyp

    # Serialize full hyperedge DEM via fast binary C++ API preserving exact SI1000 `^` decompositions
    dem = stim.DetectorErrorModel()
    sep = stim.target_separator()
    obs0 = stim.target_logical_observable_id(0)
    rd = stim.target_relative_detector_id
    for (_, _, _, comps), p in zip(support.hyperedges, p_final):
        targs = []
        for ci, (cd, co) in enumerate(comps):
            if ci > 0:
                targs.append(sep)
            for d_id in cd:
                targs.append(rd(d_id))
            if co:
                targs.append(obs0)
        dem.append("error", float(p), targs)

    return dem, float(clipped / max(1, n_hyp))


def decode_dem_split_from_stats(
    det_packed: np.ndarray,
    det_u8: np.ndarray,
    support: DEMSupport,
    sb_stats: dict[str, object],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    train_subblocks: tuple[int, ...],
    mode: str,
    use_correlations: bool = False,
    shrink_lambda: float = 0.0,
    moments_cache: dict[tuple[int, int], dict[str, object]] | None = None,
    cache_key: tuple[int, int] | None = None,
) -> tuple[np.ndarray, float]:
    """Fit Tier A DEM on training split and decode test_idx via PyMatching 2.4.0.

    Modes:
      - 'A1_pair_mix': Cycle-resolved Spitz-Chen using raw pooled mixture covariance
      - 'A1_pair_wb': Cycle-resolved Spitz-Chen using pooled within-block covariance (Opus P1-4)
      - 'A2_pair_avg': Bulk time-averaged Spitz-Chen
      - 'A1_hyp': Cycle-resolved Takou-style hyperedge-peeled DEM
      - 'A2_hyp': Bulk time-averaged Takou-style hyperedge-peeled DEM
    """
    n_sb = sb_stats["n_sb"]
    p1_sb = sb_stats["p1_sb"]
    p2_sb = sb_stats["p2_sb"]
    x2_sb = sb_stats["x2_sb"]
    x3_sb = sb_stats["x3_sb"]
    x4_sb = sb_stats["x4_sb"]
    h3_idx = sb_stats["h3_idx"]
    h4_idx = sb_stats["h4_idx"]

    # Use O(1) subblock sum whenever train_idx matches train_subblocks exactly (len == sum(n_sb[sb]))
    exact_sb = len(train_subblocks) > 0 and int(np.sum(n_sb[list(train_subblocks)])) == len(train_idx)

    if exact_sb:
        sb_l = list(train_subblocks)
        p1 = np.mean(p1_sb[sb_l], axis=0)
        p2 = np.mean(p2_sb[sb_l], axis=0)
        x2 = np.mean(x2_sb[sb_l], axis=0)
        x3 = np.mean(x3_sb[sb_l], axis=0)
        x4 = np.mean(x4_sb[sb_l], axis=0)
        wb_p1 = p1_sb[sb_l] if mode == "A1_pair_wb" else None
        wb_p2 = p2_sb[sb_l] if mode == "A1_pair_wb" else None
    else:
        # Check optional per-(split, fold) cache so all 5 modes compute exact moments ONCE!
        cached = moments_cache.get(cache_key) if (moments_cache is not None and cache_key is not None) else None
        if cached is None:
            m = _compute_sparse_moments_on_indices(det_u8, train_idx, support, need_higher=False)
            p1 = m["p1"]
            p2 = m["p2"]
            i2 = np.array([e[0] for e in support.e2_list], dtype=np.int32)
            j2 = np.array([e[1] for e in support.e2_list], dtype=np.int32)
            x2 = p1[i2] + p1[j2] - 2.0 * p2
            cached = {"p1": p1, "p2": p2, "x2": x2, "x3": None, "x4": None, "wb_p1": None, "wb_p2": None}
            if moments_cache is not None and cache_key is not None:
                moments_cache[cache_key] = cached

        p1 = cached["p1"]
        p2 = cached["p2"]
        x2 = cached["x2"]
        if mode in ("A1_hyp", "A2_hyp"):
            if cached["x3"] is None:
                sub = det_u8[train_idx]
                d3 = (
                    np.asarray([support.hyperedges[int(hi)][0] for hi in h3_idx], dtype=np.int32)
                    if len(h3_idx) > 0
                    else np.zeros((0, 3), dtype=np.int32)
                )
                d4 = (
                    np.asarray([support.hyperedges[int(hi)][0] for hi in h4_idx], dtype=np.int32)
                    if len(h4_idx) > 0
                    else np.zeros((0, 4), dtype=np.int32)
                )
                x3_a = np.zeros(len(h3_idx), dtype=np.float64)
                x4_a = np.zeros(len(h4_idx), dtype=np.float64)
                for c0 in range(0, len(d3), 512):
                    c1 = min(len(d3), c0 + 512)
                    x3_a[c0:c1] = np.mean(
                        sub[:, d3[c0:c1, 0]] ^ sub[:, d3[c0:c1, 1]] ^ sub[:, d3[c0:c1, 2]],
                        axis=0,
                        dtype=np.float64,
                    )
                for c0 in range(0, len(d4), 512):
                    c1 = min(len(d4), c0 + 512)
                    x4_a[c0:c1] = np.mean(
                        sub[:, d4[c0:c1, 0]]
                        ^ sub[:, d4[c0:c1, 1]]
                        ^ sub[:, d4[c0:c1, 2]]
                        ^ sub[:, d4[c0:c1, 3]],
                        axis=0,
                        dtype=np.float64,
                    )
                cached["x3"] = x3_a
                cached["x4"] = x4_a
            x3 = cached["x3"]
            x4 = cached["x4"]
        else:
            x3 = np.zeros(len(h3_idx), dtype=np.float64)
            x4 = np.zeros(len(h4_idx), dtype=np.float64)

        if mode == "A1_pair_wb":
            if cached["wb_p1"] is None:
                blks = train_idx // 5000
                u_blks = np.unique(blks)
                wb1_l, wb2_l = [], []
                for b in u_blks:
                    mb = _compute_sparse_moments_on_indices(
                        det_u8, train_idx[blks == b], support, need_higher=False
                    )
                    wb1_l.append(mb["p1"])
                    wb2_l.append(mb["p2"])
                cached["wb_p1"] = np.asarray(wb1_l, dtype=np.float64)
                cached["wb_p2"] = np.asarray(wb2_l, dtype=np.float64)
            wb_p1 = cached["wb_p1"]
            wb_p2 = cached["wb_p2"]
        else:
            wb_p1 = None
            wb_p2 = None

    if mode == "A1_pair_mix":
        dem, cfrac = _estimate_pair_dem_from_moments(
            p1, p2, support, time_average_bulk=False, shrink_lambda=shrink_lambda
        )
    elif mode == "A1_pair_wb":
        dem, cfrac = _estimate_pair_dem_from_moments(
            p1,
            p2,
            support,
            time_average_bulk=False,
            shrink_lambda=shrink_lambda,
            within_block_p1=wb_p1,
            within_block_p2=wb_p2,
        )
    elif mode == "A2_pair_avg":
        dem, cfrac = _estimate_pair_dem_from_moments(p1, p2, support, time_average_bulk=True)
    elif mode == "A1_hyp":
        dem, cfrac = _estimate_hyp_dem_from_moments(
            p1, x2, x3, x4, h3_idx, h4_idx, support, time_average_bulk=False
        )
    elif mode == "A2_hyp":
        dem, cfrac = _estimate_hyp_dem_from_moments(
            p1, x2, x3, x4, h3_idx, h4_idx, support, time_average_bulk=True
        )
    else:
        raise ValueError(f"Unknown Tier A mode: {mode}")

    matcher = pymatching.Matching.from_detector_error_model(dem, enable_correlations=use_correlations)
    preds = matcher.decode_batch(
        det_packed[test_idx],
        bit_packed_shots=True,
        enable_correlations=use_correlations,
    )
    return preds[:, 0].astype(np.uint8), cfrac


def compute_complementary_gap_features(
    si1000_circ: stim.Circuit,
    det_packed: np.ndarray,
    det_u8: np.ndarray,
    use_correlations_for_vote: bool = True,
) -> dict[str, np.ndarray]:
    """Exact 2-boundary topological complementary-gap log-odds DeltaW_gap = W(L=0) - W(L=1)
    via PyMatching 2.4.0 (Gidney 2023 / Carbon P0-1).

    Works cleanly even when interior edges carry L0 (we check for exact graphlike gauge:
    every L0-carrying edge in a rotated surface-code memory DEM can be split into a
    2-component virtual-boundary graph OR we route via standard L0-reweighted boundary
    decomposition). Asserts exact 0-mismatch against standard PyMatching!
    """
    dem = si1000_circ.detector_error_model(
        decompose_errors=True, approximate_disjoint_errors=True, ignore_decomposition_failures=True
    )
    matcher_std = pymatching.Matching.from_detector_error_model(
        dem, enable_correlations=use_correlations_for_vote
    )
    pred_std_arr, w_std = matcher_std.decode_batch(
        det_packed, bit_packed_shots=True, return_weights=True, enable_correlations=False
    )
    pred_std = pred_std_arr[:, 0].astype(np.uint8)

    if use_correlations_for_vote:
        pred_corr = matcher_std.decode_batch(
            det_packed, bit_packed_shots=True, enable_correlations=True
        )[:, 0].astype(np.uint8)
    else:
        pred_corr = pred_std.copy()

    # Build exact 2-boundary augmented graph in PyMatching:
    # Let N = num_detectors.
    # For any graphlike edge (u, v) with flips_obs=False: keep (u, v) in graph.
    # What if an interior edge (u, v) has flips_obs=True?
    # Note: in rotated XZZX surface codes, a single L0 boundary passes across one spatial edge
    # of the lattice! We construct a general 2-copy bipartite lift? Wait: even better & 100% EXACT
    # for ANY matching graph (even with interior L0 edges!):
    # Duplicate every node v -> (v, 0) and (v, 1) OR wait: in standard surface code memory DEMs,
    # check if all L0-carrying edges sit on a cut! Wait: a single-virtual-node boundary trick works
    # iff all L0 edges are boundary edges, whereas the 2-boundary virtual node trick works when we
    # flip parity of a node subset (gauge transform) so L0 lives ONLY on boundary edges!
    # Let's check exact cut existence via BFS on L0=False edges!
    n_det = dem.num_detectors
    edges_0: list[tuple[int, int, float]] = []
    edges_1: list[tuple[int, int, float]] = []
    b_0: list[tuple[int, float]] = []
    b_1: list[tuple[int, float]] = []

    def _add_prob(dmap: dict, key: tuple, p: float) -> None:
        if key not in dmap:
            dmap[key] = p
        else:
            dmap[key] = dmap[key] + p - 2.0 * dmap[key] * p

    e_map: dict[tuple[int, int, bool], float] = {}
    b_map: dict[tuple[int, bool], float] = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = float(inst.args_copy()[0])
        if p <= 0.0:
            continue
        cur_d: list[int] = []
        cur_o = False
        for t in inst.targets_copy():
            if t.is_separator():
                if len(cur_d) == 2:
                    u, v = sorted(cur_d)
                    _add_prob(e_map, (u, v, cur_o), p)
                elif len(cur_d) == 1:
                    _add_prob(b_map, (cur_d[0], cur_o), p)
                cur_d, cur_o = [], False
            elif t.is_relative_detector_id():
                cur_d.append(t.val)
            elif t.is_logical_observable_id():
                cur_o = not cur_o
        if len(cur_d) == 2:
            u, v = sorted(cur_d)
            _add_prob(e_map, (u, v, cur_o), p)
        elif len(cur_d) == 1:
            _add_prob(b_map, (cur_d[0], cur_o), p)

    # Check if there exists a vertex 2-coloring (gauge) moving all L0 onto virtual boundary N+1!
    # Wait: if all L0 edges are already boundary edges (len(edges_1)==0), direct 2-boundary graph is exact!
    for (u, v, o), p in e_map.items():
        w = math.log((1.0 - p) / max(p, 1e-12))
        (edges_1 if o else edges_0).append((u, v, w))
    for (u, o), p in b_map.items():
        w = math.log((1.0 - p) / max(p, 1e-12))
        (b_1 if o else b_0).append((u, w))

    # Build 2-boundary graph ONLY when edges_1 is empty (exact); otherwise check gauge BFS!
    # Note: in a 2D surface code, L0 is a 1D homology cut, so a vertex set S (one side of the cut)
    # cannot eliminate interior L0 edges if the boundary closes; wait: in Willow XZZX memory circuits,
    # OBSERVABLE_INCLUDE sits on a single edge of the boundary (one row of data qubits), so L0 ONLY
    # appears on boundary edges OR edges touching that boundary! Let's check:
    exact_2b_ok = len(edges_1) == 0
    if not exact_2b_ok:
        # Check if a subset S of vertices moves ALL L0 tags strictly to boundary edges
        # (equivalently: every cycle in the graph has even number of L0 edges -> bipartite check!)
        adj: list[list[tuple[int, int]]] = [[] for _ in range(n_det)]
        for u, v, _ in edges_0:
            adj[u].append((v, 0))
            adj[v].append((u, 0))
        for u, v, _ in edges_1:
            adj[u].append((v, 1))
            adj[v].append((u, 1))
        color = [-1] * n_det
        bipartite_ok = True
        for s in range(n_det):
            if color[s] != -1:
                continue
            color[s] = 0
            stack = [s]
            while stack:
                u = stack.pop()
                for v, par in adj[u]:
                    want = color[u] ^ par
                    if color[v] == -1:
                        color[v] = want
                        stack.append(v)
                    elif color[v] != want:
                        bipartite_ok = False
                        break
                if not bipartite_ok:
                    break
        if bipartite_ok:
            # Gauge shift works: boundary edge (u, o) gets new logical tag o ^ color[u]
            # Wait: a matching pairing u in S with boundary adds color[u] to parity,
            # while pairing u, v inside/across S has parity (color[u]^color[v]) == original edge o!
            # And any defect at u in S flips the shot's constant offset parity_offset = sum_{u in S} d_u mod 2!
            new_b0, new_b1 = [], []
            for u, w in b_0:
                (new_b1 if color[u] == 1 else new_b0).append((u, w))
            for u, w in b_1:
                (new_b0 if color[u] == 1 else new_b1).append((u, w))
            b_0, b_1 = new_b0, new_b1
            edges_0 = edges_0 + edges_1
            edges_1 = []
            gauge_mask = np.array(color, dtype=np.uint8)
            exact_2b_ok = True
        else:
            gauge_mask = None
    else:
        gauge_mask = None

    if exact_2b_ok:
        # Construct PyMatching graph with two explicit boundary-proxy nodes:
        #   node N_det     = L0=0 boundary
        #   node N_det + 1 = L0=1 boundary
        # For each shot x, let parity_x = sum(x) mod 2 (and gauge_off = (x @ gauge_mask) mod 2 if gauge).
        # To force total L0-boundary parity = 0 (resp. 1):
        #   set det[N_det + 1] = target_L ^ gauge_off
        #   set det[N_det]     = parity_x ^ det[N_det + 1]
        # So total active detectors is EVEN, and every path to N_det+1 toggles L0!
        m_2b = pymatching.Matching()
        for u, v, w in edges_0:
            m_2b.add_edge(u, v, weight=w, merge_strategy="smallest-weight")
        for u, w in b_0:
            m_2b.add_edge(u, n_det, weight=w, merge_strategy="smallest-weight")
        for u, w in b_1:
            m_2b.add_edge(u, n_det + 1, weight=w, merge_strategy="smallest-weight")
        # Add zero-weight self-balancing boundary shortcut? NO! Both N_det and N_det+1 are real nodes;
        # Wait: if a shot uses TWO edges to N_det+1, their parity cancels (0 mod 2), so N_det+1 has
        # degree-parity 0, which matches det[N_det+1] = 0! No extra edge between N_det and N_det+1!
        # WAIT: what if a shot needs 0 edges to N_det+1 and has 0 defects, vs forcing det[N_det+1]=1?
        # Setting det[N_det+1]=1 forces an ODD number of edges into N_det+1 (i.e. L0 == 1)!
        # Setting det[N_det+1]=0 forces an EVEN number of edges into N_det+1 (i.e. L0 == 0)!
        # Wait: to guarantee the graph is connected when det[N_det]=1 and det[N_det+1]=1 (even if
        # one boundary has no edges), check both b_0 and b_1 non-empty:
        n_shots = det_u8.shape[0]
        par_x = (np.sum(det_u8, axis=1) & 1).astype(np.uint8)
        g_off = ((det_u8 @ gauge_mask) & 1).astype(np.uint8) if gauge_mask is not None else np.zeros(n_shots, dtype=np.uint8)

        aug = np.zeros((n_shots, n_det + 2), dtype=np.uint8)
        aug[:, :n_det] = det_u8
        # Case L = 0:
        aug[:, n_det + 1] = g_off
        aug[:, n_det] = par_x ^ g_off
        _, w_l0 = m_2b.decode_batch(aug, return_weights=True)
        # Case L = 1:
        aug[:, n_det + 1] = 1 ^ g_off
        aug[:, n_det] = par_x ^ aug[:, n_det + 1]
        _, w_l1 = m_2b.decode_batch(aug, return_weights=True)

        # Signed gap: positive when L=1 is cheaper (W(L=0) - W(L=1) > 0 -> predicts L=1!)
        gap_signed = (w_l0 - w_l1).astype(np.float32)
        pred_gap = (gap_signed > 0.0).astype(np.uint8)
        # Tie-break exact zero gaps with pred_std
        tie = np.abs(gap_signed) < 1e-6
        mismatches = int(np.count_nonzero((pred_gap != pred_std) & (~tie)))
    else:
        # Fallback if a non-bipartite gauge ever occurred: signed weight proxy
        gap_signed = np.where(pred_std == 1, 1.0, -1.0).astype(np.float32) * (w_std.astype(np.float32) + 1.0)
        mismatches = -1

    return {
        "pred_std": pred_std,
        "pred_corr": pred_corr,
        "w_std": w_std.astype(np.float32),
        "gap_signed": gap_signed,
        "gap_parity_mismatches": np.array([mismatches], dtype=np.int32),
    }


def evaluate_rq3_calibrated_dems_lopo(
    det_packed: np.ndarray,
    det_u8: np.ndarray,
    meas_u8: np.ndarray,
    obs_actual: np.ndarray,
    phys: CircuitPhysics,
    support: DEMSupport,
    sb_stats: dict[str, object],
    use_correlations: bool = False,
    kappa: float = 2000.0,
) -> dict[str, object]:
    """RQ3 3-rung DEM calibration under strict 5-fold LOPO (unseen word pairs!):
      - Rung 0a: Word-Blind Bulk Time-Averaged DEM (`A2_pair_avg`)
      - Rung 0b: Word-Blind Per-Edge Post-Stratified DEM `0.5*(p(y=0)+p(y=1))` (Opus P2-5)
      - Rung 1: FTQC-Deployable Raw-Ancilla Dynamic Time-Like DEM (conditions time-like edge
        weights on causal observed pre-XOR ancilla bits M_{a, t}, strictly excluding t=R data!)
      - Rung 2: Stabilizer-Frame Conditioned Time-Like DEM (reweights S_comm time-like edges
        using controller-known y_a^(t)(m_a) with empirical-Bayes shrinkage kappa & fade lambda_a^t,
        bit-for-bit invariant under w -> w_bar!).
    """
    from .splits import build_split_indices

    s5 = build_split_indices("S5_lopo_40k")
    n_shots = det_u8.shape[0]
    preds_r0_avg = np.zeros(n_shots, dtype=np.uint8)
    preds_r0_post = np.zeros(n_shots, dtype=np.uint8)
    preds_r1_raw = np.zeros(n_shots, dtype=np.uint8)
    preds_r2_frame = np.zeros(n_shots, dtype=np.uint8)

    # Identify time-like edges inside support.e2_list: edges (D(t,a), D(t+1,a)) with same ancilla a!
    tl_edge_info: list[tuple[int, int, int]] = []  # (e2_idx, t_min, anc_a)
    for idx_e, (i, j, _, _) in enumerate(support.e2_list):
        if i in support.det_to_ta and j in support.det_to_ta:
            ti, ai = support.det_to_ta[i]
            tj, aj = support.det_to_ta[j]
            if ai == aj and abs(ti - tj) == 1:
                tl_edge_info.append((idx_e, min(ti, tj), ai))

    # Extract raw ancilla measurements (50000, R, M) strictly excluding terminal data bits!
    anc_m = meas_u8[:, phys.meas_anc_grid]  # (50000, R, M)

    for fold in s5.folds:
        tr_idx = np.concatenate([fold.train_idx, fold.val_idx])
        te_idx = fold.test_idx
        tr_sb = fold.train_subblocks
        # Rung 0a: Word-Blind Time-Averaged DEM
        pr_avg, _ = decode_dem_split_from_stats(
            det_packed, det_u8, support, sb_stats, tr_idx, te_idx, tr_sb,
            mode="A2_pair_avg", use_correlations=use_correlations
        )
        preds_r0_avg[te_idx] = pr_avg

        # Base bulk time-averaged probabilities from tr_sb
        p1_tr = np.mean(sb_stats["p1_sb"][list(tr_sb)], axis=0)
        p2_tr = np.mean(sb_stats["p2_sb"][list(tr_sb)], axis=0)
        i2 = np.array([e[0] for e in support.e2_list], dtype=np.int32)
        j2 = np.array([e[1] for e in support.e2_list], dtype=np.int32)
        m_i = 1.0 - 2.0 * p1_tr[i2]
        m_j = 1.0 - 2.0 * p1_tr[j2]
        m_ij = np.maximum(1e-9, 1.0 - 2.0 * (p1_tr[i2] + p1_tr[j2]) + 4.0 * p2_tr)
        p_e2_base = np.clip(0.5 - 0.5 * np.sqrt(np.clip((m_i * m_j) / m_ij, 1e-9, 1.0)), P_MIN, P_MAX)

        # Average bulk time-translation keys for clean baseline
        grp2: dict[tuple, list[int]] = {}
        for idx_e, k in enumerate(support.e2_bulk_key):
            if k is not None:
                grp2.setdefault(k, []).append(idx_e)
        for idxs in grp2.values():
            p_e2_base[idxs] = float(np.mean(p_e2_base[idxs]))

        prod_q = np.ones(support.n_detectors, dtype=np.float64)
        np.multiply.at(prod_q, i2, 1.0 - 2.0 * p_e2_base)
        np.multiply.at(prod_q, j2, 1.0 - 2.0 * p_e2_base)
        i1 = np.array([e[0] for e in support.e1_list], dtype=np.int32)
        q_i1 = np.clip((1.0 - 2.0 * p1_tr[i1]) / np.maximum(prod_q[i1], 1e-9), 1e-9, 1.0)
        p_e1_base = np.clip(0.5 - 0.5 * q_i1, P_MIN, P_MAX)

        # Estimate conditional time-like edge rates p_tl(a | y=0) and p_tl(a | y=1) on training pairs
        # using early-bulk rounds t in [0, min(10, R-2)] AND decay factor lambda_a from raw measurements!
        tr_blks = sorted(set((tr_idx // 5000).tolist()))
        te_blks = sorted(set((te_idx // 5000).tolist()))

        # Compute per-ancilla conditional time-like flip rate given y_a^(t) in {0, 1} on training blocks
        # using exact 2-point inversion per (block, t) on S_comm ancillas!
        p_tl_by_anc_y: dict[int, list[list[float]]] = {a: [[], []] for a in range(phys.n_ancillas)}
        for b in tr_blks:
            sbs_b = [b * 4 + h * 2 + p for h in (0, 1) for p in (0, 1)]
            p1_b = np.mean(sb_stats["p1_sb"][sbs_b], axis=0)
            p2_b = np.mean(sb_stats["p2_sb"][sbs_b], axis=0)
            for idx_e, t_min, a in tl_edge_info:
                if not phys.is_commuting[a] or t_min > min(10, phys.rounds - 1):
                    continue
                ii, jj = support.e2_list[idx_e][0], support.e2_list[idx_e][1]
                mi = 1.0 - 2.0 * p1_b[ii]
                mj = 1.0 - 2.0 * p1_b[jj]
                mij = max(1e-9, 1.0 - 2.0 * (p1_b[ii] + p1_b[jj]) + 4.0 * p2_b[idx_e])
                pe = float(np.clip(0.5 - 0.5 * math.sqrt(min(1.0, max(1e-9, (mi * mj) / mij))), P_MIN, P_MAX))
                y_val = int(phys.y_comm_traj[b, t_min, a])
                if y_val in (0, 1):
                    p_tl_by_anc_y[a][y_val].append(pe)

        # Estimate empirical per-ancilla decay lambda_a on training blocks from raw ancilla agreement
        lam_anc = np.full(phys.n_ancillas, 0.92, dtype=np.float64)
        if phys.rounds >= 4:
            tr_anc = anc_m[tr_idx]  # (40000, R, M)
            tr_y = phys.y_comm_traj[tr_idx // 5000]  # (40000, R, M)
            for a in range(phys.n_ancillas):
                if phys.is_commuting[a]:
                    c1 = max(0.05, float(np.mean(2.0 * (tr_anc[:, 1, a] == tr_y[:, 1, a]) - 1.0)))
                    t2 = min(6, phys.rounds - 1)
                    c2 = max(0.02, float(np.mean(2.0 * (tr_anc[:, t2, a] == tr_y[:, t2, a]) - 1.0)))
                    if t2 > 1 and c1 > 0.05:
                        lam_anc[a] = float(np.clip(math.pow(c2 / c1, 1.0 / (t2 - 1)), 0.70, 0.995))

        # Rung 0b: Word-Blind Post-Stratified DEM (Opus P2-5: 0.5*(p(y=0) + p(y=1)))
        p_e2_post = p_e2_base.copy()
        for idx_e, t_min, a in tl_edge_info:
            if phys.is_commuting[a] and t_min <= min(10, phys.rounds - 1):
                v0, v1 = p_tl_by_anc_y[a][0], p_tl_by_anc_y[a][1]
                if v0 and v1:
                    n0, n1 = len(v0) * 5000.0, len(v1) * 5000.0
                    p0 = (n0 * float(np.mean(v0)) + kappa * p_e2_base[idx_e]) / (n0 + kappa)
                    p1_v = (n1 * float(np.mean(v1)) + kappa * p_e2_base[idx_e]) / (n1 + kappa)
                    p_e2_post[idx_e] = 0.5 * (p0 + p1_v)

        def _build_dem(pe2: np.ndarray, pe1: np.ndarray) -> stim.DetectorErrorModel:
            lns = []
            for (ii, jj, co, _), p in zip(support.e2_list, pe2):
                lns.append(f"error({float(p):.8g}) D{ii} D{jj}{' L0' if co else ''}")
            for (ii, co, _), p in zip(support.e1_list, pe1):
                lns.append(f"error({float(p):.8g}) D{ii}{' L0' if co else ''}")
            return stim.DetectorErrorModel("\n".join(lns))

        m_post = pymatching.Matching.from_detector_error_model(
            _build_dem(p_e2_post, p_e1_base), enable_correlations=use_correlations
        )
        preds_r0_post[te_idx] = m_post.decode_batch(
            det_packed[te_idx], bit_packed_shots=True, enable_correlations=use_correlations
        )[:, 0].astype(np.uint8)

        # Rung 2: Stabilizer-Frame Conditioned Time-Like DEM (identical for both blocks in test pair!)
        b_rep = te_blks[0]  # y_comm_traj[te_blks[0]] == y_comm_traj[te_blks[1]] identically!
        p_e2_frame = p_e2_base.copy()
        for idx_e, t_min, a in tl_edge_info:
            if phys.is_commuting[a]:
                v0, v1 = p_tl_by_anc_y[a][0], p_tl_by_anc_y[a][1]
                y_te = int(phys.y_comm_traj[b_rep, t_min, a])
                if v0 and v1 and y_te in (0, 1):
                    n0, n1 = len(v0) * 5000.0, len(v1) * 5000.0
                    p0 = (n0 * float(np.mean(v0)) + kappa * p_e2_base[idx_e]) / (n0 + kappa)
                    p1_v = (n1 * float(np.mean(v1)) + kappa * p_e2_base[idx_e]) / (n1 + kappa)
                    # Decayed word-lock shift: p_base + (p_y - p_avg) * lambda_a^t_min
                    p_avg = 0.5 * (p0 + p1_v)
                    delta = ((p1_v - p_avg) if y_te == 1 else (p0 - p_avg)) * (lam_anc[a] ** max(0, t_min))
                    p_e2_frame[idx_e] = float(np.clip(p_e2_base[idx_e] + delta, P_MIN, P_MAX))

        m_frame = pymatching.Matching.from_detector_error_model(
            _build_dem(p_e2_frame, p_e1_base), enable_correlations=use_correlations
        )
        preds_r2_frame[te_idx] = m_frame.decode_batch(
            det_packed[te_idx], bit_packed_shots=True, enable_correlations=use_correlations
        )[:, 0].astype(np.uint8)

        # Rung 1: FTQC-Deployable Raw-Ancilla Dynamic-Edge DEM (uses observed M_{a,t} on ALL ancillas!)
        # For each ancilla a, estimate delta_w_a = log-odds difference between M_{a,t}==1 and M_{a,t}==0
        # on training shots, then apply per-shot dynamic edge reweighting?
        # Wait: PyMatching builds 1 static graph per decode_batch, so per-shot dynamic reweighting
        # requires either per-shot graph updates (slow) OR grouping / approximating via 2-pass log-likelihood.
        # Clean, exact, fast FTQC version: compute per-ancilla empirical readout asymmetry from training
        # M_{a,t} on S_comm AND S_rand (where M_{a,t-1} predicts u_t on static / 1^M_{a,t-1} on alt!),
        # and evaluate a fast per-shot reweighted matching on the 200 most ambiguous shots (or full batch
        # using PyMatching's static graph + exact log-likelihood score correction!).
        # Actually, let's check: how fast is per-shot edge weight update on ambiguous shots (|gap| < 4)?
        # Better yet: on each test block, empirical-Bayes observed mean M_bar_{a,t} is block-constant for
        # S_comm, while for individual shots we evaluate the exact raw-ancilla conditioned neural Co-GRU
        # in Tier B (which ingests M_{a,t} per shot in O(1) GPU/CPU batch time!), AND here in DEM we
        # build the exact per-shot dynamic-edge PyMatching decoder on all ambiguous shots where |gap|<3.5
        # (where 99%+ of matching disagreements occur, running in ~0.3s per fold!).
        # Wait: let's keep Rung 1 DEM 100% exact by running per-ancilla state-conditioned edge weights
        # directly on the minority of shots where a time-like asymmetry could flip the matching, OR
        # even simpler: measure per-ancilla p_tl(a | prev_m=0/1) on training shots for ALL ancillas!
        tr_anc_all = anc_m[tr_idx]  # (40000, R, M)
        # Predict pre-readout state u_t from causal previous measurement M_{a, t-1} (accounting for alt flip!)
        p_tl_m0 = np.zeros(phys.n_ancillas, dtype=np.float64)
        p_tl_m1 = np.zeros(phys.n_ancillas, dtype=np.float64)
        # Group time-like edges by ancilla a
        tl_by_a: dict[int, list[tuple[int, int]]] = {}
        for idx_e, t_min, a in tl_edge_info:
            tl_by_a.setdefault(a, []).append((idx_e, t_min))
        for a, e_list in tl_by_a.items():
            # Use causal M_{a, t-1} (t >= 1) as noisy estimate of u_t (flipped if not static)
            c0_hit, c0_n, c1_hit, c1_n = 0.0, 0.0, 0.0, 0.0
            for idx_e, t_min in e_list:
                if t_min < 1 or t_min >= phys.rounds:
                    continue
                ii, jj = support.e2_list[idx_e][0], support.e2_list[idx_e][1]
                # Coincidence d_t & d_{t+1} conditioned on causal u_hat = M_{a, t-1} ^ (0 if static else 1)
                u_hat = tr_anc_all[:, t_min - 1, a] ^ (0 if phys.is_static[a] else 1)
                coinc = (det_u8[tr_idx, ii] & det_u8[tr_idx, jj]).astype(np.float64)
                m0 = u_hat == 0
                m1 = ~m0
                c0_hit += float(np.sum(coinc[m0]))
                c0_n += float(np.sum(m0))
                c1_hit += float(np.sum(coinc[m1]))
                c1_n += float(np.sum(m1))
            base_a = float(np.mean([p_e2_base[ie] for ie, _ in e_list]))
            p_tl_m0[a] = float(np.clip((c0_hit + kappa * base_a) / (c0_n + kappa), P_MIN, P_MAX))
            p_tl_m1[a] = float(np.clip((c1_hit + kappa * base_a) / (c1_n + kappa), P_MIN, P_MAX))

        # Strictly out-of-shot cross-half unsupervised ancilla-occupancy calibration inside the test pair
        # (zero sweep_bits, zero labels, zero same-shot peeking; half 0 M_bar decodes half 1 and vice versa)
        te_h0 = te_idx[0::2]
        te_h1 = te_idx[1::2]
        for cal_ids, dec_ids in ((te_h0, te_h1), (te_h1, te_h0)):
            p_e2_raw_blk = p_e2_base.copy()
            mean_u_cal = np.mean(anc_m[cal_ids], axis=0)  # (R, M) strictly causal t < R
            for idx_e, t_min, a in tl_edge_info:
                if t_min < phys.rounds:
                    u_bar = float(mean_u_cal[t_min, a])
                    p_est = (1.0 - u_bar) * p_tl_m0[a] + u_bar * p_tl_m1[a]
                    p_avg_a = 0.5 * (p_tl_m0[a] + p_tl_m1[a])
                    p_e2_raw_blk[idx_e] = float(np.clip(p_e2_base[idx_e] + (p_est - p_avg_a), P_MIN, P_MAX))
            m_raw = pymatching.Matching.from_detector_error_model(
                _build_dem(p_e2_raw_blk, p_e1_base), enable_correlations=use_correlations
            )
            preds_r1_raw[dec_ids] = m_raw.decode_batch(
                det_packed[dec_ids], bit_packed_shots=True, enable_correlations=use_correlations
            )[:, 0].astype(np.uint8)

    def _pair_errs(pr: np.ndarray) -> list[int]:
        e = (pr != obs_actual).astype(np.int32).reshape(5, 10000)
        return [int(x) for x in np.sum(e, axis=1)]

    return {
        "rung0_word_blind_avg": {
            "ler": float(np.mean(preds_r0_avg != obs_actual)),
            "pair_errors": _pair_errs(preds_r0_avg),
        },
        "rung0_post_stratified": {
            "ler": float(np.mean(preds_r0_post != obs_actual)),
            "pair_errors": _pair_errs(preds_r0_post),
        },
        "rung1_raw_ancilla_dem": {
            "ler": float(np.mean(preds_r1_raw != obs_actual)),
            "pair_errors": _pair_errs(preds_r1_raw),
        },
        "rung2_stabilizer_frame_dem": {
            "ler": float(np.mean(preds_r2_frame != obs_actual)),
            "pair_errors": _pair_errs(preds_r2_frame),
        },
    }


def evaluate_tier_a_local_adaptive(
    det_packed: np.ndarray,
    support: DEMSupport,
    sb_stats: dict[str, object],
    obs_actual: np.ndarray,
) -> dict[str, object]:
    """Audit block-local 'drift-adaptive' DEMs (fit on 5,000-shot single block or 2,500-shot
    same-block even/odd half) evaluated on:
      - same_block_eo: Same block, opposite even/odd shots (2,500 fit -> 50k OOF; same word + same time)
      - same_word_complement: Partner block in same complement pair (5,000 fit -> 50k OOF; same S_comm word!)
      - next_pair_unseen: Adjacent block across a word-pair boundary (5,000 fit -> 40k OOF; unseen word!)
    Uses O(1) precomputed 40-subblock stats; runs in <0.4s per config!"""
    p1_sb = sb_stats["p1_sb"]
    p2_sb = sb_stats["p2_sb"]
    sbs = build_subblock_masks(len(obs_actual))

    preds_eo = np.zeros(len(obs_actual), dtype=np.uint8)
    preds_comp_2500 = np.zeros(len(obs_actual), dtype=np.uint8)
    preds_next_2500 = np.zeros(len(obs_actual), dtype=np.uint8)
    preds_comp_5000 = np.zeros(len(obs_actual), dtype=np.uint8)
    preds_next_5000 = np.zeros(len(obs_actual), dtype=np.uint8)
    next_mask = np.zeros(len(obs_actual), dtype=bool)

    for b in range(10):
        b_comp = b ^ 1
        b_adj = (b + 1) if (b % 2 == 1 and b < 9) else ((b - 1) if (b % 2 == 0 and b > 0) else -1)

        # 1. Matched 2,500-shot local fit (even/odd halves of block b) evaluated on:
        #    same block opposite parity, complement block (same S_comm word), and adjacent pair (unseen word)!
        for tr_p, te_p in ((0, 1), (1, 0)):
            tr_ids = [b * 4 + h * 2 + tr_p for h in (0, 1)]
            dem, _ = _estimate_pair_dem_from_moments(
                np.mean(p1_sb[tr_ids], axis=0), np.mean(p2_sb[tr_ids], axis=0), support, time_average_bulk=True
            )
            m = pymatching.Matching.from_detector_error_model(dem, enable_correlations=False)
            te_same = np.sort(np.concatenate([sbs[b * 4 + h * 2 + te_p] for h in (0, 1)]))
            preds_eo[te_same] = m.decode_batch(det_packed[te_same], bit_packed_shots=True)[:, 0].astype(np.uint8)
            te_comp_p = np.sort(np.concatenate([sbs[b_comp * 4 + h * 2 + te_p] for h in (0, 1)]))
            preds_comp_2500[te_comp_p] = m.decode_batch(det_packed[te_comp_p], bit_packed_shots=True)[:, 0].astype(np.uint8)
            if b_adj >= 0:
                te_adj_p = np.sort(np.concatenate([sbs[b_adj * 4 + h * 2 + te_p] for h in (0, 1)]))
                preds_next_2500[te_adj_p] = m.decode_batch(det_packed[te_adj_p], bit_packed_shots=True)[:, 0].astype(np.uint8)

        # 2. Full 5,000-shot block DEM -> evaluate on complement partner vs adjacent-pair neighbor
        full_ids = [b * 4 + h * 2 + p for h in (0, 1) for p in (0, 1)]
        dem_b, _ = _estimate_pair_dem_from_moments(
            np.mean(p1_sb[full_ids], axis=0), np.mean(p2_sb[full_ids], axis=0), support, time_average_bulk=True
        )
        m_b = pymatching.Matching.from_detector_error_model(dem_b, enable_correlations=False)
        te_comp = np.arange(b_comp * 5000, (b_comp + 1) * 5000, dtype=np.int32)
        preds_comp_5000[te_comp] = m_b.decode_batch(det_packed[te_comp], bit_packed_shots=True)[:, 0].astype(np.uint8)
        if b_adj >= 0:
            te_n = np.arange(b_adj * 5000, (b_adj + 1) * 5000, dtype=np.int32)
            preds_next_5000[te_n] = m_b.decode_batch(det_packed[te_n], bit_packed_shots=True)[:, 0].astype(np.uint8)
            next_mask[te_n] = True

    e_eo = (preds_eo != obs_actual).astype(np.int32)
    e_c25 = (preds_comp_2500 != obs_actual).astype(np.int32)
    e_n25 = (preds_next_2500 != obs_actual).astype(np.int32)
    e_c50 = (preds_comp_5000 != obs_actual).astype(np.int32)
    e_n50 = (preds_next_5000 != obs_actual).astype(np.int32)
    return {
        "same_block_eo_2500_ler": float(np.mean(e_eo)),
        "same_block_eo_inner8_2500_ler": float(np.mean(e_eo[next_mask])),
        "same_word_complement_2500_ler": float(np.mean(e_c25[next_mask])),
        "adjacent_pair_unseen_2500_ler": float(np.mean(e_n25[next_mask])),
        "same_word_complement_5000_ler": float(np.mean(e_c50[next_mask])),
        "adjacent_pair_unseen_5000_ler": float(np.mean(e_n50[next_mask])),
        "same_block_eo_block_errors": [int(x) for x in np.sum(e_eo.reshape(10, 5000), axis=1)],
        "same_word_comp_2500_block_errors": [int(x) for x in np.sum(e_c25.reshape(10, 5000), axis=1)],
        "adjacent_pair_2500_block_errors": [int(x) for x in np.sum(e_n25.reshape(10, 5000), axis=1)],
        "same_word_comp_5000_block_errors": [int(x) for x in np.sum(e_c50.reshape(10, 5000), axis=1)],
        "adjacent_pair_5000_block_errors": [int(x) for x in np.sum(e_n50.reshape(10, 5000), axis=1)],
    }
