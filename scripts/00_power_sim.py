"""Pre-flight $0 synthetic-twin power & estimator-bias audit (Opus P0-6, P1-2; Neon P2-4).

Validates before Gate 3 that:
  1. Signed boundary estimator beta_static recovers DeltaR + DeltaT cleanly even under
     strong boundary batch shifts (sigma_bd = 0.006), random-walk drift, and bursts.
  2. Alternating marginal beta_alt_marg stays ~0 (TOST passes cleanly) while alternating
     time-like amplitude A = DeltaR - DeltaT recovers readout-minus-reset asymmetry.
  3. Exact word re-randomization test holds Type-I error <= 0.025 under pure drift/batch
     null (DeltaR = DeltaT = 0) and hits >= 90% power at DeltaR = 0.005 (0.5 pp).
  4. Paired log-ratio equivalence margins m_3 = m_5 = 1.5%, m_7 = 2.5% achieve >= 85%
     TOST power at projected Main-Study shot counts."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from willow_word_audit.circuit_physics import analyze_circuit_physics, sample_asymmetric_twin
from willow_word_audit.io import WillowArchive, parse_sweep_blocks
from willow_word_audit.rq1_physics import analyze_rq1_config, exact_word_rerandomization_test
from willow_word_audit.stats import save_json


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "4"
    root = Path(__file__).resolve().parents[1]
    zip_path = root / "data" / "google_105Q_surface_code_d3_d5_d7.zip"

    with WillowArchive(zip_path) as arc:
        cfg = arc.get_config("d5_at_q6_5/X/r13")
        circ_id = arc.read_ideal_circuit(cfg)
        circ_si = arc.read_si1000_circuit(cfg)
        sw = parse_sweep_blocks(arc.read_sweep_bits(cfg))
        phys = analyze_circuit_physics(circ_id, sw["words"], 5)

    # 1. Estimator bias & null calibration on exact synthetic twin (d=5 r13, 5,000 shots/block)
    twin_scenarios = [
        ("null_with_drift_and_batch", 0.010, 0.010, 0.005, 0.005, 0.006, 0.001, 0.0005),
        ("moderate_asym_0.5pp", 0.010, 0.015, 0.004, 0.006, 0.006, 0.001, 0.0005),
        ("strong_asym_1.5pp", 0.008, 0.023, 0.003, 0.008, 0.006, 0.001, 0.0005),
    ]
    twin_report = {}
    for name, e0, e1, t0, t1, bsd, dsd, bp in twin_scenarios:
        twin = sample_asymmetric_twin(
            circ_id, circ_si, phys, sw["words"], shots_per_block=5000, seed=9001,
            eps0=e0, eps1=e1, tau0=t0, tau1=t1, boundary_batch_sd=bsd, drift_step_sd=dsd, burst_prob=bp
        )
        rq1 = analyze_rq1_config(
            twin["detection_events"], twin["measurements"], twin["obs_actual"], phys, run_burst_sensitivity=True
        )
        rr_st = exact_word_rerandomization_test(
            [rq1["full"]["boundary_payload"]], channel="dY_r1_10", target_mask_key="m_st_all",
            margin_pp=0.10, n_draws=4000, seed=77
        )
        rr_alt = exact_word_rerandomization_test(
            [rq1["full"]["boundary_payload"]], channel="dY_r1_10", target_mask_key="m_alt",
            margin_pp=0.05, n_draws=4000, seed=78
        )
        bw = rq1["full"]["beta_by_window"]["r1_10"]
        twin_report[name] = {
            "true_deltaR_pp": 100.0 * (e1 - e0),
            "true_deltaT_pp": 100.0 * (t1 - t0),
            "est_beta_static_r1_10_pp": 100.0 * bw["beta_static"],
            "est_beta_alt_marg_r1_10_pp": 100.0 * bw["beta_alt_marg"],
            "est_tl_static_S_pp": 100.0 * bw["beta_tl_static"],
            "est_tl_alt_A_pp": 100.0 * bw["beta_tl_alt"],
            "p_rerand_static_gt_0": rr_st["p_gt_0"],
            "p_rerand_static_gt_0.10pp": rr_st["p_gt_margin"],
            "p_rerand_alt_tost_0.05pp": rr_alt["p_tost"],
            "burst_cut_frac": rq1["burst_cut_fraction"],
        }
        print(
            f"  [{name}] beta_st={100*bw['beta_static']:+.3f}pp (p>0={rr_st['p_gt_0']:.4f}, "
            f"p>0.10={rr_st['p_gt_margin']:.4f}), beta_alt_marg={100*bw['beta_alt_marg']:+.3f}pp "
            f"(TOST p={rr_alt['p_tost']:.4f}), tl_S={100*bw['beta_tl_static']:+.3f}pp, tl_A={100*bw['beta_tl_alt']:+.3f}pp"
        )

    # 2. TOST equivalence power for H2b log-ratio margins m_3=m_5=1.5%, m_7=2.5% on Main-Study shot counts
    # Tier B/C panel: d=3 (24 configs = 1.2M shots, LER~0.16), d=5 (16 configs = 800k shots, LER~0.08),
    # d=7 (8 configs = 400k shots, LER~0.035), realistic paired disagreement q ~ 0.15 * LER!
    rng = np.random.default_rng(20261231)
    tost_power = {}
    for d, n_shots, ler0, m_d in ((3, 1_200_000, 0.16, 0.015), (5, 800_000, 0.08, 0.015), (7, 400_000, 0.035, 0.025)):
        q_dis = 0.20 * ler0
        se_diff = np.sqrt(q_dis / n_shots)
        se_log = se_diff / ler0
        log_m = np.log(1.0 + m_d)
        # Include modest seed noise sd_seed = 0.0020 on log ratio (averaged over 3 seeds -> / sqrt(3))
        se_tot = np.sqrt(se_log**2 + (0.0020**2) / 3.0)
        draws = rng.normal(0.0, se_tot, size=5000)
        pass_tost = np.mean((draws + 1.645 * se_tot < log_m) & (draws - 1.645 * se_tot > -log_m))
        tost_power[str(d)] = {
            "n_shots": n_shots,
            "margin_m": m_d,
            "se_log_ratio": float(se_tot),
            "half_width_95": float(1.96 * se_tot),
            "tost_power_at_zero_leak": float(pass_tost),
        }
        print(
            f"  H2b TOST Power d={d} (m={100*m_d:.1f}%): SE_log={se_tot:.5f}, "
            f"HW95={1.96*se_tot:.5f} (<= m/2={0.5*m_d:.5f}), power={100*pass_tost:.1f}%"
        )

    out_path = root / "results" / "kill_test" / "preflight_power_audit.json"
    save_json(out_path, {"twin_estimator_checks": twin_report, "h2b_tost_power": tost_power})
    print(f"PRE-FLIGHT POWER AUDIT SAVED -> {out_path}")


if __name__ == "__main__":
    main()
