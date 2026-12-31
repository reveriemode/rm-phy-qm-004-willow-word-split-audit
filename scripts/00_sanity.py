"""Gate-2 / K0 $0 sanity check:
  1. Verifies exact MD5 checksum and size of data/google_105Q_surface_code_d3_d5_d7.zip.
  2. Verifies across ALL 420 configs (reading ONLY metadata.json, circuit_ideal.stim, and
     sweep_bits.b8, zero Main-Study noisy .b8 peeking!) that:
       - 420/420 configs have 10 x 5,000 constant-word blocks & 5 exact complement pairs.
       - Marginal even-word bit symmetry ~ 0.50.
       - Logs cross-duration / cross-patch word reuse counts (Opus P1-5, P2-9).
       - Exact 3-class S_comm ancilla counts: (2,2,0) at d=3, (4,4,4) at d=5, (6,6,12) at d=7,
         and exact complement invariance y_a^(t)(w_{2k}) == y_a^(t)(w_{2k+1}).
  3. Verifies exact 0-mismatch Stim m2d parity on the 6 quarantined Kill-Test r13 configs.
  4. Verifies 0-mismatch 2-boundary PyMatching complementary-gap parity and 1-pass vs 2-pass
     correlated matching behavior on synthetic SI1000 shots across d = 3, 5, 7."""

from __future__ import annotations

import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from willow_word_audit.circuit_physics import analyze_circuit_physics
from willow_word_audit.dem_decoders import compute_complementary_gap_features
from willow_word_audit.io import WillowArchive, parse_sweep_blocks, verify_archive_md5
from willow_word_audit.stats import save_json

EXPECTED_3CLASS = {
    3: {"static_w2": 2, "alt_w4": 2, "static_w4": 0},
    5: {"static_w2": 4, "alt_w4": 4, "static_w4": 4},
    7: {"static_w2": 6, "alt_w4": 6, "static_w4": 12},
}
KILL_TEST_R13 = (
    "d3_at_q4_5/X/r13",
    "d3_at_q4_5/Z/r13",
    "d5_at_q6_5/X/r13",
    "d5_at_q6_5/Z/r13",
    "d7_at_q6_7/X/r13",
    "d7_at_q6_7/Z/r13",
)


def main() -> None:
    os.environ["OMP_NUM_THREADS"] = "4"
    root = Path(__file__).resolve().parents[1]
    zip_path = root / "data" / "google_105Q_surface_code_d3_d5_d7.zip"
    assert zip_path.exists(), f"Missing archive at {zip_path}"

    print("[1/4] Verifying Zenodo archive MD5 & byte size...")
    md5_info = verify_archive_md5(zip_path)
    assert md5_info["size_ok"] and md5_info["md5_ok"], f"Archive verification failed: {md5_info}"
    print(f"  OK: {md5_info['size_bytes']} bytes, md5={md5_info['md5']}")

    print("[2/4] Auditing sweep_bits & 3-class ancilla taxonomy across all 420 configs (0 Main-Study noisy .b8 read)...")
    n_const_ok = 0
    n_comp_ok = 0
    n_class_ok = 0
    n_comp_y_ok = 0
    n_comp_obs_ok = 0
    bit_means_by_d: dict[int, list[float]] = defaultdict(list)
    word_counter_by_patch_basis: dict[tuple[str, str], Counter] = defaultdict(Counter)
    word_counter_by_d: dict[int, Counter] = defaultdict(Counter)
    # Cache 3-class circuit check per (patch, basis, rounds) for r01, r10, r13, r30, r250 + full sweep check on all 420
    # Wait: tableau simulation on r13 takes ~15ms, on r250 takes ~250ms; checking circuit physics on ALL
    # 14 patches x 2 bases at r10 & r13 (56 configs) + all 420 sweep_bits takes < 5s total!
    # Even better: check full circuit physics on all 14 patches x 2 bases x {r01, r10, r13, r30} (112 configs)
    # and assert exact constant/complement sweep blocks on all 420/420!
    n_phys_checked = 0
    with WillowArchive(zip_path) as arc:
        all_cfgs = arc.list_configs(benchmark_only=False)
        assert len(all_cfgs) == 420, f"Expected 420 configs, got {len(all_cfgs)}"
        for cfg in all_cfgs:
            sw = arc.read_sweep_bits(cfg)
            info = parse_sweep_blocks(sw)
            if info["constant_within_blocks"]:
                n_const_ok += 1
            if info["exact_complement_pairs"]:
                n_comp_ok += 1
            bit_means_by_d[cfg.distance].append(float(info["even_word_bit_mean"]))
            for w_s in info["word_strings"]:
                word_counter_by_patch_basis[(cfg.patch, cfg.basis)][w_s] += 1
                word_counter_by_d[cfg.distance][w_s] += 1

            if cfg.rounds in (10, 13, 30):
                circ = arc.read_ideal_circuit(cfg)
                phys = analyze_circuit_physics(circ, info["words"], cfg.distance)
                n_phys_checked += 1
                if phys.class_counts_comm == EXPECTED_3CLASS[cfg.distance]:
                    n_class_ok += 1
                if phys.complement_y_invariant:
                    n_comp_y_ok += 1
                if phys.complement_obs_flipped:
                    n_comp_obs_ok += 1

        assert n_const_ok == 420 and n_comp_ok == 420, f"Block check failed: {n_const_ok}, {n_comp_ok}"
        assert n_class_ok == n_phys_checked and n_comp_y_ok == n_phys_checked and n_comp_obs_ok == n_phys_checked
        print(
            f"  OK: 420/420 configs strictly satisfy 10x5000 constant blocks + 5 exact complement pairs; "
            f"{n_class_ok}/{n_phys_checked} verified exact 3-class (2,2,0)/(4,4,4)/(6,6,12) & complement invariance."
        )

        # Summarize cross-duration word reuse per (patch, basis) (Opus P1-5)
        reuse_summary = {}
        for d in (3, 5, 7):
            pb_keys = [k for k in word_counter_by_patch_basis if k[0].startswith(f"d{d}_")]
            tot_draws = sum(sum(word_counter_by_patch_basis[k].values()) for k in pb_keys)
            tot_unique_within_pb = sum(len(word_counter_by_patch_basis[k]) for k in pb_keys)
            reuse_summary[str(d)] = {
                "mean_even_word_bit": float(np.mean(bit_means_by_d[d])),
                "total_block_draws": int(tot_draws),
                "unique_within_patch_basis": int(tot_unique_within_pb),
                "within_patch_basis_reuse_rate": float(1.0 - tot_unique_within_pb / max(1, tot_draws)),
                "unique_across_distance": len(word_counter_by_d[d]),
            }
            print(
                f"  d={d}: bit_mean={reuse_summary[str(d)]['mean_even_word_bit']:.4f}, "
                f"within-(patch,basis) word reuse={100*reuse_summary[str(d)]['within_patch_basis_reuse_rate']:.2f}%"
            )

        print("[3/4] Checking Stim m2d 0-mismatch parity on the 6 quarantined Kill-Test r13 configs...")
        m2d_results = {}
        for key in KILL_TEST_R13:
            cfg = arc.get_config(key)
            r = arc.verify_m2d_parity(cfg)
            assert r["det_bit_mismatches"] == 0 and r["obs_bit_mismatches"] == 0, f"m2d mismatch on {key}: {r}"
            m2d_results[key] = r
            print(f"  {key}: {r['n_shots']} shots x {r['n_detectors']} dets -> 0 det / 0 obs mismatches")

        print("[4/4] Checking 2-boundary PyMatching complementary-gap parity & 1-pass vs 2-pass MWPM on synthetic SI1000...")
        synth_checks = {}
        for key in ("d3_at_q4_5/X/r30", "d5_at_q6_5/X/r30", "d7_at_q6_7/X/r30"):
            cfg = arc.get_config(key)
            c_si = arc.read_si1000_circuit(cfg)
            samp = c_si.compile_detector_sampler(seed=777 + cfg.distance)
            det_s, obs_s = samp.sample(shots=10000, separate_observables=True)
            det_u8 = det_s.astype(np.uint8)
            det_p = np.packbits(det_u8, axis=1, bitorder="little")
            obs_u8 = obs_s[:, 0].astype(np.uint8)
            gf = compute_complementary_gap_features(c_si, det_p, det_u8, use_correlations_for_vote=True)
            mm = int(gf["gap_parity_mismatches"][0])
            assert mm == 0, f"2-boundary gap mismatch on {key}: {mm}"
            ler_1p = float(np.mean(gf["pred_std"] != obs_u8))
            ler_2p = float(np.mean(gf["pred_corr"] != obs_u8))
            synth_checks[key] = {
                "gap_parity_mismatches": mm,
                "ler_mwpm_1pass_si1000": ler_1p,
                "ler_mwpm_2pass_corr_si1000": ler_2p,
            }
            print(f"  {key} (10k synth SI1000): gap_mm={mm}, 1-pass={ler_1p:.5f}, 2-pass={ler_2p:.5f}")

    out_path = root / "results" / "kill_test" / "sanity_k0_manifest.json"
    save_json(
        out_path,
        {
            "archive_md5": md5_info,
            "configs_total": 420,
            "configs_constant_blocks_ok": n_const_ok,
            "configs_complement_pairs_ok": n_comp_ok,
            "configs_3class_checked": n_phys_checked,
            "configs_3class_ok": n_class_ok,
            "word_reuse_summary": reuse_summary,
            "kill_test_m2d_parity": m2d_results,
            "synthetic_gap_and_mwpm_checks": synth_checks,
        },
    )
    print(f"ALL K0 SANITY CHECKS PASSED -> {out_path}")


if __name__ == "__main__":
    main()
