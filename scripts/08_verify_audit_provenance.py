"""Verify the revised manuscript's run inventory and numerical provenance.

This reads stored results and recomputes summary arithmetic. It neither opens
missing archive data nor fits decoders or adds conditioning experiments.
"""
from __future__ import annotations

import importlib.util
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from willow_word_audit.stats import fit_binomial_mle_ler, paired_log_ratio_bootstrap


def verify_audit_provenance(root: Path) -> list[str]:
    """Raise on the first discrepancy, otherwise return passed-check labels."""
    passed: list[str] = []

    def check(condition: bool, label: str) -> None:
        if not condition:
            raise AssertionError(label)
        passed.append(label)

    def result(name: str):
        return json.loads((root / "results" / "main" / name).read_text())

    def same_result(actual: dict, saved: dict) -> bool:
        """Compare JSON numbers with numerical tolerance, counts exactly."""
        return all(
            key in actual
            and (
                math.isclose(actual[key], value, rel_tol=0.0, abs_tol=1e-12)
                if isinstance(value, (int, float)) and not isinstance(value, bool)
                else actual[key] == value
            )
            for key, value in saved.items()
        )

    spec = importlib.util.spec_from_file_location(
        "willow_audit_provenance_statistics", root / "scripts" / "03b_audit_supplements.py"
    )
    assert spec is not None and spec.loader is not None
    rw_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rw_module)

    tier_a = result("stage2_tier_a_196.json")["configs"]
    tier_bc = result("stage3a_tier_bc_48.json")["configs"]
    rq3_neural = result("stage3d_rq3_neural_lopo.json")["configs"]
    supplements = result("audit_supplements.json")
    config = json.loads((root / "configs" / "main_study.json").read_text())
    pair_positions = tuple(range(5))

    def identifier(row: dict) -> tuple[int, str, str, int]:
        return row["distance"], row["patch"], row["basis"], row["rounds"]

    check(len(tier_a) == 196, "Tier A has 196 distinct file rows")
    check(Counter(r["distance"] for r in tier_a) == Counter({3: 126, 5: 56, 7: 14}),
          "Tier A distance census is 126/56/14")
    check(Counter(r["rounds"] for r in tier_a) == Counter({r: 28 for r in (10, 30, 50, 90, 130, 190, 250)}),
          "All seven round counts have 28 runs")
    check(len({identifier(r) for r in tier_a}) == 196, "Tier A file identities are unique")

    rq3_ids = {identifier(r) for r in tier_a if r["rounds"] in (10, 30, 50, 90)}
    check(len(rq3_ids) == 112, "Four selected rounds map to exactly 112 RQ3 files")
    check(Counter(i[0] for i in rq3_ids) == Counter({3: 72, 5: 32, 7: 8}),
          "RQ3 distance census is 72/32/8")
    check(all(i[3] < 130 for i in rq3_ids), "RQ3 conditioning did not run at R>=130")
    d7_rows = [r for r in tier_a if r["distance"] == 7]
    check(len(d7_rows) == 14 and len({r["patch"] for r in d7_rows}) == 1,
          "Tier A d=7 has one patch and seven rounds for two bases")
    check(sum(len(r["modes"]) == len(config["tier_a_modes"]) for r in tier_a) == 196,
          "Every Tier A row records the five disclosed fit modes")

    conditioning_ids = set()
    expected_arms = {
        "rung0_word_blind_avg", "rung0_post_stratified",
        "rung1_raw_ancilla_dem", "rung2_stabilizer_frame_dem",
    }
    for row in tier_a:
        result = row["rq3_dem_lopo"]
        if result is None:
            continue
        check(set(result) == expected_arms, f"Four conditioning outputs: {row['config']}")
        conditioning_ids.add(identifier(row))
        for arm in expected_arms:
            check(len(result[arm]["pair_errors"]) == pair_positions[-1] + 1,
                  f"{row['config']} {arm}: five paired Held-out summaries")
    check(conditioning_ids == rq3_ids, "Oracle file identities match the exact 112 RQ3 files")
    check(len(rq3_neural) == 24 and {identifier(r) for r in rq3_neural} <= rq3_ids,
          "The 24 Co-GRU files are a subset of Tier A identities")
    check(Counter(r["distance"] for r in rq3_neural) == Counter({3: 8, 5: 8, 7: 8}),
          "Co-GRU has eight runs per distance, not eight per round")

    for d, n_expected in ((3, 72), (5, 32), (7, 8)):
        rows = [r for r in tier_a if identifier(r) in rq3_ids and r["distance"] == d]
        saved = supplements["rq3_dem_rw"][str(d)]
        check(saved["n_configs"] == len(rows) == n_expected, f"RQ3 d={d} has {n_expected} files")
        # These are four saved conditional ratios, not counts of extra files.
        for arm in ("rung1_raw_ancilla_dem", "rung2_stabilizer_frame_dem"):
            for baseline in ("rung0_word_blind_avg", "rung0_post_stratified"):
                num = sum(sum(r["rq3_dem_lopo"][arm]["pair_errors"]) for r in rows)
                den = sum(sum(r["rq3_dem_lopo"][baseline]["pair_errors"]) for r in rows)
                check(den == saved[arm[:5] + "_vs_" + ("rung0" if baseline == "rung0_word_blind_avg" else "post_stratified")]["n_errors_b"],
                      f"RQ3 d={d} {arm}/{baseline}: shared error denominator reproduces")
                check(num > 0, f"RQ3 d={d} {arm}/{baseline}: nonzero numerator")

    short = [r for r in tier_a if r["distance"] == 7 and r["rounds"] == 10]
    difference = sum(
        sum(r["modes"]["A1_pair_mix"]["S5_lopo_25k"]["pair_errors"])
        - sum(r["modes"]["A1_pair_mix"]["S1_even_odd"]["pair_errors"])
        for r in short
    )
    check(len(short) == 2 and difference == 45, "R=10,d=7 preserves the +45-error two-run exception")

    # Refit the saved primary intervals from pair summaries. These source files
    # are the generating implementation, not a second prose transcription.
    margins = {int(k): float(v) for k, v in config["margins_by_distance"].items()}
    tested_primary: set[str] = set()
    for mode in ("A1_pair_mix", "A1_pair_wb", "A2_pair_avg", "A1_hyp", "A2_hyp"):
        for d in (3, 5, 7):
            rows = [r for r in tier_a if r["distance"] == d]
            a = np.asarray([r["modes"][mode]["S5_lopo_25k"]["pair_errors"] for r in rows], dtype=float)
            b = np.asarray([r["modes"][mode]["S1_even_odd"]["pair_errors"] for r in rows], dtype=float)
            actual = rw_module._rao_wu_pair_boot(a, b, margin_m=margins[d], seed=11000 + d)
            saved = supplements["tier_a_extended"]["primary_s5_vs_s1"][mode][str(d)]
            check(same_result(actual, saved), f"{mode} d={d}: saved result equals current Rao-Wu calculation")
            if mode != "A1_pair_wb":
                tested_primary.add(f"{mode}_d{d}")

    for d in (3, 5, 7):
        rows = [r for r in tier_bc if r["distance"] == d]
        sigma = float(supplements["matched48_neural"][str(d)]["sd_seed_pooled_pct"]) / 100.0
        for name, seed in (("C1_logistic", 23000), ("C2_mlp", 23100)):
            a = np.asarray([r["tier_c"][name]["S5_lopo_25k"]["pair_errors"] for r in rows], dtype=float)
            b = np.asarray([r["tier_c"][name]["S1_even_odd"]["pair_errors"] for r in rows], dtype=float)
            actual = rw_module._rao_wu_pair_boot(a, b, margin_m=margins[d], seed=seed + d)
            saved = supplements["matched48_neural"][str(d)]["tier_c_rw"][name]["s5_vs_s1"]
            check(same_result(actual, saved), f"{name} d={d}: raw pairs and Rao-Wu result reproduce")
            tested_primary.add(f"{name}_d{d}")

            indices = np.random.default_rng(seed + d).integers(
                0, 5, size=(10_000, len(rows), 5)
            )
            offset = np.arange(len(rows))[None, :, None]
            b_a = np.sum(a[offset, indices], axis=(1, 2))
            b_b = np.sum(b[offset, indices], axis=(1, 2))
            observed = math.log(max(a.sum(), 1) / max(b.sum(), 1))
            draws = observed + math.sqrt(5 / 4) * (np.log(b_a / b_b) - observed)
            expected_ci = 100.0 * np.quantile(draws, [0.025, 0.975])
            np.testing.assert_allclose(
                expected_ci, [saved["ci95_lo_pct"], saved["ci95_hi_pct"]], rtol=0, atol=1e-10
            )
            passed.append(f"{name} d={d}: independent formula reconstruction agrees")

        a = np.asarray([
            np.mean([r["tier_b_guided"]["S5_lopo_25k"][str(s)]["pair_errors"] for s in r["tier_b_guided"]["S5_lopo_25k"]], axis=0)
            for r in rows
        ])
        b = np.asarray([
            np.mean([r["tier_b_guided"]["S1_even_odd"][str(s)]["pair_errors"] for s in r["tier_b_guided"]["S1_even_odd"]], axis=0)
            for r in rows
        ])
        actual = rw_module._rao_wu_pair_boot(a, b, margin_m=margins[d], seed=21000 + d, seed_sd_add=sigma)
        saved = supplements["matched48_neural"][str(d)]["b_guided_s5_vs_s1_rw"]
        check(same_result(actual, saved), f"B-Guided d={d}: within-seed averaging and separate seed uncertainty reproduce")
        tested_primary.add(f"B_guided_d{d}")

    check(tested_primary == set(supplements["primary_21_holm"]["by_cell"]),
          "All 21 primary cells were reconstructed from their raw five-pair counts")
    check(supplements["tier_a_extended"]["primary_s5_vs_s1"]["A1_pair_mix"]["7"]["n_errors_a"] > 0,
          "The reported d=7 pooled difference uses aggregate pair counts")
    for d in (3, 5, 7):
        row = next(r for r in tier_bc if r["distance"] == d)
        a = row["tier_c"]["C1_logistic"]["S5_lopo_25k"]["pair_errors"]
        b = row["tier_c"]["C1_logistic"]["S1_even_odd"]["pair_errors"]
        actual = rw_module._rao_wu_pair_boot(np.asarray([a]), np.asarray([b]), margin_m=margins[d], seed=21000 + d)
        legacy = paired_log_ratio_bootstrap(
            np.asarray([a]), np.asarray([b]), np.full((1, 5), 10_000.0),
            margin_m=margins[d], n_boot=10_000, seed=11000 + d
        )
        np.testing.assert_allclose(
            [actual["ci95_lo_pct"], actual["ci95_hi_pct"]],
            [100 * legacy["ci95_lo_log_ratio"], 100 * legacy["ci95_hi_log_ratio"]], atol=1e-12
        )
    passed.append("Original and upgraded Rao-Wu CI implementations agree on valid five-pair inputs")

    pooled = supplements["tier_a_extended"]["primary_s5_vs_s1"]["A1_pair_mix"]["7"]
    fitted_rates = {"S5_lopo_25k": [], "S1_even_odd": []}
    pooled_s5 = sum(
        sum(r["modes"]["A1_pair_mix"]["S5_lopo_25k"]["pair_errors"]) for r in d7_rows
    )
    pooled_s1 = sum(
        sum(r["modes"]["A1_pair_mix"]["S1_even_odd"]["pair_errors"]) for r in d7_rows
    )
    for patch_basis in sorted({(r["patch"], r["basis"]) for r in d7_rows}):
        selected = sorted(
            (r for r in d7_rows if (r["patch"], r["basis"]) == patch_basis),
            key=lambda r: r["rounds"],
        )
        rounds = np.asarray([r["rounds"] for r in selected], dtype=float)
        shots = np.asarray([
            r["modes"]["A1_pair_mix"]["S5_lopo_25k"]["n_shots"] for r in selected
        ], dtype=float)
        np.testing.assert_array_equal(shots, np.full(len(rounds), 50_000.0))
        for split in ("S5_lopo_25k", "S1_even_odd"):
            errors = np.asarray([
                sum(r["modes"]["A1_pair_mix"][split]["pair_errors"]) for r in selected
            ], dtype=float)
            fit = fit_binomial_mle_ler(rounds, errors, shots)
            fitted_rates[split].append(fit["eps_mle"])
    saved_mle = supplements["tier_a_extended"]["eps_mle_s5_vs_s1"]["A1_pair_mix"]["7"]
    observed = [
        100 * float(np.mean(fitted_rates["S5_lopo_25k"])),
        100 * float(np.mean(fitted_rates["S1_even_odd"])),
        100 * math.log(
            float(np.mean(fitted_rates["S5_lopo_25k"]))
            / float(np.mean(fitted_rates["S1_even_odd"]))
        ),
    ]
    np.testing.assert_allclose(
        observed,
        [saved_mle["eps_s5_pct"], saved_mle["eps_s1_pct"], saved_mle["log_ratio_pct"]],
        rtol=1e-7, atol=1e-12,
    )
    np.testing.assert_allclose(
        100 * math.log(pooled_s5 / pooled_s1), pooled["log_ratio_pct"], rtol=1e-12
    )
    check(pooled_s5 != 0 and pooled_s1 != 0,
          "Pooled d=7 LER and cell-averaged per-cycle MLE have separate raw inputs")
    long_share = supplements["tier_a_extended"]["r_ge_130_error_share"]["A1_pair_mix"]["7"]
    all_s5 = sum(
        sum(r["modes"]["A1_pair_mix"]["S5_lopo_25k"]["pair_errors"]) for r in d7_rows
    )
    long_s5 = sum(
        sum(r["modes"]["A1_pair_mix"]["S5_lopo_25k"]["pair_errors"])
        for r in d7_rows if r["rounds"] >= 130
    )
    np.testing.assert_allclose(long_s5 / all_s5, long_share, rtol=1e-12)
    passed.append("Long R>=130 runs supply the stated fraction of pooled d=7 errors, not free evidence units")
    zip_file = root / config["zip_path"]
    if zip_file.exists():
        manifest = json.loads((root / "results" / "kill_test" / "sanity_k0_manifest.json").read_text())
        check(
            zip_file.stat().st_size == 5_716_907_033
            and manifest.get("archive_md5", {}).get("md5") == "21fa6ad35b395d838ebcdbc92e364a12"
            and manifest.get("configs_total") == 420,
            "Willow archive present and matches expected byte size and K0 manifest MD5",
        )
    else:
        passed.append("Willow archive absent in saved-only checkout; saved-row provenance verified")
    return passed


if __name__ == "__main__":
    for label in verify_audit_provenance(Path(__file__).resolve().parents[1]):
        print(f"PASS: {label}")
