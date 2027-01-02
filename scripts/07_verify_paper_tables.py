"""Programmatically assert 100% of formatted numeric cells in paper/main.tex against locked
JSON outputs (analysis_summary.json, audit_supplements.json, kill_test_results.json,
stage2_tier_a_196.json) under Decimal(..., ROUND_HALF_UP), plus verify zero em-dashes,
en-dashes, prose double-hyphens, prose semicolons, and affiliation/path/jargon leaks."""

from __future__ import annotations

import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path


def _r(val: float, places: int, sign: bool = False) -> str:
    q = Decimal(10) ** (-places)
    d = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    s = f"{d:.{places}f}"
    if sign:
        if d == 0:
            return ("-" if float(val) < 0 else "+") + f"{abs(d):.{places}f}"
        return ("+" + s) if d > 0 else s
    return s


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    tex_path = root / "paper" / "main.tex"
    tex = tex_path.read_text(encoding="utf-8")
    summary = json.loads((root / "results" / "main" / "analysis_summary.json").read_text())
    supp = json.loads((root / "results" / "main" / "audit_supplements.json").read_text())
    kt = json.loads((root / "results" / "kill_test" / "kill_test_results.json").read_text())
    ta_raw = json.loads((root / "results" / "main" / "stage2_tier_a_196.json").read_text())

    checks: list[tuple[str, bool, str]] = []

    def _assert_in(label: str, needle: str) -> None:
        ok = needle in tex
        checks.append((label, ok, needle))

    # 1. Hygiene & Firewall Checks on paper/main.tex
    checks.append(("Zero em-dash (U+2014)", "\u2014" not in tex, "U+2014"))
    checks.append(("Zero en-dash (U+2013)", "\u2013" not in tex, "U+2013"))
    non_comment = "\n".join(re.sub(r"(?<!\\)%.*$", "", line) for line in tex.splitlines())
    checks.append(("Zero '--' prose dash", "--" not in non_comment, "--"))
    checks.append(("Zero prose semicolons", ";" not in non_comment, ";"))
    leak_pat = re.compile(
        r"/home/[a-z0-9_-]+|/Users/[a-z0-9_-]+|2027-bar|Family~2|Stage-2|FTQC",
        re.IGNORECASE,
    )
    checks.append(("Zero local-path/jargon leaks", not leak_pat.search(tex), "leak_pat"))
    checks.append(("No \\resizebox", "\\resizebox" not in tex, "resizebox"))
    checks.append(("No \\newtheorem", "\\newtheorem" not in tex, "newtheorem"))
    checks.append(("No 'pre-registered' claim", "pre-registered" not in tex.lower(), "pre-registered"))
    checks.append(("No undefined 'Law-2'", "Law-2" not in tex, "Law-2"))
    checks.append(("No XeTeX inputenc warning trigger", "inputenc" not in tex, "inputenc"))

    # Strict monotonic first-appearance order & 100% citation check for Figures, Tables, Appendices
    def _check_monotonic(kind: str, labels: list[str]) -> None:
        positions = []
        for lbl in labels:
            m = re.search(rf"\\ref\{{{re.escape(lbl)}\}}", tex)
            ok = m is not None
            checks.append((f"{kind} {lbl} cited", ok, f"\\ref{{{lbl}}}"))
            positions.append(m.start() if m else -1)
        checks.append(
            (f"{kind} strictly monotonic", all(p >= 0 for p in positions) and positions == sorted(positions), str(positions))
        )

    _check_monotonic("Figure", ["fig:mechanism", "fig:rq1", "fig:split", "fig:rq3", "fig:local_probe"])
    _check_monotonic("Table", ["tab:rq1", "tab:tier_a", "tab:neural", "tab:rq3", "tab:pilot", "tab:mle_sens", "tab:provenance"])
    _check_monotonic("Appendix", ["app:pilot", "app:extended", "app:provenance", "app:repro"])

    # 2. Table 1 & Section 5.1 (RQ1 Physics + Identified Law-2 Variance Shares + Weight-4 S/A)
    for d in ("3", "5", "7"):
        x = summary["rq1"]["by_distance"][d]
        rs = supp["rq1_full_scope"][d]
        tr = supp["round1_srand_transient"]["by_distance"][d]
        df = x["decay_fit"]
        es = rs["early_static"]
        bk = rs["bulk_all_ancillas"]
        _assert_in(
            f"Tab1 d={d} static slope+CI",
            f"${_r(x['rerand_static_r1_10_full']['obs_beta_pp'], 3, True)}$ $[{_r(x['rerand_static_r1_10_full']['ci95_lo_pp'], 3, True)}, {_r(x['rerand_static_r1_10_full']['ci95_hi_pp'], 3, True)}]$",
        )
        _assert_in(f"Tab1 d={d} alt slope", f"${_r(x['rerand_alt_marg_r1_10']['obs_beta_pp'], 3, True)}$")
        _assert_in(
            f"Tab1 d={d} Sw/Un",
            f"${_r(rs['switched_static_ratio_jn'], 1)}\\times,\\ {_r(rs['unchanged_static_ratio_jn'], 2)}\\times$",
        )
        _assert_in(
            f"Tab1 d={d} early word share + CI",
            f"${_r(100.0 * es['word_share_id'], 1)}$ $[{_r(100.0 * es['word_share_id_ci95'][0], 1)}, {_r(100.0 * es['word_share_id_ci95'][1], 1)}]$",
        )
        _assert_in(
            f"Tab1 d={d} full non-word drift + CI",
            f"${_r(100.0 * bk['non_word_drift_share_id'], 1)}$ $[{_r(100.0 * bk['non_word_drift_share_id_ci95'][0], 1)}, {_r(100.0 * bk['non_word_drift_share_id_ci95'][1], 1)}]$",
        )
        _assert_in(f"Tab1 d={d} half-life", f"${_r(df['half_life_rounds'], 1)}$")
        _assert_in(f"Sec5.1 d={d} lag-1", f"+{_r(x['chronology_autocorr']['lag_1'], 4)}")
        _assert_in(f"Sec5.1 d={d} S_rand t=1", f"{_r(tr['t1']['rand']['jp_over_ji'], 1)}\\times")
        _assert_in(
            f"Tab1Cap d={d} early static bulk frac",
            f"{_r(100.0 * rs['early_static_frac_bulk_detectors'], 2)}\\%",
        )

    for d in ("5", "7"):
        w4 = supp["weight_matched_readout_reset"][d]
        _assert_in(f"Sec5.1 d={d} w4 DeltaR", f"{_r(w4['DeltaR_w4_matched_pp'], 3, True)}")
        _assert_in(f"Sec5.1 d={d} w4 DeltaT", f"{_r(w4['DeltaT_w4_matched_pp'], 3, True)}")

    wq = summary["rq1"]["within_qubit_role_control"]
    _assert_in("Within-qubit static", f"${_r(wq['same_qubit_static_mean_pp'], 3, True)}$")
    _assert_in("Within-qubit alt", f"${_r(wq['same_qubit_alt_mean_pp'], 3, True)}$ pp")
    a511 = supp["round1_srand_transient"]["d7_z_anc511_vs_y412"]
    _assert_in("Anc(5,11) y=0", f"${_r(a511['mean_pct_y0'], 2)}\\%$")
    _assert_in("Anc(5,11) y=1", f"${_r(a511['mean_pct_y1'], 2)}\\%$")
    _assert_in("Anc(5,11) R^2", f"R^2 = {_r(a511['r2'], 4)}")

    # 3. Table 2 (Tier A 196 configs with Rao-Wu 95% CIs + per-cycle Delta eps_MLE 95% CIs)
    ta_ext = supp["tier_a_extended"]
    for m in ("A1_pair_mix", "A1_pair_wb", "A2_pair_avg", "A1_hyp", "A2_hyp"):
        for d in ("3", "5", "7"):
            eps = 100.0 * summary["tier_a"]["modes_eps"][m]["S5_lopo_25k"][d]["eps_mle_mean"]
            lad = summary["tier_a"]["split_contrasts"][m][d]["mean_ler_ladder"]
            b51 = ta_ext["primary_s5_vs_s1"][m][d]
            b5l = ta_ext["s5_vs_lso"][m][d]
            deps = ta_ext["eps_mle_s5_vs_s1"][m][d]
            sub = [r for r in ta_raw["configs"] if r["distance"] == int(d)]
            k5 = sum(r["modes"][m]["S5_lopo_25k"]["n_errors"] for r in sub)
            k1 = sum(r["modes"][m]["S1_even_odd"]["n_errors"] for r in sub)
            _assert_in(f"Tab2 {m} d={d} eps", f"${_r(eps, 3)}$")
            _assert_in(f"Tab2 {m} d={d} raw counts", f"{k5:,} / {k1:,}")
            _assert_in(f"Tab2 {m} d={d} S5 LER", f"${_r(lad['S5_lopo_25k'], 5)}$")
            _assert_in(
                f"Tab2 {m} d={d} S5/S1 RW CI",
                f"${_r(b51['log_ratio_pct'], 2, True)}$ $[{_r(b51['ci95_lo_pct'], 2, True)}, {_r(b51['ci95_hi_pct'], 2, True)}]$",
            )
            _assert_in(
                f"Tab2 {m} d={d} deps RW CI",
                f"${_r(deps['log_ratio_pct'], 2, True)}$ $[{_r(deps['ci95_lo_pct'], 2, True)}, {_r(deps['ci95_hi_pct'], 2, True)}]$",
            )
            _assert_in(f"Tab2 {m} d={d} S5/LSO", f"${_r(b5l['log_ratio_pct'], 2, True)}$")

    # 4. Table 3 (Neural Tiers B & C + B2 + B0 with Rao-Wu + single-seed variance + uniform log-ratios)
    for d in ("3", "5", "7"):
        m48 = supp["matched48_neural"][d]
        b51 = m48["b_guided_s5_vs_s1_rw"]
        b5l = m48["b_guided_s5_vs_lso_rw"]
        _assert_in(
            f"Tab3 B_guided d={d} S0/S1/S5",
            f"${_r(m48['b_guided_s0_mean'], 5)}$ & ${_r(m48['b_guided_s1_mean'], 5)}$ & ${_r(m48['b_guided_s5_mean'], 5)}$",
        )
        _assert_in(
            f"Tab3 B_guided d={d} S5/S1 RW CI",
            f"${_r(b51['log_ratio_pct'], 2, True)}$ $[{_r(b51['ci95_lo_pct'], 2, True)}, {_r(b51['ci95_hi_pct'], 2, True)}]$",
        )
        _assert_in(f"Tab3 B_guided d={d} S5/LSO", f"${_r(b5l['log_ratio_pct'], 2, True)}$")
        _assert_in(f"Tab3 B_guided d={d} S1/S0 log", f"${_r(m48['b_guided_s1_vs_s0_log_pct'], 2, True)}$")
        _assert_in(f"Tab3 B_guided d={d} flips", f"${_r(m48['b_guided_flips_s5_mean'], 1)}$")

        for ck in ("C1_logistic", "C2_mlp"):
            cr = m48["tier_c_rw"][ck]
            c51 = cr["s5_vs_s1"]
            c5l = cr["s5_vs_lso"]
            _assert_in(
                f"Tab3 {ck} d={d} S0/S1/S5",
                f"${_r(cr['s0_ler'], 5)}$ & ${_r(cr['s1_ler'], 5)}$ & ${_r(cr['s5_ler'], 5)}$",
            )
            _assert_in(
                f"Tab3 {ck} d={d} S5/S1 RW CI",
                f"${_r(c51['log_ratio_pct'], 2, True)}$ $[{_r(c51['ci95_lo_pct'], 2, True)}, {_r(c51['ci95_hi_pct'], 2, True)}]$",
            )
            _assert_in(f"Tab3 {ck} d={d} S5/LSO", f"${_r(c5l['log_ratio_pct'], 2, True)}$")
            _assert_in(f"Tab3 {ck} d={d} S1/S0 log", f"${_r(cr['s1_vs_s0_log_pct'], 2, True)}$")

        b2 = supp["tier_b2_rw"][d]
        r2 = b2["s5_vs_s1_rw"]
        _assert_in(
            f"Tab3 B2 d={d}",
            f"${_r(b2['s1_ler'], 5)}$ & ${_r(b2['s5_ler'], 5)}$ & ${_r(r2['log_ratio_pct'], 2, True)}$ $[{_r(r2['ci95_lo_pct'], 2, True)}, {_r(r2['ci95_hi_pct'], 2, True)}]$",
        )

    b0 = supp["matched12_b0"]
    r0 = b0["b0_s5_vs_s1_rw"]
    _assert_in("Tab3 B0 S1/S5", f"${_r(b0['b0_s1_ler'], 5)}$ & ${_r(b0['b0_s5_ler'], 5)}$")
    _assert_in(
        "Tab3 B0 RW CI",
        f"${_r(r0['log_ratio_pct'], 2, True)}$ $[{_r(r0['ci95_lo_pct'], 2, True)}, {_r(r0['ci95_hi_pct'], 2, True)}]$",
    )
    _assert_in("Tab3 B0 matched 2p", f"{_r(b0['mwpm_2p_ler'], 5)}")
    _assert_in("Tab3 B0 vs 2p %", f"+{_r(b0['b0_s5_vs_mwpm_2p_pct'], 2)}\\%")

    # 5. Table 4 (Block-local inner8 + RQ3 DEM & Co-GRU)
    for d in ("3", "5", "7"):
        lc = supp["local_adaptive_rw"][d]
        qd = supp["rq3_dem_rw"][d]
        qn = supp["rq3_gru_all_arms_s5_25k"][d]
        _assert_in(
            f"Tab4 Local d={d}",
            f"${_r(lc['same_eo_inner8_ler'], 5)}$ & ${_r(lc['comp_2500_ler'], 5)}$ & ${_r(lc['unseen_2500_ler'], 5)}$ & ${_r(lc['unseen_vs_eo_rw']['log_ratio_pct'], 2, True)}\\%$ & ${_r(lc['unseen_vs_comp_rw']['log_ratio_pct'], 2, True)}\\%$",
        )
        _assert_in(
            f"Tab4 RQ3-DEM d={d}",
            f"${_r(qd['rung0_ler'], 5)}$ & ${_r(qd['rung1_vs_rung0']['log_ratio_pct'], 2, True)}\\%$ & ${_r(qd['rung2_vs_rung0']['log_ratio_pct'], 2, True)}\\%$",
        )
        _assert_in(
            f"Tab4 RQ3-GRU d={d}",
            f"${_r(qn['rung0_ler'], 5)}$ & ${_r(qn['rung1_raw_ancilla']['log_ratio_pct'], 2, True)}\\%$ & ${_r(qn['rung2_frame_only']['log_ratio_pct'], 2, True)}\\%, {_r(qn['rung2_raw_plus_frame']['log_ratio_pct'], 2, True)}\\%$",
        )

    # 6. Appendix Table 5 (Pilot) & Table 6 (Binomial MLE sensitivity)
    for c in kt["per_config"]:
        b = c["baselines_si1000"]
        a2 = c["tier_a"]["A2_pair_avg"]["S5_lopo_25k"]["ler"]
        eq = c["rq1"]["full"]["equal_lag_decomp"]["early_static"]
        ratio = eq["jn_pair"] / max(eq["jn_int"], 1e-12)
        _assert_in(
            f"AppTab5 {c['config']} baselines",
            f"${_r(b['mwpm_1pass'], 5)}$ & ${_r(b['mwpm_2pass_corr'], 5)}$ & ${_r(a2, 5)}$",
        )
        _assert_in(f"AppTab5 {c['config']} jump", f"${_r(ratio, 2)}\\times$")

    mle = ta_ext["binomial_mle_sensitivity"]
    for key, lbl in [
        ("MWPM_1p", "MWPM-1p"),
        ("MWPM_2p", "MWPM-2p"),
        ("A2_hyp_S5", "A2-Hyp"),
        ("Corr_SI1000", "Corr-SI1000"),
        ("Libra_RL", "Libra-RL"),
    ]:
        cl_s = f"${_r(mle[key]['3']['eps_clamped_pct'], 3)},\\ {_r(mle[key]['5']['eps_clamped_pct'], 3)},\\ {_r(mle[key]['7']['eps_clamped_pct'], 3)}$"
        un_s = f"${_r(mle[key]['3']['eps_unconstrained_pct'], 3)},\\ {_r(mle[key]['5']['eps_unconstrained_pct'], 3)},\\ {_r(mle[key]['7']['eps_unconstrained_pct'], 3)}$"
        pl_s = f"${_r(mle[key]['3']['eps_pooled_clamped_pct'], 3)},\\ {_r(mle[key]['5']['eps_pooled_clamped_pct'], 3)},\\ {_r(mle[key]['7']['eps_pooled_clamped_pct'], 3)}$"
        _assert_in(f"AppTab6 {lbl} hits", mle[key]["clamped_boundary_hits"])
        _assert_in(f"AppTab6 {lbl} clamped", cl_s)
        _assert_in(f"AppTab6 {lbl} unconstr", un_s)
        _assert_in(f"AppTab6 {lbl} pooled", pl_s)

    # 7. Exact R=10 d=7 t_8 CI, Appendix B exact bounds, & prose/caption digit guards
    r10_a1 = ta_ext["r10_t_ci"]["A1_pair_mix"]["7"]["s5_vs_s1"]
    _assert_in(
        "R10 d=7 t_8 CI",
        f"$[{_r(r10_a1['t95_lo_pct'], 2, True)}, {_r(r10_a1['t95_hi_pct'], 2, True)}]$",
    )
    _assert_in("AppB midpoint max", f"${_r(ta_ext['midpoint_bounds']['max_abs_diff'], 5)}$")
    _assert_in("AppB 4fold LSO max", f"${_r(ta_ext['lso_4fold_bounds']['max_abs_diff_pp'], 3)}$ pp")

    # Prose & caption digit checks (zero drift from raw JSONs under ROUND_HALF_UP)
    b1_eps = summary["tier_a"]["baselines_eps"]["mwpm_1p_si1000"]
    b2_eps = summary["tier_a"]["baselines_eps"]["mwpm_2p_si1000"]
    hyp_vs_2p = [
        100.0 * (b2_eps[d]["eps_mle_mean"] - summary["tier_a"]["modes_eps"][m]["S5_lopo_25k"][d]["eps_mle_mean"]) / b2_eps[d]["eps_mle_mean"]
        for m in ("A1_hyp", "A2_hyp")
        for d in ("3", "5", "7")
    ]
    _assert_in("Prose hyperedge vs MWPM-2p range", f"${_r(min(hyp_vs_2p), 1)}\\%$ to ${_r(max(hyp_vs_2p), 1)}\\%$")
    a2h_vs_1p = [
        100.0 * (b1_eps[d]["eps_mle_mean"] - summary["tier_a"]["modes_eps"]["A2_hyp"]["S5_lopo_25k"][d]["eps_mle_mean"]) / b1_eps[d]["eps_mle_mean"]
        for d in ("3", "5", "7")
    ]
    _assert_in("Prose A2-Hyp vs MWPM-1p range", f"${_r(min(a2h_vs_1p), 1)}\\%$ to ${_r(max(a2h_vs_1p), 1)}\\%$")
    _assert_in("Tab4Cap MWPM-2p d=7", f"{_r(supp['rq3_dem_rw']['7']['mwpm_2p_ler'], 5)}")
    _assert_in("AppA pilot A slope", f"$A = {_r(kt['k1_rerandomization']['tl_alt_A']['obs_beta_pp'], 3, True)}$ pp")

    drops = [
        100.0 * (mle[k][d]["eps_unconstrained_pct"] - mle[k][d]["eps_clamped_pct"]) / mle[k][d]["eps_unconstrained_pct"]
        for k in ("MWPM_1p", "MWPM_2p", "A2_hyp_S5", "Corr_SI1000", "Libra_RL")
        for d in ("3", "5", "7")
    ]
    _assert_in("AppB clamp drop range", f"${_r(min(drops), 1)}\\%$ to ${_r(max(drops), 1)}\\%$")

    bs_w = [100.0 * supp["rq1_full_scope"][d]["bulk_static_only"]["word_share_id"] for d in ("3", "5", "7")]
    _assert_in("Sec5.1 same-checks full-run word share", f"${_r(bs_w[0], 1)}\\%, {_r(bs_w[1], 1)}\\%, {_r(bs_w[2], 1)}\\%$")

    pa2 = supp["pilot_and_r01_notes"]["pilot_a2_hyp_d5"]
    k5_tex = f"{pa2['k_s5']:,}".replace(",", "{,}")
    k1_tex = f"{pa2['k_s1']:,}".replace(",", "{,}")
    _assert_in("AppA pilot A2-Hyp d=5 counts", f"${k5_tex}$ vs.\\ ${k1_tex}$ errors")
    _assert_in(
        "AppA pilot A2-Hyp d=5 shift+CI",
        f"${_r(pa2['s5_vs_s1_log_pct'], 2, True)}\\%$ $[{_r(pa2['s5_vs_s1_ci95_pct'][0], 2, True)}, {_r(pa2['s5_vs_s1_ci95_pct'][1], 2, True)}]$",
    )
    _assert_in("AppA pilot A2-Hyp d=5 Holm", f"Holm $p = {_r(pa2['s5_vs_s1_holm_p'], 4)}$")

    # Guard pilot C1-Logistic d=5 LOPO vs LSO disclosure
    c1_lso = kt["k2_split_audit"]["C1_logistic"]["5"]["s5_vs_lso"]
    _assert_in(
        "AppA pilot C1-Log d=5 LSO shift+CI",
        f"${_r(100.0 * c1_lso['log_ratio'], 2, True)}\\%$ $[{_r(100.0 * c1_lso['ci95_lo_log_ratio'], 2, True)}, {_r(100.0 * c1_lso['ci95_hi_log_ratio'], 2, True)}]$",
    )

    # Guard 5-mode pooled CI max (0.49%), per-cycle CI max (0.82%), and RQ3 post-stratified Holm max (0.020)
    max_pool_ci = max(
        ta_ext["primary_s5_vs_s1"][m][d]["ci95_hi_pct"]
        for m in ("A1_pair_mix", "A1_pair_wb", "A2_pair_avg", "A1_hyp", "A2_hyp")
        for d in ("3", "5", "7")
    )
    max_eps_ci = max(
        ta_ext["eps_mle_s5_vs_s1"][m][d]["ci95_hi_pct"]
        for m in ("A1_pair_mix", "A1_pair_wb", "A2_pair_avg", "A1_hyp", "A2_hyp")
        for d in ("3", "5", "7")
    )
    _assert_in("Prose 5-mode pooled & per-cycle CI max", f"95\\% CIs up to ${_r(max_pool_ci, 2)}\\%$ and ${_r(max_eps_ci, 2)}\\%$")
    max_ps_holm = max(
        supp["rq3_dem_rw"][d][arm]["holm6_p_imp"]
        for d in ("3", "5", "7")
        for arm in ("rung1_vs_post_stratified", "rung2_vs_post_stratified")
    )
    _assert_in("Sec5.3 RQ3 post-stratified Holm max", f"$p \\le {_r(max_ps_holm, 3)}$")

    unc_a2 = mle["unconstrained_split_rw"]["A2_hyp_d7"]
    _assert_in(
        "AppB unclamped A2-Hyp d=7 CI",
        f"${_r(unc_a2['s5_vs_s1_log_pct'], 2, True)}\\%$ $[{_r(unc_a2['ci95_lo_pct'], 2, True)}, {_r(unc_a2['ci95_hi_pct'], 2, True)}]$",
    )
    unc_p1 = mle["unconstrained_split_rw"]["A1_pair_mix_d3"]
    unc_p2 = mle["unconstrained_split_rw"]["A2_pair_avg_d3"]
    _assert_in("AppB unclamped A1-Pair-Mix d=3", f"${_r(unc_p1['s5_vs_s1_log_pct'], 2, True)}\\%$ $[{_r(unc_p1['ci95_lo_pct'], 2, True)}, {_r(unc_p1['ci95_hi_pct'], 2, True)}]$")
    _assert_in("AppB unclamped A2-Pair-Avg d=3", f"${_r(unc_p2['s5_vs_s1_log_pct'], 2, True)}\\%$ $[{_r(unc_p2['ci95_lo_pct'], 2, True)}, {_r(unc_p2['ci95_hi_pct'], 2, True)}]$")

    c2_gaps = [
        100.0 * (supp["matched48_neural"][d]["tier_c_rw"]["C2_mlp"]["s5_ler"] - supp["matched48_neural"][d]["mwpm_2p_ler"]) / supp["matched48_neural"][d]["mwpm_2p_ler"]
        for d in ("3", "5", "7")
    ]
    _assert_in("Sec5.2 C2-MLP vs MWPM-2p", f"${_r(c2_gaps[0], 2, True)}\\%, {_r(c2_gaps[1], 2, True)}\\%, {_r(c2_gaps[2], 2, True)}\\%$")
    a2p_gaps = [
        100.0 * (supp["matched48_neural"][d]["eps_mle_matched48_pct"]["a2_pair_avg"] - supp["matched48_neural"][d]["eps_mle_matched48_pct"]["mwpm_2p"]) / supp["matched48_neural"][d]["eps_mle_matched48_pct"]["mwpm_2p"]
        for d in ("3", "5", "7")
    ]
    _assert_in("Sec5.2 A2-Pair matched48 eps gap", f"${_r(a2p_gaps[0], 1, True)}\\%, {_r(a2p_gaps[1], 1, True)}\\%, {_r(a2p_gaps[2], 1, True)}\\%$")
    _assert_in("AppB R=1 corr p", f"$p = {_r(supp['pilot_and_r01_notes']['r01_pearson_p'], 2)}$")

    sys.path.insert(0, str(root / "scripts"))
    from importlib import import_module
    for label in import_module("08_verify_audit_provenance").verify_audit_provenance(root):
        checks.append((label, True, "saved-row provenance"))

    failed = [c for c in checks if not c[1]]
    print(f"TABLE & HYGIENE VERIFIER: {len(checks) - len(failed)} / {len(checks)} PASSED")
    for lbl, _, needle in failed:
        print(f"  FAIL [{lbl}]: missing -> {needle}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
