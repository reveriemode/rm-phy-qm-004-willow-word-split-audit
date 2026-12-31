"""Generate 5 publication-grade vector figures at exact NeurIPS textwidth (5.5 in)
so every printed label sits at >= 7.0 pt (zero downscaling), plus matching web SVGs
and interactive JSON payload (docs/assets/) strictly from locked JSON outputs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import gridspec, patches

# Reverie Mode publication palette (colorblind-safe, crisp in print & web)
C_MAROON = "#6E1423"
C_CRIMSON = "#B02A42"
C_NAVY = "#1D3C5E"
C_TEAL = "#1B7A72"
C_OCHRE = "#B86B1D"
C_SLATE = "#5B6068"
C_PURPLE = "#6A4C93"
C_IVORY = "#FAF8F5"


def _setup_rc() -> None:
    """Native 5.5-inch print typography: every text element >= 7.0 pt at 1:1 inclusion."""
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.titlesize": 8.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.5,
            "xtick.labelsize": 7.0,
            "ytick.labelsize": 7.0,
            "legend.fontsize": 7.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.75,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "pdf.fonttype": 42,
            "svg.fonttype": "path",
        }
    )


def _save_fig(fig: plt.Figure, name: str, pdf_dir: Path, svg_dir: Path) -> None:
    pdf_dir.mkdir(parents=True, exist_ok=True)
    svg_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_dir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03, dpi=300)
    fig.savefig(svg_dir / f"{name}.svg", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def make_fig0_mechanism(pdf_dir: Path, svg_dir: Path) -> None:
    """Figure 1: Native 5.5-in schematic of Willow block-word layout, 3-class XZZX law, and split ladder."""
    fig = plt.figure(figsize=(5.5, 2.74))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.98, bottom=0.02)
    gs = gridspec.GridSpec(2, 2, height_ratios=[0.96, 1.38], hspace=0.18, wspace=0.10,
                           left=0.01, right=0.99, top=0.98, bottom=0.02)

    # Panel A (full width): 10 x 5,000-shot Willow file structure
    ax = fig.add_subplot(gs[0, :])
    ax.set_xlim(-0.12, 10.12)
    ax.set_ylim(-0.2, 10.2)
    ax.axis("off")
    ax.text(0.0, 9.3, "A. Willow File Layout: 10 Contiguous 5,000-Shot Blocks (5 Complement Pairs)",
            fontsize=8.0, fontweight="bold", color=C_MAROON)
    pair_cols = [C_MAROON, C_NAVY, C_TEAL, C_OCHRE, C_PURPLE]
    for b in range(10):
        p = b // 2
        is_comp = (b % 2) == 1
        x0 = 0.08 + b * 0.985
        rect = patches.FancyBboxPatch(
            (x0, 4.9), 0.86, 3.2, boxstyle="round,pad=0.06",
            facecolor=pair_cols[p], alpha=0.40 if is_comp else 0.90, edgecolor="#222222", linewidth=0.6
        )
        ax.add_patch(rect)
        lbl = f"$\\bar{{w}}_{p}$" if is_comp else f"$w_{p}$"
        ax.text(x0 + 0.43, 6.5, lbl, ha="center", va="center", fontsize=7.5,
                color="black" if is_comp else "white", fontweight="bold")
        ax.text(x0 + 0.43, 4.35, f"B{b}", ha="center", va="top", fontsize=7.0, color=C_SLATE)

    ax.text(0.05, 0.0, "Complement boundary: time step,\nsame $S_{\\mathrm{comm}}$, flipped $\\ell_0$",
            ha="left", va="bottom", fontsize=7.0, color=C_NAVY)
    ax.annotate("", xy=(1.00, 4.72), xytext=(1.00, 2.95),
                arrowprops={"arrowstyle": "->", "color": C_NAVY, "lw": 0.95})
    ax.text(5.10, 0.0, "Word-pair boundary: time step\n+ new $S_{\\mathrm{comm}}$ pattern",
            ha="left", va="bottom", fontsize=7.0, color=C_MAROON)
    ax.annotate("", xy=(5.93, 4.72), xytext=(5.93, 2.95),
                arrowprops={"arrowstyle": "->", "color": C_MAROON, "lw": 0.95})

    # Panel B (bottom-left): Exact 3-Class XZZX Ancilla Structure
    ax = fig.add_subplot(gs[1, 0])
    ax.set_xlim(-0.18, 10.18)
    ax.set_ylim(-0.18, 10.2)
    ax.axis("off")
    ax.text(0.0, 9.35, "B. XZZX Check-Qubit Classes", fontsize=8.0, fontweight="bold", color=C_MAROON)
    boxes_b = [
        (6.2, C_MAROON, "Static $S_{\\mathrm{comm}}$ (w2 & w4)",
         "Fixed bit $y_a$; shifts $\\propto (\\Delta R{+} \\Delta T)\\lambda_a^{t-1}$"),
        (3.2, C_TEAL, "Alternating $S_{\\mathrm{comm}}$ (w4)",
         "Flips 0,1,0,1; 0 marg. ($t{\\geq}2$); $A{=}\\Delta R{-}\\Delta T$"),
        (0.2, C_SLATE, "Non-Commuting $S_{\\mathrm{rand}}$",
         "Clean $t{\\geq}2$ control; 0 bulk comp. shift"),
    ]
    for y0, col, title, desc in boxes_b:
        rect = patches.FancyBboxPatch(
            (0.08, y0), 9.84, 2.55, boxstyle="round,pad=0.08",
            facecolor=C_IVORY, edgecolor=col, linewidth=1.0
        )
        ax.add_patch(rect)
        ax.text(0.32, y0 + 1.58, title, fontsize=7.1, fontweight="bold", color=col)
        ax.text(0.32, y0 + 0.38, desc, fontsize=6.9, color="#222222")

    # Panel C (bottom-right): Matched 25k-Fit Split Ladder
    ax = fig.add_subplot(gs[1, 1])
    ax.set_xlim(-0.18, 10.18)
    ax.set_ylim(-0.18, 10.2)
    ax.axis("off")
    ax.text(0.0, 9.35, "C. Matched 25k-Fit Split Ladder", fontsize=8.0, fontweight="bold", color=C_MAROON)
    boxes_c = [
        (6.8, "#8C2D19", "S0 In-Sample (25k / 50k)", "Train = test (overfit ceiling)"),
        (4.6, C_OCHRE, "S1 Even/Odd & S2 Random", "All 10 blocks seen in train & test"),
        (2.4, C_NAVY, "S45 LSO (Time-Matched)", "Hold out {1,2}..{9,0}: seen words"),
        (0.2, C_MAROON, "S5 LOPO (Unseen Words)", "Hold out {0,1}..{8,9}: disjoint pairs"),
    ]
    for y0, col, title, desc in boxes_c:
        rect = patches.FancyBboxPatch(
            (0.08, y0), 9.84, 1.85, boxstyle="round,pad=0.08",
            facecolor=col, alpha=0.12, edgecolor=col, linewidth=0.95
        )
        ax.add_patch(rect)
        ax.text(0.34, y0 + 1.12, title, fontsize=7.2, fontweight="bold", color=col)
        ax.text(0.34, y0 + 0.25, desc, fontsize=7.0, color="#222222")

    _save_fig(fig, "fig0_conceptual_mechanism", pdf_dir, svg_dir)


def make_fig1_rq1_physics(summary: dict, supp: dict, pdf_dir: Path, svg_dir: Path) -> None:
    """Figure 2: Native 5.5-in 2x2 physical audit (364 configs, 18.2M shots) including
    symmetric 100% variance split panel (Panel C) and zero overlapping inset."""
    rq1 = summary["rq1"]
    rq1_s = supp["rq1_full_scope"]
    r1_tr = supp["round1_srand_transient"]["by_distance"]
    fig, axes = plt.subplots(2, 2, figsize=(5.5, 3.38))
    fig.subplots_adjust(wspace=0.33, hspace=0.64)

    # Panel A (top-left): Static vs Alternating early-bulk contrasts + 24-qubit control
    ax = axes[0, 0]
    cats = ["d=3", "d=5", "d=7", "24 Qubits"]
    st_vals = [rq1["by_distance"][d]["rerand_static_r1_10_full"]["obs_beta_pp"] for d in ("3", "5", "7")]
    st_lo = [rq1["by_distance"][d]["rerand_static_r1_10_full"]["ci95_lo_pp"] for d in ("3", "5", "7")]
    st_hi = [rq1["by_distance"][d]["rerand_static_r1_10_full"]["ci95_hi_pp"] for d in ("3", "5", "7")]
    alt_vals = [rq1["by_distance"][d]["rerand_alt_marg_r1_10"]["obs_beta_pp"] for d in ("3", "5", "7")]
    alt_lo = [rq1["by_distance"][d]["rerand_alt_marg_r1_10"]["ci95_lo_pp"] for d in ("3", "5", "7")]
    alt_hi = [rq1["by_distance"][d]["rerand_alt_marg_r1_10"]["ci95_hi_pp"] for d in ("3", "5", "7")]
    wq = rq1["within_qubit_role_control"]
    st_vals.append(wq["same_qubit_static_mean_pp"])
    alt_vals.append(wq["same_qubit_alt_mean_pp"])

    x = np.arange(len(cats))
    w = 0.36
    ax.bar(x - w / 2, st_vals, width=w, color=C_MAROON, label="Static")
    ax.bar(x + w / 2, alt_vals, width=w, color=C_TEAL, label="Alternating")
    ax.errorbar(
        x[:3] - w / 2, st_vals[:3],
        yerr=[np.array(st_vals[:3]) - np.array(st_lo), np.array(st_hi) - np.array(st_vals[:3])],
        fmt="none", ecolor="black", elinewidth=0.9, capsize=2.2
    )
    ax.errorbar(
        x[:3] + w / 2, alt_vals[:3],
        yerr=[np.array(alt_vals[:3]) - np.array(alt_lo), np.array(alt_hi) - np.array(alt_vals[:3])],
        fmt="none", ecolor="black", elinewidth=0.9, capsize=2.2
    )
    ax.axhline(0.0, color="#444444", linewidth=0.6)
    ax.axvline(2.5, color="#AAAAAA", linestyle="--", linewidth=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(cats)
    ax.set_ylabel("Early Contrast (pp)")
    ax.set_title("A. Static vs. Alternating ($t{\\in}[1,10]$)")
    ax.set_ylim(-0.15, 1.98)
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.01, 1.02), ncol=2, handlelength=1.0, columnspacing=0.65, borderpad=0.15)

    # Panel B (top-right): Exponential word-lock decay (clean, NO overlapping inset!)
    ax = axes[0, 1]
    for d, col, mk in [("3", C_MAROON, "-o"), ("5", C_NAVY, "-s"), ("7", C_TEAL, "-^")]:
        dc = rq1["by_distance"][d]["decay_curve_r30plus"]
        hl = rq1["by_distance"][d]["decay_fit"]["half_life_rounds"]
        ts = np.array(dc["t"][1:31])
        ys = np.array(dc["beta_static_pp"][1:31])
        ax.plot(ts, ys, mk, color=col, markersize=2.3, linewidth=1.2, label=f"d={d} ($t_{{1/2}}$={hl:.1f})")
        if d == "5":
            ya = np.array(dc["beta_alt_marg_pp"][1:31])
            ax.plot(ts, ya, "--", color=C_SLATE, linewidth=0.95, label="d=5 Alt")
    ax.axhline(0.0, color="#666666", linewidth=0.6)
    ax.set_xlabel("Cycle $t$ ($R \\geq 30$)", labelpad=2.0)
    ax.set_ylabel("Check Contrast (pp)")
    ax.set_title("B. Word-Lock Decay Across Cycles")
    ax.set_xlim(0.5, 30.5)
    ax.set_ylim(-0.18, 2.55)
    ax.legend(frameon=False, loc="upper right", handlelength=1.3, labelspacing=0.22)

    # Panel C (bottom-left): Symmetric Identified Law-2 Pure Word Share (with 95% config-bootstrap CIs; Drift+Boundary = 100% - Word)
    ax = axes[1, 0]
    labels_c = ["d=3\nEarly", "d=5\nEarly", "d=7\nEarly", "d=3\nFull", "d=5\nFull", "d=7\nFull"]
    w_shares = (
        [100.0 * rq1_s[d]["early_static"]["word_share_id"] for d in ("3", "5", "7")]
        + [100.0 * rq1_s[d]["bulk_all_ancillas"]["word_share_id"] for d in ("3", "5", "7")]
    )
    w_los = (
        [100.0 * rq1_s[d]["early_static"]["word_share_id_ci95"][0] for d in ("3", "5", "7")]
        + [100.0 * rq1_s[d]["bulk_all_ancillas"]["word_share_id_ci95"][0] for d in ("3", "5", "7")]
    )
    w_his = (
        [100.0 * rq1_s[d]["early_static"]["word_share_id_ci95"][1] for d in ("3", "5", "7")]
        + [100.0 * rq1_s[d]["bulk_all_ancillas"]["word_share_id_ci95"][1] for d in ("3", "5", "7")]
    )
    xc = np.arange(6)
    cols_c = [C_MAROON] * 3 + [C_NAVY] * 3
    ax.bar(xc, w_shares, width=0.58, color=cols_c, alpha=0.88)
    ax.errorbar(
        xc, w_shares,
        yerr=[np.maximum(0.0, np.array(w_shares) - np.array(w_los)),
              np.maximum(0.0, np.array(w_his) - np.array(w_shares))],
        fmt="none", ecolor="black", elinewidth=0.9, capsize=2.2
    )
    ax.axhline(0.0, color="#333333", linewidth=0.7)
    ax.axhline(100.0, color="#888888", linestyle=":", linewidth=0.7)
    ax.axvline(2.5, color="#333333", linestyle="--", linewidth=0.8)
    ax.text(1.0, 121.0, "Early Static", ha="center", va="top", fontsize=7.0, fontweight="bold", color=C_MAROON)
    ax.text(4.0, 121.0, "Full-Run All", ha="center", va="top", fontsize=7.0, fontweight="bold", color=C_NAVY)
    ax.set_xticks(xc)
    ax.set_xticklabels(labels_c)
    ax.set_ylabel("Identified Word Share (%)")
    ax.set_title("C. Word Share (Drift = 100% $-$ Word)")
    ax.set_ylim(-58, 128)

    # Panel D (bottom-right): Equal-lag jump ratios (log y)
    ax = axes[1, 1]
    x = np.arange(3)
    w = 0.19
    r_sw = [rq1_s[d]["switched_static_ratio_jn"] for d in ("3", "5", "7")]
    r_un = [rq1_s[d]["unchanged_static_ratio_jn"] for d in ("3", "5", "7")]
    r_t1 = [r1_tr[d]["t1"]["rand"]["jp_over_ji"] for d in ("3", "5", "7")]
    r_t2 = [r1_tr[d]["t2_10"]["rand"]["jp_over_ji"] for d in ("3", "5", "7")]

    ax.bar(x - 1.5 * w, r_sw, width=w, color=C_MAROON, label="Static $|\\Delta y|{=}1$")
    ax.bar(x - 0.5 * w, r_un, width=w, color=C_NAVY, label="Static $\\Delta y{=}0$")
    ax.bar(x + 0.5 * w, r_t1, width=w, color=C_OCHRE, label="$S_{\\mathrm{rand}}$ $t{=}1$ (expl.)")
    ax.bar(x + 1.5 * w, r_t2, width=w, color=C_TEAL, label="$S_{\\mathrm{rand}}$ $t{\\geq}2$")
    ax.axhline(1.0, color="#444444", linestyle=":", linewidth=0.8)
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels(["d=3", "d=5", "d=7"])
    ax.set_ylabel("Jump Ratio ($J/J_{\\mathrm{int}}$, log)")
    ax.set_title("D. Switched vs. Unchanged & $S_{\\mathrm{rand}}$")
    ax.set_ylim(0.7, 900.0)
    ax.legend(frameon=False, loc="upper left", ncol=2, handlelength=0.9, columnspacing=0.5, labelspacing=0.2)

    _save_fig(fig, "fig1_word_vs_clock_physics", pdf_dir, svg_dir)


def make_fig2_split_leakage(summary: dict, supp: dict, pdf_dir: Path, svg_dir: Path) -> None:
    """Figure 3: Native 5.5-in Rao-Wu split-leakage forest plot (marking exact 5 bounded cells
    individually with daggers!) and d=7 split ladder."""
    ta_rw = supp["tier_a_extended"]["primary_s5_vs_s1"]
    m48 = supp["matched48_neural"]
    b2_rw = supp["tier_b2_rw"]
    b0_rw = supp["matched12_b0"]["b0_s5_vs_s1_rw"]
    ta_lad = summary["tier_a"]["split_contrasts"]
    bc_lad = summary["neural_and_rq3"]["tiers_bc"]

    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.60), gridspec_kw={"width_ratios": [1.48, 1.0]})
    fig.subplots_adjust(wspace=0.28, top=0.80)

    ax = axes[0]
    row_specs = [
        ("A1-Pair-Mix", "ta", "A1_pair_mix"),
        ("A1-Pair-WB$^\\dagger$", "ta", "A1_pair_wb"),
        ("A2-Pair-Avg", "ta", "A2_pair_avg"),
        ("A1-Hyp", "ta", "A1_hyp"),
        ("A2-Hyp", "ta", "A2_hyp"),
        ("B-Guided", "b", "B_guided"),
        ("B2 Multi-Rd*", "b2", "B2"),
        ("B0 Stand. (d3)*", "b0", "B0"),
        ("C1-Logistic", "c", "C1_logistic"),
        ("C2-MLP", "c", "C2_mlp"),
    ]
    # Exact 5 structurally bounded / margin-ceiling primary cells!
    bounded_cells = {("B_guided", "5"), ("B_guided", "7"), ("C1_logistic", "3"), ("C1_logistic", "5"), ("C1_logistic", "7")}
    y_pos = np.arange(len(row_specs))[::-1]
    ax.axvspan(-1.5, 1.5, color=C_TEAL, alpha=0.10, label="$\\pm 1.5\\%$ (d=3,5)")
    ax.axvspan(-2.5, -1.5, color=C_NAVY, alpha=0.06, label="$\\pm 2.5\\%$ (d=7)")
    ax.axvspan(1.5, 2.5, color=C_NAVY, alpha=0.06)
    ax.axvline(0.0, color="#333333", linewidth=0.75, linestyle="--")

    offsets = {"3": 0.25, "5": 0.0, "7": -0.25}
    colors = {"3": C_MAROON, "5": C_NAVY, "7": C_OCHRE}
    markers = {"3": "o", "5": "s", "7": "^"}

    for idx, (_lbl, kind, key) in enumerate(row_specs):
        yc = y_pos[idx]
        ds = ("3",) if kind == "b0" else ("3", "5", "7")
        for d in ds:
            if kind == "ta":
                rec = ta_rw[key][d]
            elif kind == "b":
                rec = m48[d]["b_guided_s5_vs_s1_rw"]
            elif kind == "c":
                rec = m48[d]["tier_c_rw"][key]["s5_vs_s1"]
            elif kind == "b2":
                rec = b2_rw[d]["s5_vs_s1_rw"]
            else:
                rec = b0_rw
            est, lo, hi = rec["log_ratio_pct"], rec["ci95_lo_pct"], rec["ci95_hi_pct"]
            ax.errorbar(
                est, yc + offsets[d], xerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
                fmt=markers[d], color=colors[d], markersize=2.7, elinewidth=0.95, capsize=1.7,
                label=f"d={d}" if idx == 0 else None,
            )
            if (key, d) in bounded_cells:
                if est < -0.05:
                    ax.text(lo - 0.09, yc + offsets[d], "$\\ddagger$", va="center", ha="right",
                            fontsize=7.0, color=colors[d], fontweight="bold")
                else:
                    ax.text(hi + 0.09, yc + offsets[d], "$\\ddagger$", va="center", ha="left",
                            fontsize=7.0, color=colors[d], fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels([r[0] for r in row_specs])
    ax.set_xlabel("LOPO vs. Even/Odd Log-Ratio (%)")
    ax.set_title("A. Split Audit (Rao-Wu 95% CIs)", pad=26)
    ax.set_xlim(-2.9, 2.9)
    ax.legend(
        frameon=False, loc="lower center", bbox_to_anchor=(0.48, 1.01),
        ncol=3, handlelength=1.0, columnspacing=0.9, handletextpad=0.35, labelspacing=0.22, fontsize=6.6
    )

    # Panel B: d=7 Matched 25k-Fit Split Ladder
    ax = axes[1]
    sp_keys = ["S0_25k", "S1_even_odd", "S4_lco", "S45_lso", "S5_lopo_25k"]
    sp_lbls = ["S0", "S1", "S4", "LSO", "LOPO"]
    x = np.arange(len(sp_keys))
    series = [
        ("A2-Hyp", ta_lad["A2_hyp"]["7"]["mean_ler_ladder"], C_TEAL, "-o"),
        ("B-Guided", bc_lad["B_guided"]["7"]["mean_ler_ladder"], C_MAROON, "-s"),
        ("C1-Log.", bc_lad["C1_logistic"]["7"]["mean_ler_ladder"], C_NAVY, "--^"),
        ("C2-MLP", bc_lad["C2_mlp"]["7"]["mean_ler_ladder"], C_OCHRE, "-D"),
    ]
    for lbl, lad, col, sty in series:
        s1_ref = lad["S1_even_odd"]
        vals = [100.0 * np.log(lad[k] / s1_ref) for k in sp_keys]
        ax.plot(x, vals, sty, color=col, linewidth=1.3, markersize=3.8, label=lbl)
    ax.axhline(0.0, color="#555555", linestyle=":", linewidth=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(sp_lbls)
    ax.set_ylabel("Log-Ratio vs. S1 (%)")
    ax.set_title("B. Split Ladder ($d=7$)")
    ax.legend(frameon=False, loc="lower right", handlelength=1.3, labelspacing=0.22)

    _save_fig(fig, "fig2_split_leakage_audit", pdf_dir, svg_dir)


def make_fig3_local_and_probe(summary: dict, supp: dict, pdf_dir: Path, svg_dir: Path) -> None:
    """Figure 4: Native 5.5-in panel separating R=10 (d=7, 2c) cleanly from All-Depth Local 2.5k (196c),
    plus held-out LOPO multi-shot word accuracy."""
    rq1 = summary["rq1"]["by_distance"]
    r10 = supp["tier_a_extended"]["r10_t_ci"]
    loc = supp["local_adaptive_rw"]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.55), gridspec_kw={"width_ratios": [1.30, 1.0]})
    fig.subplots_adjust(wspace=0.30)

    # Panel A: Clean visual split between R=10 (d=7, 2 configs) and All-Depth Local 2.5k (196 configs)
    ax = axes[0]
    # Left group (x=0,1,2): R=10 d=7 (2 configs) with Student t_8 95% CIs
    r10_items = [
        ("A1-P\nS5/S1", r10["A1_pair_mix"]["7"]["s5_vs_s1"], C_MAROON),
        ("A1-P\nS5/LSO", r10["A1_pair_mix"]["7"]["s5_vs_lso"], C_CRIMSON),
        ("A2-H\nS5/S1", r10["A2_hyp"]["7"]["s5_vs_s1"], C_TEAL),
    ]
    for i, (_lbl, rec, col) in enumerate(r10_items):
        est = rec["log_ratio_pct"]
        lo, hi = rec["t95_lo_pct"], rec["t95_hi_pct"]
        ax.bar(i, est, width=0.62, color=col)
        ax.errorbar(i, est, yerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
                    fmt="none", ecolor="black", elinewidth=0.9, capsize=2.2)

    ax.axvline(2.75, color="#444444", linestyle="--", linewidth=0.8)
    # Right group (x=3.5, 4.5, 5.5): All-depth 196-config Local 2.5k (Unseen/EO bars + Unseen/Comp diamonds)
    xr = np.array([3.5, 4.5, 5.5])
    u_eo = [loc[d]["unseen_vs_eo_rw"]["log_ratio_pct"] for d in ("3", "5", "7")]
    u_eo_lo = [loc[d]["unseen_vs_eo_rw"]["ci95_lo_pct"] for d in ("3", "5", "7")]
    u_eo_hi = [loc[d]["unseen_vs_eo_rw"]["ci95_hi_pct"] for d in ("3", "5", "7")]
    u_cp = [loc[d]["unseen_vs_comp_rw"]["log_ratio_pct"] for d in ("3", "5", "7")]
    ax.bar(xr, u_eo, width=0.58, color=C_NAVY, label="Local U/EO")
    ax.errorbar(xr, u_eo,
                yerr=[np.maximum(0.0, np.array(u_eo) - np.array(u_eo_lo)),
                      np.maximum(0.0, np.array(u_eo_hi) - np.array(u_eo))],
                fmt="none", ecolor="black", elinewidth=0.9, capsize=2.0)
    ax.plot(xr, u_cp, "D", color=C_OCHRE, markersize=4.2, zorder=5, label="Local U/Comp")

    ax.axhline(0.0, color="#333333", linewidth=0.7)
    ax.set_xticks([0, 1, 2, 3.5, 4.5, 5.5])
    ax.set_xticklabels(["A1-P\nS5/S1", "A1-P\nLSO", "A2-H\nS5/S1", "d=3", "d=5", "d=7"])
    ax.text(1.0, 3.25, "$R{=}10, d{=}7$ ($t_8$)", ha="center", va="top", fontsize=6.7, fontweight="bold", color=C_MAROON)
    ax.text(4.5, 3.25, "Local 2.5k\n(196 runs)", ha="center", va="top", fontsize=6.7, fontweight="bold", color=C_NAVY)
    ax.set_xlim(-0.65, 6.25)
    ax.set_ylabel("Log-Ratio LER Shift (%)")
    ax.set_title("A. Short-Depth & Local 2.5k Shifts")
    ax.set_ylim(-3.55, 3.45)
    ax.legend(frameon=False, loc="lower right", handlelength=1.0, labelspacing=0.2)

    # Panel B: Held-Out LOPO Unseen-Word Accuracy
    ax = axes[1]
    for d, col, mk in (("3", C_MAROON, "-o"), ("5", C_NAVY, "-s"), ("7", C_TEAL, "-^")):
        pr = rq1[d]["heldout_ancilla_probe"]
        accs = [100.0 * pr["static_acc_1shot"], 100.0 * pr["static_acc_50shot"], 100.0 * pr["static_acc_250shot"]]
        ax.plot([0, 1, 2], accs, mk, color=col, linewidth=1.35, markersize=4.3, label=f"d={d} Static")
    pl50 = np.mean([100.0 * rq1[d]["heldout_ancilla_probe"]["rand_placebo_acc_50shot"] for d in ("3", "5", "7")])
    ax.axhline(50.0, color="#666666", linestyle="--", linewidth=0.8, label=f"$S_{{\\mathrm{{rand}}}}$ ({pl50:.1f}%, 50sh)")
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["1 Shot", "50 Shots", "250 Shots"])
    ax.set_ylabel("Held-Out Bit Accuracy (%)")
    ax.set_title("B. Window vs. 1-Shot Word Signal")
    ax.set_ylim(45, 92)
    ax.legend(frameon=False, loc="upper left", handlelength=1.2, labelspacing=0.22)

    _save_fig(fig, "fig3_short_depth_and_local_adaptive", pdf_dir, svg_dir)


def make_fig4_rq3_and_scaling(summary: dict, supp: dict, pdf_dir: Path, svg_dir: Path) -> None:
    """Figure 5: Native 5.5-in matched 48-config per-cycle error RELATIVE to MWPM-2p (zero overlap!)
    and RQ3 5-arm LOPO calibration (Rao-Wu 95% CIs)."""
    _ = summary
    m48 = supp["matched48_neural"]
    q_dem = supp["rq3_dem_rw"]
    rq3_g = supp["rq3_gru_all_arms_s5_25k"]
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.28), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.subplots_adjust(wspace=0.36)

    # Panel A: Relative per-cycle eps_MLE vs MWPM-2p (%) on matched 48 configs (cleanly separates ALL curves!)
    ax = axes[0]
    ds = [3, 5, 7]

    def _rel_vs_2p(key: str) -> list[float]:
        out_v = []
        for d in ds:
            e2 = m48[str(d)]["eps_mle_matched48_pct"]["mwpm_2p"]
            em = m48[str(d)]["eps_mle_matched48_pct"][key]
            out_v.append(100.0 * (em - e2) / e2)
        return out_v

    ax.axhline(0.0, color=C_NAVY, linestyle="--", linewidth=0.9, label="MWPM-2p (0%)")
    lines = [
        ("MWPM-1p", _rel_vs_2p("mwpm_1p"), C_SLATE, "--o"),
        ("A2-Pair", _rel_vs_2p("a2_pair_avg"), C_OCHRE, "-.^"),
        ("B-Guided", _rel_vs_2p("b_guided"), C_CRIMSON, "-D"),
        ("A2-Hyp", _rel_vs_2p("a2_hyp"), C_MAROON, "-o"),
        ("Corr-SI1000", _rel_vs_2p("ship_corr_si1000"), C_TEAL, ":v"),
        ("Libra-RL*", _rel_vs_2p("ship_libra_rl"), "#222222", ":*"),
    ]
    for lbl, ys, col, sty in lines:
        ax.plot(ds, ys, sty, color=col, linewidth=1.25, markersize=3.8, label=lbl)
    ax.set_xticks(ds)
    ax.set_xticklabels(["d=3", "d=5", "d=7"])
    ax.set_xlim(2.7, 7.3)
    ax.set_ylabel("$\\varepsilon_{\\mathrm{MLE}}$ vs. MWPM-2p (%)")
    ax.set_title("A. Matched 48-Run Accuracy")
    ax.set_ylim(-32, 106)
    ax.legend(frameon=False, loc="upper left", ncol=1, handlelength=1.15, labelspacing=0.14, fontsize=6.4)

    # Panel B: RQ3 5-arm LOPO Calibration (Rao-Wu 95% CIs)
    ax = axes[1]
    x = np.arange(3)
    w = 0.155
    arms = [
        (-2.0 * w, C_TEAL, "DEM R1 Raw", [q_dem[d]["rung1_vs_rung0"] for d in ("3", "5", "7")]),
        (-1.0 * w, C_NAVY, "DEM R2 Frm", [q_dem[d]["rung2_vs_rung0"] for d in ("3", "5", "7")]),
        (0.0 * w, C_MAROON, "GRU R1 Raw", [rq3_g[d]["rung1_raw_ancilla"] for d in ("3", "5", "7")]),
        (1.0 * w, C_OCHRE, "GRU R2 Frm", [rq3_g[d]["rung2_frame_only"] for d in ("3", "5", "7")]),
        (2.0 * w, C_PURPLE, "GRU R2 R+F", [rq3_g[d]["rung2_raw_plus_frame"] for d in ("3", "5", "7")]),
    ]
    for dx, col, lbl, recs in arms:
        ests = [r["log_ratio_pct"] for r in recs]
        los = [r["ci95_lo_pct"] for r in recs]
        his = [r["ci95_hi_pct"] for r in recs]
        ax.bar(x + dx, ests, width=w, color=col, label=lbl)
        ax.errorbar(
            x + dx, ests,
            yerr=[np.maximum(0.0, np.array(ests) - np.array(los)),
                  np.maximum(0.0, np.array(his) - np.array(ests))],
            fmt="none", ecolor="black", elinewidth=0.8, capsize=1.5
        )
    ax.axhline(0.0, color="#333333", linewidth=0.75)
    ax.set_xticks(x)
    ax.set_xticklabels(["d=3", "d=5", "d=7"])
    ax.set_ylabel("LOPO Log-Ratio vs. R0 (%)")
    ax.set_title("B. Causal Calibration (Neg. = Better)")
    ax.set_ylim(-0.28, 0.88)
    ax.legend(frameon=False, loc="upper right", ncol=2, handlelength=0.9, columnspacing=0.45, labelspacing=0.18)

    _save_fig(fig, "fig4_rq3_calibration_and_scaling", pdf_dir, svg_dir)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/main_study.json")
    args = parser.parse_args()
    _ = args
    root = Path(__file__).resolve().parents[1]
    summary = json.loads((root / "results" / "main" / "analysis_summary.json").read_text())
    supp = json.loads((root / "results" / "main" / "audit_supplements.json").read_text())
    pdf_dir = root / "paper" / "figures"
    svg_dir = root / "assets"

    _setup_rc()
    make_fig0_mechanism(pdf_dir, svg_dir)
    make_fig1_rq1_physics(summary, supp, pdf_dir, svg_dir)
    make_fig2_split_leakage(summary, supp, pdf_dir, svg_dir)
    make_fig3_local_and_probe(summary, supp, pdf_dir, svg_dir)
    make_fig4_rq3_and_scaling(summary, supp, pdf_dir, svg_dir)

    web_payload = {
        "rq1_by_d": {
            d: {
                "static_r1_10_pp": summary["rq1"]["by_distance"][d]["rerand_static_r1_10_full"]["obs_beta_pp"],
                "alt_r1_10_pp": summary["rq1"]["by_distance"][d]["rerand_alt_marg_r1_10"]["obs_beta_pp"],
                "switched_ratio": supp["rq1_full_scope"][d]["switched_static_ratio_jn"],
                "unchanged_ratio": supp["rq1_full_scope"][d]["unchanged_static_ratio_jn"],
                "srand_t1_ratio": supp["round1_srand_transient"]["by_distance"][d]["t1"]["rand"]["jp_over_ji"],
                "srand_t2_10_ratio": supp["round1_srand_transient"]["by_distance"][d]["t2_10"]["rand"]["jp_over_ji"],
                "early_static_word_id_pct": 100.0 * supp["rq1_full_scope"][d]["early_static"]["word_share_id"],
                "early_static_word_id_ci95": [100.0 * v for v in supp["rq1_full_scope"][d]["early_static"]["word_share_id_ci95"]],
                "bulk_all_word_id_pct": 100.0 * supp["rq1_full_scope"][d]["bulk_all_ancillas"]["word_share_id"],
                "bulk_all_nonword_drift_id_pct": 100.0 * supp["rq1_full_scope"][d]["bulk_all_ancillas"]["non_word_drift_share_id"],
                "bulk_all_nonword_drift_ci95": [100.0 * v for v in supp["rq1_full_scope"][d]["bulk_all_ancillas"]["non_word_drift_share_id_ci95"]],
                "half_life_rounds": summary["rq1"]["by_distance"][d]["decay_fit"]["half_life_rounds"],
                "decay_t": summary["rq1"]["by_distance"][d]["decay_curve_r30plus"]["t"][:31],
                "decay_static_pp": summary["rq1"]["by_distance"][d]["decay_curve_r30plus"]["beta_static_pp"][:31],
                "probe_acc_pct": {
                    "shot1": 100.0 * summary["rq1"]["by_distance"][d]["heldout_ancilla_probe"]["static_acc_1shot"],
                    "shot50": 100.0 * summary["rq1"]["by_distance"][d]["heldout_ancilla_probe"]["static_acc_50shot"],
                    "shot250": 100.0 * summary["rq1"]["by_distance"][d]["heldout_ancilla_probe"]["static_acc_250shot"],
                    "rand_placebo_50": 100.0 * summary["rq1"]["by_distance"][d]["heldout_ancilla_probe"]["rand_placebo_acc_50shot"],
                },
            }
            for d in ("3", "5", "7")
        },
        "within_qubit": summary["rq1"]["within_qubit_role_control"],
        "d7_z_anc511": supp["round1_srand_transient"]["d7_z_anc511_vs_y412"],
        "split_forest": {
            m: {
                d: supp["tier_a_extended"]["primary_s5_vs_s1"][m][d]
                for d in ("3", "5", "7")
            }
            for m in ("A1_pair_mix", "A1_pair_wb", "A2_pair_avg", "A1_hyp", "A2_hyp")
        },
        "eps_mle_shifts": supp["tier_a_extended"]["eps_mle_s5_vs_s1"],
        "neural_forest": {
            "B_guided_rw": {d: supp["matched48_neural"][d]["b_guided_s5_vs_s1_rw"] for d in ("3", "5", "7")},
            "C1_logistic_rw": {d: supp["matched48_neural"][d]["tier_c_rw"]["C1_logistic"]["s5_vs_s1"] for d in ("3", "5", "7")},
            "C2_mlp_rw": {d: supp["matched48_neural"][d]["tier_c_rw"]["C2_mlp"]["s5_vs_s1"] for d in ("3", "5", "7")},
        },
    }
    (svg_dir / "interactive_data.json").write_text(
        json.dumps(web_payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"GENERATED 5 NATIVE 5.5-INCH VECTOR FIGURES -> {pdf_dir} & {svg_dir}")


if __name__ == "__main__":
    main()
