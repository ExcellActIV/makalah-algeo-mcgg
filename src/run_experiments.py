"""
run_experiments.py - Execute all Magic Chess: Go Go Markov Chain & Matrix
Diagonalization experiments, Monte Carlo validations (100,000 trials),
computational speedup benchmarks, and render all 300-DPI IEEE figures &
code cards for the IF2123 paper.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image, ImageOps

from mcgg_markov import (
    HERO_POOL,
    LIVE_LV9_SNAPSHOT,
    REFRESH_COST,
    SHOP_ODDS,
    TARGET_3STAR,
    build_transition_matrix,
    cdf_curve_diagonalized,
    diagonalize_upper_triangular,
    expected_refreshes_and_gold,
    is_target_reachable,
    matrix_power_diag,
    monte_carlo_simulate,
)

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
UPLOAD_DIR = Path(
    r"C:\Users\Excell\.gemini\antigravity\brain\04ac2040-bc25-4302-a5de-8601f234742e\.user_uploaded"
)

SIG_SRC = UPLOAD_DIR / "media_1797867746732_ebf90c0c.png"
SHOT_LV8 = UPLOAD_DIR / "media_1797868983794_092afcd8.jpg"
SHOT_LV9 = UPLOAD_DIR / "media_1797869132249_f2569c71.jpg"
SHOT_LIB4 = UPLOAD_DIR / "media_1797869295746_0b4846ef.jpg"
SHOT_LIB5 = UPLOAD_DIR / "media_1797869304383_8ef37f8a.jpg"


def configure_ieee_matplotlib():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 9,
        "axes.labelsize": 9,
        "axes.titlesize": 9.5,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 7.8,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.linewidth": 0.7,
    })


def prepare_clean_signature() -> Path:
    """Tightly trim blank/transparent margins from the user's digitized signature."""
    img = Image.open(SIG_SRC).convert("RGBA")
    bg = Image.new("RGB", img.size, (255, 255, 255))
    bg.paste(img, mask=img.split()[3])
    gray = bg.convert("L")
    inv = ImageOps.invert(gray)
    mask = inv.point(lambda p: 255 if p > 25 else 0)
    bbox = mask.getbbox()
    if bbox:
        pad = 16
        x0 = max(0, bbox[0] - pad)
        y0 = max(0, bbox[1] - pad)
        x1 = min(bg.width, bbox[2] + pad)
        y1 = min(bg.height, bbox[3] + pad)
        bg = bg.crop((x0, y0, x1, y1))
    out = FIG_DIR / "signature_clean.png"
    bg.save(out)
    return out


def make_fig1_mcgg_evidence() -> Path:
    """2x2 composite of the author's real live-match MCGG screenshots."""
    configure_ieee_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.15), constrained_layout=True)
    panels = [
        (axes[0, 0], SHOT_LV8,  "(a) Lv. 8 Shop (5 Slots, 2 Gold Refresh, Pool Counts)"),
        (axes[0, 1], SHOT_LV9,  "(b) Lv. 9–10 Shop Probability Breakdown"),
        (axes[1, 0], SHOT_LIB4, "(c) Live Hero Library: 4-Gold Tier (141/168 Left)"),
        (axes[1, 1], SHOT_LIB5, "(d) Live Hero Library: 5-Gold Tier (73/81 Left)"),
    ]
    for ax, path, title in panels:
        im = Image.open(path).convert("RGB")
        # Crop Hero Library bottom filter bar slightly so portrait pool numbers stay crisp
        if "Library" in title:
            w, h = im.size
            im = im.crop((0, 0, w, int(h * 0.72)))
        ax.imshow(im)
        ax.set_title(title, fontsize=8.5, pad=3)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_linewidth(0.5)
            sp.set_edgecolor("#444444")

    out = FIG_DIR / "fig1_mcgg_evidence.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def make_fig3_code_cards() -> Path:
    """
    Render sleek dark macOS-style syntax-highlighted code snippet cards
    (inspired by Josh Reinhart's IF2123 paper) showing our two core linear
    algebra implementations side-by-side.
    """
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), dpi=300)
    fig.patch.set_facecolor("white")
    plt.subplots_adjust(wspace=0.05, left=0.01, right=0.99, top=0.90, bottom=0.02)

    card_left = [
        ("def ", "#c792ea", "diagonalize_upper_triangular", "#82aaff", "(P):", "#d6deeb"),
        ("    n = P.shape[0]", "#d6deeb"),
        ("    lam = np.diag(P).copy()", "#d6deeb"),
        ("    V = np.eye(n, dtype=np.float64)", "#d6deeb"),
        ("    for ", "#c792ea", "k ", "#d6deeb", "in ", "#c792ea", "range(1, n):", "#d6deeb"),
        ("        for ", "#c792ea", "m ", "#d6deeb", "in ", "#c792ea", "range(k - 1, -1, -1):", "#d6deeb"),
        ("            rhs = np.dot(P[m, m+1:k+1], V[m+1:k+1, k])", "#addb67"),
        ("            V[m, k] = rhs / (lam[k] - P[m, m])", "#ecc48d"),
        ("    V_inv = np.eye(n, dtype=np.float64)", "#d6deeb"),
        ("    for ", "#c792ea", "k ", "#d6deeb", "in ", "#c792ea", "range(1, n):", "#d6deeb"),
        ("        for ", "#c792ea", "m ", "#d6deeb", "in ", "#c792ea", "range(k - 1, -1, -1):", "#d6deeb"),
        ("            s = np.dot(V[m, m+1:k+1], V_inv[m+1:k+1, k])", "#addb67"),
        ("            V_inv[m, k] = -s", "#ecc48d"),
        ("    return ", "#c792ea", "V, lam, V_inv", "#d6deeb"),
    ]

    card_right = [
        ("def ", "#c792ea", "fundamental_expected_gold", "#82aaff", "(P, cost, i0):", "#d6deeb"),
        ("    T = P.shape[0] - 1  # target = 9 copies", "#637777"),
        ("    A = np.eye(T) - P[:T, :T]  # (I - Q)", "#d6deeb"),
        ("    N = np.zeros((T, T), dtype=np.float64)", "#d6deeb"),
        ("    for ", "#c792ea", "c ", "#d6deeb", "in ", "#c792ea", "range(T):", "#d6deeb"),
        ("        N[c, c] = 1.0 / A[c, c]", "#ecc48d"),
        ("        for ", "#c792ea", "r ", "#d6deeb", "in ", "#c792ea", "range(c - 1, -1, -1):", "#d6deeb"),
        ("            s = np.dot(A[r, r+1:c+1], N[r+1:c+1, c])", "#addb67"),
        ("            N[r, c] = -s / A[r, r]", "#ecc48d"),
        ("    t = N @ np.ones(T)  # E[refreshes]", "#d6deeb"),
        ("    v = (2*N - np.eye(T)) @ t - t**2", "#d6deeb"),
        ("    exp_gold = 2.0 * t[i0] + cost * (T - i0)", "#80cbc4"),
        ("    return ", "#c792ea", "t[i0], np.sqrt(v[i0]), exp_gold", "#d6deeb"),
    ]

    titles = [
        "(a) Analytical Upper-Triangular Diagonalization",
        "(b) Fundamental Matrix Expected Refresh & Gold Solver",
    ]

    for ax, lines, title in zip(axes, [card_left, card_right], titles):
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")
        ax.set_title(title, fontfamily="serif", fontsize=8.8, pad=4, color="#111111")
        # Outer dark editor card
        box = patches.FancyBboxPatch(
            (1, 2), 98, 95, boxstyle="round,pad=0.6,rounding_size=3.0",
            facecolor="#131c2e", edgecolor="#304469", linewidth=1.0
        )
        ax.add_patch(box)
        # Window traffic lights
        for idx, col in enumerate(["#ff5f56", "#ffbd2e", "#27c93f"]):
            ax.add_patch(patches.Circle((5.5 + idx * 3.4, 92.2), 1.15, facecolor=col))
        ax.plot([1.5, 98.5], [87.8, 87.8], color="#263654", linewidth=0.7)

        y = 82.0
        dy = 5.65
        for ln_no, segs in enumerate(lines, start=1):
            ax.text(
                4.2, y, f"{ln_no:2d}", color="#526585", fontsize=6.4,
                fontfamily="DejaVu Sans Mono", va="center", ha="right"
            )
            x = 6.2
            # Render tuples of (text, color)
            for k in range(0, len(segs), 2):
                txt, col = segs[k], segs[k + 1]
                ax.text(
                    x, y, txt, color=col, fontsize=6.2,
                    fontfamily="DejaVu Sans Mono", va="center", ha="left"
                )
                x += len(txt) * 1.56
            y -= dy

    out = FIG_DIR / "fig3_code_cards.png"
    fig.savefig(out, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out


def run_all_experiments() -> dict:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    prepare_clean_signature()
    make_fig1_mcgg_evidence()
    make_fig3_code_cards()

    # ------------------------------------------------------------------
    # Experiment 1: Full (Level x Cost) Matrix for Uncontested 3-Star
    # ------------------------------------------------------------------
    exp1_grid: dict[str, dict[str, dict]] = {}
    for cost in range(1, 6):
        exp1_grid[str(cost)] = {}
        for lvl in range(3, 11):
            st = expected_refreshes_and_gold(level=lvl, cost=cost, owned=0, contested=0, other_taken=0)
            exp1_grid[str(cost)][str(lvl)] = {
                "tier_prob": SHOP_ODDS[lvl][cost - 1],
                "reachable": st["reachable"],
                "expected_refreshes": None if not st["reachable"] else round(st["expected_refreshes"], 4),
                "std_refreshes": None if not st["reachable"] else round(st["std_refreshes"], 4),
                "expected_gold": None if not st["reachable"] else round(st["expected_gold"], 4),
                "median_refreshes": st["median_refreshes"],
                "p80_refreshes": st["p80_refreshes"],
                "p90_refreshes": st["p90_refreshes"],
                "cond_V": None if not st["reachable"] else st["cond_V"],
            }

    # ------------------------------------------------------------------
    # Experiment 2: Live Lv. 9 Hero Library Snapshot Case Studies
    # (Directly using the user's 5 Hero Library screenshots!)
    # ------------------------------------------------------------------
    # Total taken per tier in the live Lv. 9 match:
    # 1G: 40/200, 2G: 37/231, 3G: 51/216, 4G: 27/168, 5G: 8/81
    live_cases = [
        {"name": "3-Gold Uncontested (18/18, Lv. 7 fresh)",     "level": 7, "cost": 3, "owned": 0, "contested": 0, "other_taken": 0},
        {"name": "3-Gold Uncontested (18/18, Lv. 9 live b=51)", "level": 9, "cost": 3, "owned": 0, "contested": 0, "other_taken": 51},
        {"name": "3-Gold Mildly Contested (14/18, Lv. 9 b=47)", "level": 9, "cost": 3, "owned": 0, "contested": 4, "other_taken": 47},
        {"name": "3-Gold Heavily Contested (6/18, Lv. 9 b=39)", "level": 9, "cost": 3, "owned": 0, "contested": 12, "other_taken": 39},
        {"name": "4-Gold Fresh Uncontested (14/14, Lv. 9 b=0)", "level": 9, "cost": 4, "owned": 0, "contested": 0, "other_taken": 0},
        {"name": "4-Gold Live Uncontested (14/14, Lv. 9 b=27)", "level": 9, "cost": 4, "owned": 0, "contested": 0, "other_taken": 27},
        {"name": "4-Gold Live Contested (12/14, Lv. 9 b=25)",   "level": 9, "cost": 4, "owned": 0, "contested": 2, "other_taken": 25},
        {"name": "4-Gold Live Shop (9/14, Lv. 8 b=22)",         "level": 8, "cost": 4, "owned": 0, "contested": 5, "other_taken": 22},
        {"name": "4-Gold Live Blocked (6/14, Lv. 9 b=19)",      "level": 9, "cost": 4, "owned": 0, "contested": 8, "other_taken": 19},
        {"name": "4-Gold Roll-Down Owned 5 (12/14, Lv. 9 b=25)","level": 9, "cost": 4, "owned": 5, "contested": 2, "other_taken": 25},
        {"name": "5-Gold Live Uncontested (9/9, Lv. 9 b=8)",    "level": 9, "cost": 5, "owned": 0, "contested": 0, "other_taken": 8},
        {"name": "5-Gold Live Uncontested (9/9, Lv. 10 b=8)",   "level": 10, "cost": 5, "owned": 0, "contested": 0, "other_taken": 8},
        {"name": "5-Gold Live 1-Contested (8/9, Lv. 10 b=7)",   "level": 10, "cost": 5, "owned": 0, "contested": 1, "other_taken": 7},
    ]
    exp2_cases = []
    for cs in live_cases:
        st = expected_refreshes_and_gold(
            level=cs["level"], cost=cs["cost"], owned=cs["owned"],
            contested=cs["contested"], other_taken=cs["other_taken"]
        )
        rec = dict(cs)
        rec.update({
            "reachable": st["reachable"],
            "expected_refreshes": None if not st["reachable"] else round(st["expected_refreshes"], 2),
            "std_refreshes": None if not st["reachable"] else round(st["std_refreshes"], 2),
            "expected_gold": None if not st["reachable"] else round(st["expected_gold"], 2),
            "median_refreshes": st["median_refreshes"],
            "p80_refreshes": st["p80_refreshes"],
            "p90_refreshes": st["p90_refreshes"],
        })
        exp2_cases.append(rec)

    # ------------------------------------------------------------------
    # Experiment 3: 100,000-Trial Monte Carlo Validation of Diagonalization
    # ------------------------------------------------------------------
    mc_configs = [
        {"label": "Lv. 4, 1-Gold (Uncontested)",  "level": 4,  "cost": 1, "owned": 0, "contested": 0, "other_taken": 0},
        {"label": "Lv. 7, 3-Gold (Uncontested)",  "level": 7,  "cost": 3, "owned": 0, "contested": 0, "other_taken": 0},
        {"label": "Lv. 8, 4-Gold (Uncontested)",  "level": 8,  "cost": 4, "owned": 0, "contested": 0, "other_taken": 0},
        {"label": "Lv. 9, 4-Gold (Live 12/14)",   "level": 9,  "cost": 4, "owned": 0, "contested": 2, "other_taken": 25},
        {"label": "Lv. 10, 4-Gold (Uncontested)", "level": 10, "cost": 4, "owned": 0, "contested": 0, "other_taken": 0},
        {"label": "Lv. 10, 5-Gold (Live 9/9)",    "level": 10, "cost": 5, "owned": 0, "contested": 0, "other_taken": 8},
    ]
    exp3_mc = []
    mc_curves_for_plot = {}
    for idx, cfg in enumerate(mc_configs):
        st = expected_refreshes_and_gold(
            level=cfg["level"], cost=cfg["cost"], owned=cfg["owned"],
            contested=cfg["contested"], other_taken=cfg["other_taken"]
        )
        mc = monte_carlo_simulate(
            level=cfg["level"], cost=cfg["cost"], owned=cfg["owned"],
            contested=cfg["contested"], other_taken=cfg["other_taken"],
            trials=100000, seed=2026 + idx
        )
        max_n = int(st["p90_refreshes"] * 1.4) + 10
        ns, cdf_diag = cdf_curve_diagonalized(
            level=cfg["level"], cost=cfg["cost"], max_refreshes=max_n,
            owned=cfg["owned"], contested=cfg["contested"], other_taken=cfg["other_taken"]
        )
        # Empirical CDF from 100,000 Monte Carlo trials
        counts = np.bincount(np.minimum(mc["refreshes"], max_n + 1), minlength=max_n + 2)
        cdf_mc = np.cumsum(counts[: max_n + 1]) / mc["trials"]
        ks_err = float(np.max(np.abs(cdf_diag - cdf_mc)))

        exp3_mc.append({
            "label": cfg["label"],
            "diag_mean": round(st["expected_refreshes"], 3),
            "mc_mean": round(mc["mean_refreshes"], 3),
            "abs_err_mean": round(abs(st["expected_refreshes"] - mc["mean_refreshes"]), 4),
            "rel_err_pct": round(100.0 * abs(st["expected_refreshes"] - mc["mean_refreshes"]) / st["expected_refreshes"], 3),
            "diag_std": round(st["std_refreshes"], 3),
            "mc_std": round(mc["std_refreshes"], 3),
            "max_cdf_diff": round(ks_err, 5),
            "cond_V": st["cond_V"],
        })
        mc_curves_for_plot[cfg["label"]] = (ns, cdf_diag, cdf_mc)

    # ------------------------------------------------------------------
    # Experiment 4: Eigenvalue Spectrum & Diagonalization Speedup Benchmark
    # ------------------------------------------------------------------
    P_ref = build_transition_matrix(level=9, cost=4, contested=2, other_taken=25)
    V_ref, lam_ref, Vinv_ref = diagonalize_upper_triangular(P_ref)
    rec_err_ref = float(np.max(np.abs((V_ref * lam_ref[np.newaxis, :]) @ Vinv_ref - P_ref)))

    # Benchmark: computing P^n for a sweep of N_eval = 200 refresh counts (n=1..200)
    # Naive repeated matmul vs. single diagonalization + spectral formula
    repeats = 400
    t0 = time.perf_counter()
    for _ in range(repeats):
        cur = np.eye(10)
        out_naive = np.empty(201)
        out_naive[0] = 0.0
        for n in range(1, 201):
            cur = cur @ P_ref
            out_naive[n] = cur[0, 9]
    t_naive_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    t0 = time.perf_counter()
    ns_bench = np.arange(0, 201, dtype=np.float64)
    for _ in range(repeats):
        V_b, lam_b, Vinv_b = diagonalize_upper_triangular(P_ref)
        coeffs_b = V_b[0, :] * Vinv_b[:, 9]
        out_diag = (lam_b[np.newaxis, :] ** ns_bench[:, np.newaxis]) @ coeffs_b
    t_diag_ms = (time.perf_counter() - t0) * 1000.0 / repeats

    # Single query at large n = 500: naive 500 matmuls vs binary exp vs diagonalization
    bench_single = []
    for n_big in (50, 200, 500, 1000):
        t0 = time.perf_counter()
        for _ in range(200):
            cur = np.eye(10)
            for _k in range(n_big):
                cur = cur @ P_ref
        ms_iter = (time.perf_counter() - t0) * 1000.0 / 200

        t0 = time.perf_counter()
        for _ in range(200):
            _ = matrix_power_diag(V_ref, lam_ref, Vinv_ref, n_big)
        ms_diag = (time.perf_counter() - t0) * 1000.0 / 200
        bench_single.append({
            "n": n_big,
            "naive_ms": round(ms_iter, 4),
            "diag_ms": round(ms_diag, 4),
            "speedup": round(ms_iter / max(ms_diag, 1e-9), 1),
        })

    # Spectral conditioning across all 5 tiers at their optimal rolling level
    tier_conditioning = []
    opt_levels = {1: 4, 2: 5, 3: 7, 4: 10, 5: 10}
    for cost in range(1, 6):
        lvl = opt_levels[cost]
        P_t = build_transition_matrix(lvl, cost)
        V_t, lam_t, Vinv_t = diagonalize_upper_triangular(P_t)
        err_t = float(np.max(np.abs((V_t * lam_t[np.newaxis, :]) @ Vinv_t - P_t)))
        min_gap = float(np.min(np.diff(lam_t)))
        tier_conditioning.append({
            "cost": cost,
            "level": lvl,
            "pool_per_hero": HERO_POOL[cost][1],
            "min_eig_gap": min_gap,
            "cond_V": float(np.linalg.cond(V_t)),
            "recon_err": err_t,
            "eigenvalues": lam_t.tolist(),
        })

    # ------------------------------------------------------------------
    # Plot Fig. 4: (a) 4-Gold CDF across Lv. 6-10 + MC markers;
    #              (b) Expected Total Gold across Lv. 3-10 by Cost Tier
    # ------------------------------------------------------------------
    configure_ieee_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.8), constrained_layout=True)

    # Panel (a)
    lvl_colors = {6: "#8c96c6", 7: "#38a5ff", 8: "#2ca25f", 9: "#8856a7", 10: "#d94801"}
    for lvl in (6, 7, 8, 9, 10):
        ns, cdf = cdf_curve_diagonalized(level=lvl, cost=4, max_refreshes=220, owned=0, contested=0, other_taken=0)
        ax1.plot(ns, cdf, color=lvl_colors[lvl], linewidth=1.5, label=f"Lv. {lvl} ({int(SHOP_ODDS[lvl][3]*100)}%)")
        if lvl in (8, 10):
            key = f"Lv. {lvl}, 4-Gold (Uncontested)"
            ns_mc, _, cdf_mc = mc_curves_for_plot[key]
            step = 18
            idx_m = np.arange(10, min(221, len(ns_mc)), step)
            ax1.scatter(
                ns_mc[idx_m], cdf_mc[idx_m], color=lvl_colors[lvl], s=14,
                marker="o", facecolors="none", linewidths=0.9,
                label=f"Lv. {lvl} MC (100k)" if lvl == 10 else None
            )
    ax1.axhline(0.5, color="#666666", linestyle=":", linewidth=0.8)
    ax1.set_title(r"(a) 4-Gold 3-Star CDF via $VD^nV^{-1}$ vs. Monte Carlo")
    ax1.set_xlabel("Shop Refreshes $n$ (2 Gold per Refresh)")
    ax1.set_ylabel("Cumulative 3-Star Probability")
    ax1.set_xlim(0, 220)
    ax1.set_ylim(0, 1.04)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, edgecolor="#cccccc", fontsize=6.9, ncol=1)

    # Panel (b): Expected Total Gold across Lv. 4..10 for Tiers 1..5
    tier_cols = {1: "#636363", 2: "#2ca25f", 3: "#2b8cbe", 4: "#8856a7", 5: "#e6550d"}
    tier_markers = {1: "s", 2: "^", 3: "o", 4: "D", 5: "P"}
    for cost in range(1, 6):
        lvls = [l for l in range(4, 11) if exp1_grid[str(cost)][str(l)]["reachable"] and SHOP_ODDS[l][cost - 1] >= 0.05]
        golds = [exp1_grid[str(cost)][str(l)]["expected_gold"] for l in lvls]
        ax2.plot(lvls, golds, color=tier_cols[cost], marker=tier_markers[cost], markersize=4.5,
                 linewidth=1.4, label=f"{cost}-Gold")
    ax2.set_title("(b) Expected Total Gold by Commander Level")
    ax2.set_xlabel("Commander Level")
    ax2.set_ylabel("Expected Total Gold (Refresh + Buy)")
    ax2.set_xticks(range(4, 11))
    ax2.set_ylim(0, 740)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="upper left", frameon=True, edgecolor="#cccccc", fontsize=7.2, ncol=2)

    fig.savefig(FIG_DIR / "fig4_cdf_and_levels.png", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Plot Fig. 5: (a) Contestation Explosion & Pool Thinning (Lv. 9, 4-Gold);
    #              (b) Eigenvalue Spacing & Conditioning across Pool Sizes
    # ------------------------------------------------------------------
    configure_ieee_matplotlib()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 2.75), constrained_layout=True)

    # Panel (a)
    cs_vals = [0, 1, 2, 3, 4, 5]
    g_fresh = [expected_refreshes_and_gold(9, 4, 0, c, 0)["expected_gold"] for c in cs_vals]
    g_live = [expected_refreshes_and_gold(9, 4, 0, c, 27 - c)["expected_gold"] for c in cs_vals]
    ax1.plot(cs_vals, g_fresh, marker="o", color="#2b8cbe", linestyle="--", linewidth=1.4, label="Fresh Pool (b = 0)")
    ax1.plot(cs_vals, g_live, marker="D", color="#8856a7", linestyle="-", linewidth=1.6, label="Live Lv. 9 Pool (27 taken)")
    ax1.axvspan(5.45, 8.3, color="#f05a65", alpha=0.14, label="Infeasible (c >= 6)")
    ax1.axvline(5.45, color="#c0392b", linestyle=":", linewidth=1.0)
    ax1.text(6.85, 560, "Blocked\n(e.g., 6/14\nat c = 8)", ha="center", va="center", fontsize=7.5, color="#9b1c1c")
    ax1.set_title("(a) Contestation & Pool-Thinning Impact (Lv. 9, 4-Gold)")
    ax1.set_xlabel("Enemy Contested Copies of Target Hero (c)")
    ax1.set_ylabel("Expected Total Gold")
    ax1.set_xticks(range(0, 9))
    ax1.set_xlim(-0.3, 8.3)
    ax1.set_ylim(180, 980)
    ax1.grid(True, linestyle=":", alpha=0.5)
    ax1.legend(loc="upper left", frameon=True, edgecolor="#cccccc", fontsize=7.2)

    # Panel (b): Eigenvalues of P across Cost Tiers (at optimal level) + log10(cond(V)) inset/twin
    states_k = np.arange(10)
    for tc in tier_conditioning:
        c = tc["cost"]
        ax2.plot(
            states_k, tc["eigenvalues"], marker=tier_markers[c], markersize=3.8,
            color=tier_cols[c], linewidth=1.3,
            label=f"{c}G (C={tc['pool_per_hero']}, log10 k={math.log10(tc['cond_V']):.1f})"
        )
    ax2.set_title(r"(b) Distinct Real Eigenvalue Spectrum of $P$")
    ax2.set_xlabel("State Index $k$ (Copies Owned)")
    ax2.set_ylabel(r"Eigenvalue ($\lambda_k = P_{k,k}$)")
    ax2.set_xticks(range(10))
    ax2.set_ylim(0.58, 1.03)
    ax2.grid(True, linestyle=":", alpha=0.5)
    ax2.legend(loc="lower right", frameon=True, edgecolor="#cccccc", fontsize=6.5, ncol=2)

    fig.savefig(FIG_DIR / "fig5_contestation_and_spectrum.png", bbox_inches="tight")
    plt.close(fig)

    # Save complete machine-verified results.json
    summary = {
        "exp1_grid": exp1_grid,
        "exp2_live_cases": exp2_cases,
        "exp3_mc_validation": exp3_mc,
        "exp4_ref_matrix_lv9_4g": {
            "eigenvalues": lam_ref.tolist(),
            "recon_err": rec_err_ref,
            "cond_V": float(np.linalg.cond(V_ref)),
            "sweep_200_naive_ms": round(t_naive_ms, 4),
            "sweep_200_diag_ms": round(t_diag_ms, 4),
            "sweep_200_speedup": round(t_naive_ms / max(t_diag_ms, 1e-9), 1),
            "single_n_bench": bench_single,
        },
        "exp4_tier_conditioning": tier_conditioning,
    }
    (ROOT / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Concise console summary
    print("=== EXP 1: EXPECTED TOTAL GOLD (UNCONTESTED, 0 -> 9 COPIES) ===")
    for cost in range(1, 6):
        row = [
            f"Lv{l}:{exp1_grid[str(cost)][str(l)]['expected_gold']:.1f}"
            if exp1_grid[str(cost)][str(l)]["reachable"] else f"Lv{l}:---"
            for l in range(3, 11)
        ]
        print(f"{cost}-Gold | " + " | ".join(row))

    print("\n=== EXP 2: LIVE LV.9 HERO LIBRARY CASE STUDIES ===")
    for r in exp2_cases:
        print(
            f"{r['name']:44s} | reach={str(r['reachable']):5s} | "
            f"E[R]={str(r['expected_refreshes']):>6s} | E[G]={str(r['expected_gold']):>6s} | "
            f"50%/80%/90%={r['median_refreshes']}/{r['p80_refreshes']}/{r['p90_refreshes']}"
        )

    print("\n=== EXP 3: DIAGONALIZATION vs. 100,000 MONTE CARLO TRIALS ===")
    for r in exp3_mc:
        print(
            f"{r['label']:30s} | Diag={r['diag_mean']:6.2f} MC={r['mc_mean']:6.2f} "
            f"(rel {r['rel_err_pct']:.2f}%) | MaxCDFdiff={r['max_cdf_diff']:.5f}"
        )

    print("\n=== EXP 4: BENCHMARK & CONDITIONING ===")
    print(f"200-step CDF sweep: naive={t_naive_ms:.4f} ms vs diag={t_diag_ms:.4f} ms (speedup={t_naive_ms/t_diag_ms:.1f}x)")
    for b in bench_single:
        print(f"Single P^{b['n']}: naive={b['naive_ms']:.4f} ms vs diag={b['diag_ms']:.4f} ms ({b['speedup']}x)")
    for tc in tier_conditioning:
        print(f"{tc['cost']}G @ Lv{tc['level']} (C={tc['pool_per_hero']}): min_gap={tc['min_eig_gap']:.5f} condV={tc['cond_V']:.2e} err={tc['recon_err']:.2e}")


if __name__ == "__main__":
    run_all_experiments()
