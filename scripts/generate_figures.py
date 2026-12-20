"""Generate publication-quality figures for qutrit-depth5-qldpc directly from benchmarks/results.json."""

from __future__ import annotations

import json
import pathlib
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS_JSON = ROOT / "benchmarks" / "results.json"
FIG_DIR = ROOT / "figures"

# Colorblind-safe Okabe-Ito-inspired palette
PALETTE = {
    "lp_c2_48_4_6": "#56B4E9",
    "lp_c2_64_4_8": "#0072B2",
    "lp_c2_96_4_10": "#003F6B",
    "lp_c4_96_8_6": "#009E73",
    "lp_c4_128_8_8": "#005A40",
    "bb_72_8_6": "#E69F00",
    "bb_108_8_10": "#D55E00",
    "surface_d5": "#888888",
    "surface_d7": "#444444",
    "noncss_w4_48_4_4": "#56B4E9",
    "noncss_w4_60_4_5": "#0072B2",
    "noncss_w4_72_4_6": "#009E73",
    "noncss_w6_36_8_3": "#E69F00",
    "noncss_w6_54_2_8": "#CC79A7",
}


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 11.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "legend.fontsize": 7.8,
        "xtick.labelsize": 8.8,
        "ytick.labelsize": 8.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linewidth": 0.7,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.dpi": 240,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.18,
    })


def pretty_label(name: str, extra: str = "") -> str:
    # Convert e.g. LP_c2_[[64,4,8]]_3* -> LP c=2 [[64,4,8]]₃*
    s = (
        name.replace("LP_c2_", "LP c=2 ")
        .replace("LP_c4_", "LP c=4 ")
        .replace("LP_Phi5_", r"LP $\Phi_5$ ")
        .replace("QutritBB_", "Qutrit BB ")
        .replace("QutritSurface_d5_", "Surface d=5 ")
        .replace("QutritSurface_d7_", "Surface d=7 ")
        .replace("QutritSurface_d3_", "Surface d=3 ")
        .replace("QutritSurface_", "Surface ")
        .replace("NonCSS_w4_", "Non-CSS w4 ")
        .replace("NonCSS_w6_", "Non-CSS w6 ")
        .replace("]]_3*", "]]$_3^*$")
        .replace("]]_3", "]]$_3$")
    )
    return f"{s} {extra}".strip()


def make_fig1(data: Dict) -> pathlib.Path:
    codes = data["catalog_and_theorems"]["codes"]
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(14.2, 5.6), gridspec_kw={"width_ratios": [1.28, 1.0]}
    )
    fig.subplots_adjust(wspace=0.25)

    # Panel A: Encoding Quality Q = k*d^2/n vs Physical Count n
    fam_styles = {
        "negative_twist_c2": ("#0072B2", "o", 72, r"Negative-Twist c=2 LP-2x2 (depth 5, 0 idle, $t=2$)"),
        "negative_twist_c4": ("#009E73", "s", 70, r"Negative-Twist c=4 LP-2x2 (depth 5, 0 idle, $t=2$)"),
        "negative_twist_phi5": ("#56B4E9", "^", 66, r"Negative-Twist $\Phi_5$ LP-2x2 (depth 5, 0 idle, $t=2$)"),
        "qutrit_bb": ("#D55E00", "D", 72, r"Weight-6 Qutrit BB (depth 7, idle > 0, hook=3)"),
        "antisymmetric_noncss": ("#CC79A7", "P", 70, r"Antisymmetric Non-CSS Symplectic ($A^T=-A$)"),
        "qutrit_surface": ("#555555", "v", 58, r"Qutrit Rotated Surface Code (depth 4)"),
    }

    grouped: Dict[str, List[Dict]] = {}
    for c in codes:
        if c["encoding_quality"] is None or c["d_verified"] is None:
            continue
        grouped.setdefault(c["family"], []).append(c)

    for fam, (color, marker, size, label) in fam_styles.items():
        pts = sorted(grouped.get(fam, []), key=lambda x: x["n"])
        if not pts:
            continue
        xs = [p["n"] for p in pts]
        ys = [p["encoding_quality"] for p in pts]
        ax1.scatter(xs, ys, c=color, marker=marker, s=size, zorder=5, edgecolors="white", linewidths=0.7, label=label)
        if fam.startswith("negative_twist"):
            ax1.plot(xs, ys, c=color, lw=1.3, alpha=0.65, zorder=3)

    # Algebraic qubit reference lines: [[12L,4,L]]_2 (Q=n/36) and [[20L,8,L]]_2 (Q=n/50)
    n_ref = np.linspace(30, 170, 100)
    ax1.plot(n_ref, n_ref / 36.0, ls="--", lw=1.15, color="#0072B2", alpha=0.55,
             label=r"Qubit LP-2x2 $c=3$ family $[[12L,4,L]]_2$ ($Q=n/36$)")
    ax1.plot(n_ref, n_ref / 50.0, ls=":", lw=1.25, color="#009E73", alpha=0.65,
             label=r"Qubit LP-2x2 $c=5$ family $[[20L,8,L]]_2$ ($Q=n/50$)")

    # Selective non-overlapping annotations for headline codes
    ann_offsets = {
        "lp_c2_48_4_6": (-10, 12),
        "lp_c2_64_4_8": (-10, 13),
        "lp_c2_96_4_10": (-8, 13),
        "lp_c4_96_8_6": (6, -13),
        "lp_c4_128_8_8": (-28, -16),
        "lp_c4_160_8_9": (-38, 12),
        "bb_72_8_6": (-14, -18),
        "bb_72_6_8": (7, 5),
        "bb_108_8_10": (7, -3),
        "bb_144_6_10": (-34, 14),
        "noncss_w6_54_2_8": (-36, -15),
        "noncss_w4_72_4_6": (6, -12),
    }
    by_key = {c["key"]: c for c in codes}
    for key, (dx, dy) in ann_offsets.items():
        c = by_key.get(key)
        if not c or c["encoding_quality"] is None:
            continue
        short = f"[[{c['n']},{c['k']},{c['d_verified']}]]$_3^*$"
        ax1.annotate(
            short,
            xy=(c["n"], c["encoding_quality"]),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.3,
            color="#222222",
            arrowprops=dict(arrowstyle="-", color="#999999", lw=0.5, shrinkA=0, shrinkB=3),
        )

    ax1.set_title("A. SAT-Certified Encoding Quality Frontier ($Q = kd^2/n$)")
    ax1.set_xlabel("Physical Qudits (or Qubits for Reference Lines) $n$")
    ax1.set_ylabel(r"Encoding Quality $Q = kd^2 / n$")
    ax1.set_xlim(18, 174)
    ax1.set_ylim(0.5, 8.2)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.2)

    # Panel B: Zero-Idle Depth-5 CSUM Schedule vs Depth-7 Qutrit BB (values pulled live from results.json)
    lp_ref = by_key["lp_c2_64_4_8"]["schedule"]
    bb_ref = by_key["bb_72_8_6"]["schedule"]
    sf_ref = by_key["surface_d5"]["schedule"]

    ax2.set_title("B. Syndrome Extraction Depth, Idle Layers & Hook Weight")
    ax2.set_xlim(-0.3, 7.6)
    ax2.set_ylim(-0.6, 3.6)
    ax2.set_yticks([2.7, 1.4, 0.1])
    ax2.set_yticklabels([
        f"LP-2x2\n(wt-5, $t=2$)\n{lp_ref['num_idle_slots']} idle/rd\nhook={lp_ref['max_hook_weight_mod_stab']}",
        f"Qutrit BB\n(wt-6)\n{bb_ref['num_idle_slots']} idle/rd\nhook={bb_ref['max_hook_weight_mod_stab']}",
        f"Surface d=5\n(wt-4, $t=1$)\n{sf_ref['num_idle_slots']} idle/rd\nhook={sf_ref['max_hook_weight_mod_stab']}",
    ], fontsize=8.4)
    ax2.set_xticks(np.arange(0.5, 7.5, 1.0))
    ax2.set_xticklabels([f"Layer {i}" for i in range(7)], fontsize=8.0)
    ax2.grid(axis="x", alpha=0.3)
    ax2.grid(axis="y", visible=False)

    def draw_slot(x: float, y: float, text: str, facecolor: str, edgecolor: str = "#333333", hatch: str = "", text_color: str = "white") -> None:
        box = FancyBboxPatch(
            (x + 0.06, y - 0.32), 0.88, 0.64,
            boxstyle="round,pad=0.02,rounding_size=0.07",
            facecolor=facecolor, edgecolor=edgecolor, linewidth=0.9, hatch=hatch, zorder=4,
        )
        ax2.add_patch(box)
        ax2.text(x + 0.5, y, text, ha="center", va="center", fontsize=6.9, color=text_color, fontweight="bold", zorder=5)

    # Row 1: Depth-5 LP-2x2 (t_Z = 4 - t_X, 5 active layers, 0 idle)
    lp_labels = ["X: $t_X$=0\nZ: $t_Z$=4", "X: $t_X$=1\nZ: $t_Z$=3", "X: $t_X$=2\nZ: $t_Z$=2", "X: $t_X$=3\nZ: $t_Z$=1", "X: $t_X$=4\nZ: $t_Z$=0"]
    for i, lbl in enumerate(lp_labels):
        draw_slot(i, 2.7, lbl, "#0072B2", "#004670")
    for i in range(5, 7):
        draw_slot(i, 2.7, "DONE\n(saved)", "#E8F4FA", "#9BC4DC", hatch="", text_color="#005A8C")
    ax2.text(3.5, 3.22, f"Depth {lp_ref['depth']}  |  Exact Commutation  |  Zero Idle Data & Ancilla", ha="center", fontsize=7.8, color="#005A8C", fontweight="bold")

    # Row 2: Depth-7 Weight-6 Qutrit BB (depth-6 mirror fails commutation; requires depth 7 + idle slots)
    bb_labels = ["X1\n(Z idle)", "X2\n(Z idle)", "X3+Z1\nCSUM", "X4+Z2\nCSUM", "X5+Z3\nCSUM", "X6+Z4\nCSUM", "Z5,Z6\n(X idle)"]
    bb_colors = ["#E69F00", "#E69F00", "#D55E00", "#D55E00", "#D55E00", "#D55E00", "#E69F00"]
    for i, (lbl, col) in enumerate(zip(bb_labels, bb_colors)):
        draw_slot(i, 1.4, lbl, col, "#7A3600", hatch="///" if "idle" in lbl else "")
    ax2.text(3.5, 1.92, f"Depth {bb_ref['depth']}  |  d=6 Mirror Fails Commutation  |  +{bb_ref['depth']-lp_ref['depth']} Layers vs LP-2x2", ha="center", fontsize=7.7, color="#9E4200", fontweight="bold")

    # Row 3: Depth-4 Qutrit Surface Code
    for i in range(4):
        draw_slot(i, 0.1, f"X+Z\nCSUM {i}", "#666666", "#333333")
    for i in range(4, 7):
        draw_slot(i, 0.1, "DONE", "#EFEFEF", "#BBBBBB", text_color="#555555")
    ax2.text(3.5, 0.62, f"Depth {sf_ref['depth']}  |  Planar ($t=1$)  |  $k=1$ Qutrit Only", ha="center", fontsize=7.7, color="#444444", fontweight="bold")

    ax2.set_xlabel("Two-Qutrit CSUM Gate Layer (per Syndrome Extraction Round)")

    fig.suptitle(
        "Negative-Twist Qutrit ($\\mathbb{F}_3$) LP-2x2 Frontier & Zero-Idle Depth-5 Extraction",
        fontsize=13.0, fontweight="bold", y=1.01,
    )
    out = FIG_DIR / "fig1_qutrit_negative_twist_frontier.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig2(data: Dict) -> pathlib.Path:
    b1 = data["benchmark1_circuit_depolarizing"]
    b2 = data["benchmark2_z_biased_x_memory"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.7))
    fig.subplots_adjust(wspace=0.22)

    # Panel A: 4-round circuit-level isotropic depolarizing noise
    order_b1 = [
        "lp_c2_48_4_6", "lp_c2_64_4_8", "lp_c2_96_4_10",
        "lp_c4_96_8_6", "lp_c4_128_8_8",
        "bb_72_8_6", "bb_108_8_10",
        "surface_d5", "surface_d7",
    ]
    for key in order_b1:
        info = b1[key]
        pts = info["points"]
        xs = np.array([pt["p"] for pt in pts])
        ys = np.array([pt["ler_per_qutrit_per_round"] for pt in pts])
        # Use 95% Wilson CI converted to per-round for error bars where y > 0
        y_lo = np.array([1.0 - (1.0 - pt["ler_obs_ci95_lo"]) ** 0.25 for pt in pts])
        y_hi = np.array([1.0 - (1.0 - pt["ler_obs_ci95_hi"]) ** 0.25 for pt in pts])
        mask = ys > 0
        if not np.any(mask):
            continue
        fam = info["family"]
        ls = "-" if fam.startswith("negative_twist") else ("--" if fam == "qutrit_bb" else ":")
        mk = "o" if fam.startswith("negative_twist") else ("D" if fam == "qutrit_bb" else "^")
        slope_str = f" ($s$={info['power_law_slope']:.2f})" if info["power_law_slope"] is not None else ""
        lbl = pretty_label(info["name"], f"depth {info['depth']}{slope_str}")
        col = PALETTE[key]
        ax1.errorbar(
            xs[mask], ys[mask],
            yerr=[np.maximum(0, ys[mask] - y_lo[mask]), np.maximum(0, y_hi[mask] - ys[mask])],
            color=col, linestyle=ls, marker=mk, markersize=5.2, linewidth=1.65,
            capsize=2.2, elinewidth=0.8, alpha=0.92, label=lbl,
        )

    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_title("A. 4-Round Circuit-Level Depolarizing Noise (Z-Memory)")
    ax1.set_xlabel("Physical Qutrit Gate / Idle / Reset / Readout Error Rate $p$")
    ax1.set_ylabel("Logical Error Rate per Qutrit per Round")
    ax1.set_xlim(1.75e-3, 1.15e-2)
    ax1.set_ylim(6.0e-6, 1.5e-1)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.94, edgecolor="#CCCCCC", fontsize=6.6)

    # Panel B: 4-round Z-dephasing biased noise (eta=100, X-memory)
    order_b2 = ["lp_c2_64_4_8", "lp_c4_96_8_6", "lp_c4_128_8_8", "bb_72_8_6", "bb_108_8_10"]
    for key in order_b2:
        info = b2[key]
        pts = info["points"]
        xs = np.array([pt["p"] for pt in pts])
        ys = np.array([pt["ler_per_qutrit_per_round"] for pt in pts])
        mask = ys > 0
        if not np.any(mask):
            continue
        fam = info["family"]
        ls = "-" if fam.startswith("negative_twist") else "--"
        mk = "o" if fam.startswith("negative_twist") else "D"
        slope_str = f" ($s$={info['power_law_slope']:.2f})" if info["power_law_slope"] is not None else ""
        lbl = pretty_label(info["name"], f"depth {info['depth']}{slope_str}")
        ax2.plot(
            xs[mask], ys[mask],
            color=PALETTE[key], linestyle=ls, marker=mk, markersize=5.6, linewidth=1.8,
            alpha=0.92, label=lbl,
        )

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_title(r"B. 4-Round Z-Dephasing Biased Noise ($\eta=100$, X-Memory)")
    ax2.set_xlabel("Total Physical Error Rate $p$ ($p_Z = 100p/101$)")
    ax2.set_ylabel("Logical Error Rate per Qutrit per Round")
    ax2.set_xlim(2.6e-3, 2.05e-2)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.93, edgecolor="#CCCCCC", fontsize=7.5)

    fig.suptitle(
        "Head-to-Head Multi-Round Circuit-Level Performance (Exact Rust GF(3) Sum-Product BP + OSD-CS)",
        fontsize=12.6, fontweight="bold", y=1.01,
    )
    out = FIG_DIR / "fig2_qutrit_circuit_depolarizing_ler.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def make_fig3(data: Dict) -> pathlib.Path:
    nc_dep = data["benchmark2_noncss_depolarizing"]
    nc_er = data["benchmark2_noncss_erasure"]
    scaling = data["benchmark3_decoder_scaling"]
    ablation = data["benchmark3_ablation_osd"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.5, 5.2))
    fig.subplots_adjust(wspace=0.25)

    nc_order = [
        "noncss_w4_48_4_4",
        "noncss_w4_60_4_5",
        "noncss_w4_72_4_6",
        "noncss_w6_36_8_3",
        "noncss_w6_54_2_8",
    ]

    # Panel A: Non-CSS Code-Capacity Depolarizing
    for key in nc_order:
        info = nc_dep[key]
        xs = np.array([pt["p"] for pt in info["points"]])
        ys = np.array([pt["ler_any"] for pt in info["points"]])
        mask = ys > 0
        ls = "-" if info["weight"] == 4 else "--"
        mk = "o" if info["weight"] == 4 else "s"
        ax1.plot(
            xs[mask], ys[mask],
            color=PALETTE[key], linestyle=ls, marker=mk, markersize=5.2, linewidth=1.7,
            label=pretty_label(info["name"]),
        )
    ax1.set_yscale("log")
    ax1.set_title("A. Antisymmetric Non-CSS: Depolarizing")
    ax1.set_xlabel("Physical Depolarizing Error Rate $p$")
    ax1.set_ylabel("Block Logical Error Rate (Any Obs)")
    ax1.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.4)

    # Panel B: Non-CSS Heralded 9-State Erasure
    for key in nc_order:
        info = nc_er[key]
        xs = np.array([pt["erasure_prob"] for pt in info["points"]])
        ys = np.array([pt["ler_any"] for pt in info["points"]])
        mask = ys > 0
        ls = "-" if info["weight"] == 4 else "--"
        mk = "o" if info["weight"] == 4 else "s"
        ax2.plot(
            xs[mask], ys[mask],
            color=PALETTE[key], linestyle=ls, marker=mk, markersize=5.2, linewidth=1.7,
            label=pretty_label(info["name"]),
        )
    ax2.set_yscale("log")
    ax2.set_title(r"B. Antisymmetric Non-CSS: Erasure ($p_{\mathrm{res}}=0.002$)")
    ax2.set_xlabel("Physical Qutrit Heralded Erasure Rate $e$")
    ax2.set_ylabel("Block Logical Error Rate (Any Obs)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.4)

    # Panel C: Rust GF(3) BP+OSD-CS Decode Latency Scaling
    for p_val, color, marker, label in [
        (0.003, "#0072B2", "o", "Circuit-level $p=0.003$"),
        (0.005, "#D55E00", "s", "Circuit-level $p=0.005$"),
    ]:
        rows = sorted([r for r in scaling if abs(r["p"] - p_val) < 1e-9], key=lambda r: r["num_faults"])
        xs = [r["num_faults"] for r in rows]
        ys = [r["us_per_shot"] for r in rows]
        ax3.plot(xs, ys, color=color, marker=marker, markersize=5.8, linewidth=1.75, label=label)
        # Annotate selected endpoints with convergence rate (non-overlapping offsets)
        for idx in (0, len(rows) // 2, len(rows) - 1):
            r = rows[idx]
            if idx == 0:
                offset, ha = ((10, -2), "left") if p_val == 0.003 else ((10, 4), "left")
            elif idx == len(rows) - 1:
                offset, ha = ((0, 12), "center") if p_val == 0.003 else ((-6, 9), "center")
            else:
                offset, ha = ((8, -16), "center") if p_val == 0.003 else ((-12, 9), "center")
            ax3.annotate(
                f"{r['convergence_rate']*100:.0f}% BP",
                xy=(r["num_faults"], r["us_per_shot"]),
                xytext=offset, textcoords="offset points",
                ha=ha, fontsize=6.8, color=color,
            )

    # Compact inset text box for OSD-CS ablation from results.json
    if ablation:
        lines = [f"OSD Ablation ([[96,8,6]]$_3^*$, $p=0.005$):"]
        for a in ablation:
            lines.append(
                f"{a['label']}: {a['ler_per_qutrit_per_round']*1e4:.2f}$\\times 10^{{-4}}$/q/r, {a['us_per_shot']:.0f} $\\mu$s"
            )
        ax3.text(
            0.04, 0.95, "\n".join(lines),
            transform=ax3.transAxes, va="top", ha="left", fontsize=6.9,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#F7F9FB", edgecolor="#CCCCCC"),
        )

    ax3.set_yscale("log")
    ax3.set_ylim(9.0, 1450.0)
    ax3.set_title("C. Native Rust GF(3) BP+OSD-CS Latency")
    ax3.set_xlabel("TDEM Fault Count $N$ (4-Round Circuit)")
    ax3.set_ylabel(r"Mean Decode Time ($\mu$s / shot)")
    ax3.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.6)

    fig.suptitle(
        "Antisymmetric Non-CSS Symplectic Qutrit Codes & Native Rust Ternary BP+OSD-CS Scaling",
        fontsize=12.6, fontweight="bold", y=1.01,
    )
    out = FIG_DIR / "fig3_qutrit_noncss_and_decoder.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def main() -> None:
    setup_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))
    for fn in (make_fig1, make_fig2, make_fig3):
        out = fn(data)
        print(f"Generated {out}")


if __name__ == "__main__":
    main()
