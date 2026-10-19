"""
Publication-Quality Scientific Figure Generation.
Author: Jorge Camacho Camacho (Universitat Pompeu Fabra)
Course: Mining of Massive Datasets (Prof. ChaTo / Carlos Castillo)

Generates 3 scientific figures adhering to IEEE/ACM guidelines:
- Figure 1: Multi-lineage longitudinal reconstitution timeline & pharmacotherapy.
- Figure 2: Unsupervised changepoint detection & PCA phase-space trajectory.
- Figure 3: Tri-lineage reconstitution kinetics lag & multi-parametric anomaly detection.
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import seaborn as sns


# Set publication style
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "figure.titlesize": 11,
    "lines.linewidth": 1.5,
    "lines.markersize": 5,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": ":",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

TRANSPLANT_DATE = pd.to_datetime("2023-11-20")


def generate_figure_1(df_daily: pd.DataFrame, output_dir: str = "figures") -> None:  # AI (edited): Multi-panel matplotlib setup
    """Figure 1: Longitudinal Multi-Lineage Reconstitution Timeline (2022-2026)."""
    fig, axes = plt.subplots(4, 1, figsize=(7.2, 8.0), sharex=True)

    df_plot = df_daily.dropna(subset=["date"]).sort_values("date").copy()
    dates = df_plot["date"]

    # Landmark dates
    t_debut = pd.to_datetime("2023-07-05")
    t_hsct = TRANSPLANT_DATE
    t_engraft = pd.to_datetime("2023-12-12")
    t_chim = pd.to_datetime("2024-01-02")

    landmarks = [
        (t_debut, "Aplasia Debut", "#d95f02", ":"),
        (t_hsct, "HSCT (Day 0)", "#7570b3", "-"),
        (t_engraft, "Engraftment (+22d)", "#1b9e77", "--"),
        (t_chim, "100% Chimerism", "#e7298a", "-."),
    ]

    # --- Panel A: Red Blood Cell Line (Hemoglobin) ---
    ax = axes[0]
    ax.axhspan(13.0, 17.0, color="#d95f02", alpha=0.12, label="Normal Range (13–17 g/dL)")
    ax.plot(dates, df_plot["hemoglobin_hb"], color="#b2182b", marker="o", markersize=3.5, label="Hemoglobin (Hb)")
    ax.set_ylabel("Hb (g/dL)")
    ax.set_ylim(5.0, 18.0)
    ax.legend(loc="upper left", framealpha=0.85)
    ax.set_title("A. Erythroid Lineage: Hemoglobin Dynamics & Transfusion Recovery", loc="left", fontweight="bold")

    # --- Panel B: White Blood Cell Line (ANC & Leukocytes) ---
    ax = axes[1]
    ax.axhspan(2.0, 7.0, color="#2b83ba", alpha=0.12, label="ANC Normal Range (2–7)")
    ax.axhline(0.5, color="#d7191c", linestyle="--", linewidth=1.2, label="Engraftment Threshold (0.5)")
    ax.plot(dates, df_plot["wbc_leukocytes"], color="#2b83ba", marker="s", markersize=3, alpha=0.7, label="Total Leukocytes (WBC)")
    ax.plot(dates, df_plot["anc_neutrophils"], color="#005a32", marker="^", markersize=3.5, label="Absolute Neutrophils (ANC)")
    ax.plot(dates, df_plot["lymphocytes_abs"], color="#756bb1", marker="v", markersize=3, alpha=0.8, label="Absolute Lymphocytes")
    ax.set_ylabel("Cells ($\\times 10^9$/L)")
    ax.set_ylim(0.0, 18.0)
    ax.legend(loc="upper left", framealpha=0.85, ncol=2)
    ax.set_title("B. Myeloid & Lymphoid Lineage: Innate Engraftment vs. Adaptive Maturation", loc="left", fontweight="bold")

    # --- Panel C: Platelet Line (Platelets & MPV) ---
    ax = axes[2]
    ax.axhspan(140.0, 400.0, color="#7570b3", alpha=0.12, label="Normal Range (140–400)")
    ax.axhline(20.0, color="#d7191c", linestyle="--", linewidth=1.2, label="Transfusion Indep. (20)")
    ax.plot(dates, df_plot["platelets_plt"], color="#542788", marker="o", markersize=3.5, label="Platelet Count (PLT)")
    ax.set_ylabel("PLT ($\\times 10^9$/L)")
    ax.set_ylim(0.0, 320.0)
    ax.legend(loc="upper left", framealpha=0.85)
    ax.set_title("C. Megakaryocyte Lineage: Platelet Reconstitution & Nadir Exit", loc="left", fontweight="bold")

    # --- Panel D: Pharmacotherapy (Cyclosporine) & Chimerism ---
    ax = axes[3]
    df_csa = df_plot.dropna(subset=["cyclosporine_csa"])
    ax.axhspan(100.0, 250.0, color="#e6ab02", alpha=0.15, label="Target Window (100–250 ng/mL)")
    ax.plot(df_csa["date"], df_csa["cyclosporine_csa"], color="#b35806", marker="D", markersize=4, linestyle="-", label="Cyclosporine A (CsA)")
    ax.set_ylabel("CsA (ng/mL)")
    ax.set_ylim(0.0, 430.0)

    # Secondary axis for chimerism
    ax_chim = ax.twinx()
    df_ch = df_plot.dropna(subset=["donor_chimerism_pct"])
    ax_chim.plot(df_ch["date"], df_ch["donor_chimerism_pct"], color="#1b9e77", marker="*", markersize=7, linestyle="None", label="Donor Chimerism (100%)")
    ax_chim.set_ylabel("Donor Chimerism (%)", color="#1b9e77")
    ax_chim.tick_params(axis="y", labelcolor="#1b9e77")
    ax_chim.set_ylim(90.0, 103.0)

    # Combined legend for panel D
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_chim.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper right", framealpha=0.85)
    ax.set_title("D. Immunosuppressive Therapy & 100% Donor Hematopoietic Chimerism", loc="left", fontweight="bold")

    # Add vertical landmark lines across all panels
    for a in axes:
        for lm_date, lm_lbl, lm_col, lm_ls in landmarks:
            a.axvline(lm_date, color=lm_col, linestyle=lm_ls, alpha=0.8, linewidth=1.1)

    # Date formatting on bottom axis
    axes[3].xaxis.set_major_locator(mdates.MonthLocator(interval=4))
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    plt.setp(axes[3].xaxis.get_majorticklabels(), rotation=30, ha="right")
    axes[3].set_xlabel("Timeline")

    plt.tight_layout()
    png_path = os.path.join(output_dir, "fig1_hematological_timeline.png")
    pdf_path = os.path.join(output_dir, "fig1_hematological_timeline.pdf")
    plt.savefig(png_path)
    plt.savefig(pdf_path)
    plt.close()
    print(f"[+] Saved Figure 1: {png_path} & {pdf_path}")


def generate_figure_2(df_mined: pd.DataFrame, output_dir: str = "figures") -> None:  # AI (edited): KernelCPD & PCA phase plot
    """Figure 2: Unsupervised Changepoint Detection & PCA Phase Space Trajectory."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6))

    df_plot = df_mined.sort_values("date").reset_index(drop=True)

    # --- Panel A: Changepoint Detection (Kernel CPD) ---
    ax = axes[0]
    dates = df_plot["date"]

    # Changepoint dates from model
    cp_dates = [
        pd.to_datetime("2023-08-25"),
        pd.to_datetime("2023-10-30"),
        pd.to_datetime("2024-03-05"),
        pd.to_datetime("2025-01-13"),
    ]
    colors = ["#fee8c8", "#fdbb84", "#e0f3f8", "#a6bddb", "#ece7f2"]
    bounds = [dates.min()] + cp_dates + [dates.max()]

    for i in range(len(colors)):
        ax.axvspan(bounds[i], bounds[i+1], color=colors[i], alpha=0.55, zorder=0)

    # Normalized lines for visual comparison
    ax.plot(dates, df_plot["hemoglobin_hb"] / 15.0, color="#b2182b", label="Hb (norm.)", linewidth=1.5)
    ax.plot(dates, df_plot["anc_neutrophils"] / 5.0, color="#005a32", label="ANC (norm.)", linewidth=1.3)
    ax.plot(dates, df_plot["platelets_plt"] / 200.0, color="#542788", label="PLT (norm.)", linewidth=1.3)

    for cp in cp_dates:
        ax.axvline(cp, color="#333333", linestyle="--", linewidth=1.1, alpha=0.85)

    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_ylabel("Normalized Cell Count ($x / x_{ref}$)")
    ax.set_title("A. Unsupervised Changepoints (PELT)", loc="left", fontweight="bold")
    ax.legend(loc="upper left", framealpha=0.85, fontsize=7.5)
    ax.set_ylim(-0.05, 2.8)

    # --- Panel B: PCA Phase Space Trajectory ---
    ax = axes[1]
    scatter = ax.scatter(
        df_plot["pca_1"],
        df_plot["pca_2"],
        c=df_plot["kmeans_cluster"],
        cmap="Set2",
        s=38,
        edgecolor="black",
        linewidth=0.5,
        alpha=0.9,
        zorder=3,
    )

    # Draw sequential trajectory arrows
    for i in range(len(df_plot) - 1):
        x1, y1 = df_plot.loc[i, "pca_1"], df_plot.loc[i, "pca_2"]
        x2, y2 = df_plot.loc[i+1, "pca_1"], df_plot.loc[i+1, "pca_2"]
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", color="#555555", lw=0.6, alpha=0.4),
            zorder=2,
        )

    # Key trajectory milestones annotated
    idx_base = 0
    idx_nadir = df_plot["platelets_plt"].idxmin()
    idx_engraft = (df_plot["days_from_transplant"] - 22).abs().idxmin()
    idx_final = len(df_plot) - 1

    ax.annotate("Baseline", (df_plot.loc[idx_base, "pca_1"], df_plot.loc[idx_base, "pca_2"]),
                xytext=(-15, 10), textcoords="offset points", fontsize=7.5, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
    ax.annotate("Nadir / Aplasia", (df_plot.loc[idx_nadir, "pca_1"], df_plot.loc[idx_nadir, "pca_2"]),
                xytext=(-35, -15), textcoords="offset points", fontsize=7.5, fontweight="bold", color="#d7191c",
                arrowprops=dict(arrowstyle="->", color="#d7191c", lw=0.8))
    ax.annotate("Engraftment", (df_plot.loc[idx_engraft, "pca_1"], df_plot.loc[idx_engraft, "pca_2"]),
                xytext=(10, -15), textcoords="offset points", fontsize=7.5, fontweight="bold", color="#005a32",
                arrowprops=dict(arrowstyle="->", color="#005a32", lw=0.8))
    ax.annotate("Full Recovery", (df_plot.loc[idx_final, "pca_1"], df_plot.loc[idx_final, "pca_2"]),
                xytext=(8, 12), textcoords="offset points", fontsize=7.5, fontweight="bold", color="#2b83ba",
                arrowprops=dict(arrowstyle="->", color="#2b83ba", lw=0.8))

    ax.set_xlabel("PC1: Global Marrow Cellularity (50.5%)")
    ax.set_ylabel("PC2: Lineage Asymmetry / Reticulocytosis (27.8%)")
    ax.set_title("B. Phase Portrait (PCA & K-Means)", loc="left", fontweight="bold")

    plt.tight_layout()
    png_path = os.path.join(output_dir, "fig2_changepoint_phases.png")
    pdf_path = os.path.join(output_dir, "fig2_changepoint_phases.pdf")
    plt.savefig(png_path)
    plt.savefig(pdf_path)
    plt.close()
    print(f"[+] Saved Figure 2: {png_path} & {pdf_path}")


def generate_figure_3(df_mined: pd.DataFrame, output_dir: str = "figures") -> None:  # AI (edited): Kinetics & anomaly plot
    """Figure 3: Reconstitution Hierarchy & Multi-Parametric Anomaly Detection."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))

    # --- Panel A: Reconstitution Kinetics (Normalized Cumulative Curves) ---
    ax = axes[0]
    post = df_mined[df_mined["days_from_transplant"] >= 0].sort_values("days_from_transplant").copy()

    # Thresholds: normal reference lower bound
    norm_anc = 2.0
    norm_plt = 140.0
    norm_hb = 13.0
    norm_lymph = 1.2

    # Ratio relative to normal reference, clipped at 1.0
    post["anc_ratio"] = np.clip(post["anc_neutrophils"] / norm_anc, 0, 1.2)
    post["plt_ratio"] = np.clip(post["platelets_plt"] / norm_plt, 0, 1.2)
    post["hb_ratio"] = np.clip(post["hemoglobin_hb"] / norm_hb, 0, 1.2)
    post["lymph_ratio"] = np.clip(post["lymphocytes_abs"] / norm_lymph, 0, 1.2)

    days = post["days_from_transplant"]

    ax.plot(days, post["anc_ratio"], color="#005a32", label="Neutrophils (Day +25)", lw=1.6, marker="^", markersize=3)
    ax.plot(days, post["plt_ratio"], color="#542788", label="Platelets (Day +52)", lw=1.6, marker="o", markersize=3)
    ax.plot(days, post["hb_ratio"], color="#b2182b", label="Hemoglobin (Day +165)", lw=1.6, marker="s", markersize=3)
    ax.plot(days, post["lymph_ratio"], color="#756bb1", label="Lymphocytes (Day +655)", lw=1.6, marker="v", markersize=3)

    ax.axhline(1.0, color="gray", linestyle=":", lw=1.0, label="Normalization (100%)")
    ax.set_xlim(-10, 850)
    ax.set_ylim(0.0, 1.25)
    ax.set_xlabel("Days Post-HSCT")
    ax.set_ylabel("Fraction of Reference Value ($x / x_{norm}$)")
    ax.set_title("A. Lineage Recovery Hierarchy", loc="left", fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.9, fontsize=7.5)

    # --- Panel B: Multi-parametric Anomaly Detection (Isolation Forest) ---
    ax = axes[1]
    anom_mask = df_mined["is_anomaly_iso"]
    normal_mask = ~anom_mask

    ax.scatter(
        df_mined.loc[normal_mask, "days_from_transplant"],
        df_mined.loc[normal_mask, "anomaly_score_iso"],
        color="#2b83ba",
        s=26,
        alpha=0.75,
        label="Concordant Trajectory",
    )
    ax.scatter(
        df_mined.loc[anom_mask, "days_from_transplant"],
        df_mined.loc[anom_mask, "anomaly_score_iso"],
        color="#d7191c",
        s=65,
        edgecolor="black",
        linewidth=0.8,
        label="Detected Outlier ($n=6$)",
        zorder=4,
    )

    # Annotation of specific outliers
    anom_rows = df_mined[anom_mask].sort_values("days_from_transplant")
    for _, row in anom_rows.iterrows():
        d = int(row["days_from_transplant"])
        sc = row["anomaly_score_iso"]
        if d == -138:
            lbl = "Aplasia Nadir"
            ax.annotate(lbl, (d, sc), xytext=(5, -12), textcoords="offset points", fontsize=7, color="#d7191c")
        elif d == 49:
            lbl = "G-CSF Granulocytosis"
            ax.annotate(lbl, (d, sc), xytext=(-35, 10), textcoords="offset points", fontsize=7, color="#d7191c")
        elif d == 694:
            lbl = "EBV Flare (+694d)"
            ax.annotate(lbl, (d, sc), xytext=(8, -10), textcoords="offset points", fontsize=7, color="#d7191c")

    ax.axhline(0.0, color="#d7191c", linestyle="--", lw=1.0, alpha=0.7, label="Isolation Threshold")
    ax.set_xlabel("Days Relative to Transplant")
    ax.set_ylabel("Isolation Forest Anomaly Score")
    ax.set_title("B. Outlier Surveillance (Infections & Spikes)", loc="left", fontweight="bold")
    ax.legend(loc="lower left", framealpha=0.9, fontsize=7.5)

    plt.tight_layout()
    png_path = os.path.join(output_dir, "fig3_lineage_dynamics_anomalies.png")
    pdf_path = os.path.join(output_dir, "fig3_lineage_dynamics_anomalies.pdf")
    plt.savefig(png_path)
    plt.savefig(pdf_path)
    plt.close()
    print(f"[+] Saved Figure 3: {png_path} & {pdf_path}")


def build_all_figures() -> None:
    """Generate all figures from processed datasets."""
    os.makedirs("figures", exist_ok=True)
    df_daily = pd.read_csv("data/analiticas.csv")
    df_daily["date"] = pd.to_datetime(df_daily["date"])

    df_mined = pd.read_csv("data/analiticas_mined.csv")
    df_mined["date"] = pd.to_datetime(df_mined["date"])

    generate_figure_1(df_daily)
    generate_figure_2(df_mined)
    generate_figure_3(df_mined)
    print("\n[✓] All 3 publication-grade figures successfully generated in 'figures/'!")


if __name__ == "__main__":
    build_all_figures()
