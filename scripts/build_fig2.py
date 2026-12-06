import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import os

# Publication styling - standard serif with robust ASCII characters
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 6.8,
    "figure.titlesize": 9.5,
    "lines.linewidth": 1.35,
    "axes.grid": True,
    "grid.alpha": 0.35,
    "grid.linestyle": ":",
})

df_hemo = pd.read_csv('data/analiticas_mined.csv')
df_hemo['date'] = pd.to_datetime(df_hemo['date'])

bkp_indices = [11, 22, 41, 59, 74]
bounds = [0] + list(bkp_indices)
dates = df_hemo['date']

# Soft clinical palette
colors = ['#fdf6e2', '#fee0d2', '#e0f3f8', '#c6dbef', '#f0f0f4']

fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.3), dpi=300)

# =========================================================================
# PANEL A: Kernel CPD Macro-Regimes
# =========================================================================
ax = axes[0]
for i in range(len(bkp_indices)):
    start_d = df_hemo.iloc[bounds[i]]['date']
    end_d = df_hemo.iloc[bounds[i+1] - 1]['date']
    ax.axvspan(start_d, end_d, color=colors[i], alpha=0.55, zorder=0)

# Multi-lineage normalized time series
hb_norm = df_hemo['hemoglobina'] / 15.0
anc_norm = df_hemo['neutrofils'] / 5.0
plt_norm = df_hemo['plaquetes'] / 200.0
ax.plot(dates, hb_norm, color='#b2182b', label=r'Hb (ref: $15\ \mathrm{g/dL}$)', lw=1.35)
ax.plot(dates, anc_norm, color='#005a32', label=r'ANC (ref: $5.0 \times 10^9/\mathrm{L}$)', lw=1.2)
ax.plot(dates, plt_norm, color='#542788', label=r'PLT (ref: $200 \times 10^9/\mathrm{L}$)', lw=1.2)

# Overlay Isolation Forest / LOF multi-parametric outlier shocks
anom_mask = df_hemo['is_anomaly_iso'].astype(bool)
anom_y = np.maximum.reduce([hb_norm[anom_mask], anc_norm[anom_mask], plt_norm[anom_mask]])
ax.scatter(
    dates[anom_mask], anom_y,
    marker='D', s=32, color='#d7191c', edgecolor='black', linewidth=0.7,
    zorder=5, label='Outlier Shocks (Isolation Forest)'
)

# Annotate key acute shocks cleanly away from regime badges
for _, row in df_hemo[anom_mask].iterrows():
    d_tx = int(row['days_from_transplant'])
    y_val = max(row['hemoglobina'] / 15.0, row['neutrofils'] / 5.0, row['plaquetes'] / 200.0)
    if d_tx == 60:
        ax.annotate(
            'G-CSF/CsA (+60d)', (row['date'], y_val),
            xytext=(24, 14), textcoords='offset points',
            fontsize=6.3, fontweight='bold', color='#a50f15',
            arrowprops=dict(arrowstyle='->', color='#a50f15', lw=0.65), zorder=6
        )
    elif d_tx == 705:
        ax.annotate(
            'EBV (+705d)', (row['date'], y_val),
            xytext=(0, 10), textcoords='offset points', ha='center',
            fontsize=6.3, fontweight='bold', color='#a50f15',
            arrowprops=dict(arrowstyle='->', color='#a50f15', lw=0.65), zorder=6
        )

# Changepoint dashed boundaries
for b in bkp_indices[:-1]:
    d = df_hemo.iloc[b-1]['date']
    ax.axvline(d, color='#444444', linestyle='--', lw=0.85, alpha=0.75)

# Badges 1 - 5 using circle boxstyles with robust ASCII digits
badge_nums = ['1', '2', '3', '4', '5']
badge_x = [
    pd.to_datetime('2023-01-15'),  # 1. Baseline
    pd.to_datetime('2023-09-28'),  # 2. Aplasia
    pd.to_datetime('2024-01-20'),  # 3. Engraftment
    pd.to_datetime('2024-08-01'),  # 4. Consolidation
    pd.to_datetime('2026-03-15')   # 5. Homeostasis
]

for i in range(5):
    ax.text(badge_x[i], 3.05, badge_nums[i], ha='center', va='center', fontsize=8.0, fontweight='bold',
            color='#1a1a1a',
            bbox=dict(boxstyle='circle,pad=0.28', facecolor='white', edgecolor='#555555', alpha=0.96, lw=0.8))

ax.xaxis.set_major_locator(mdates.YearLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y'))
ax.set_ylabel(r'Normalized Count ($x / x_{\mathrm{ref}}$)', fontsize=8.5)
ax.set_ylim(-0.05, 3.68)
ax.grid(True, linestyle=':', alpha=0.35)

# Explanatory title & subtitle with perfect alignment
ax.set_title('A. Regimes Discovered by Kernel CPD (ARI = 0.976)\n' +
             '1: Baseline   2: Aplasia   3: Engraftment\n' +
             '4: Consolidation   5: Homeostasis',
             loc='left', fontweight='bold', fontsize=7.2, linespacing=1.25)

ax.legend(loc='upper left', bbox_to_anchor=(0.02, 0.78), framealpha=0.92, fontsize=6.5)

# =========================================================================
# PANEL B: PCA Phase Portrait & Recovery Loop
# =========================================================================
ax_b = axes[1]
scatter = ax_b.scatter(
    df_hemo['pca_1'],
    df_hemo['pca_2'],
    c=df_hemo['kmeans_cluster'],
    cmap='Set2',
    s=34,
    edgecolor='black',
    linewidth=0.5,
    alpha=0.9,
    zorder=3
)

for i in range(len(df_hemo) - 1):
    x1, y1 = df_hemo.loc[i, 'pca_1'], df_hemo.loc[i, 'pca_2']
    x2, y2 = df_hemo.loc[i+1, 'pca_1'], df_hemo.loc[i+1, 'pca_2']
    ax_b.annotate(
        '', xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle='->', color='#555555', lw=0.55, alpha=0.45),
        zorder=2
    )

idx_base = 0
idx_nadir = df_hemo['plaquetes'].idxmin()
idx_engraft = (df_hemo['days_from_transplant'] - 33).abs().idxmin()
idx_final = len(df_hemo) - 1

# Standard ASCII landmark annotations
ax_b.annotate('1. Baseline', (df_hemo.loc[idx_base, 'pca_1'], df_hemo.loc[idx_base, 'pca_2']),
              xytext=(-18, 10), textcoords='offset points', fontsize=6.8, fontweight='bold',
              arrowprops=dict(arrowstyle='->', color='black', lw=0.7))

ax_b.annotate('2. Aplasia', (df_hemo.loc[idx_nadir, 'pca_1'], df_hemo.loc[idx_nadir, 'pca_2']),
              xytext=(-15, -20), textcoords='offset points', fontsize=6.8, fontweight='bold', color='#d7191c', ha='center',
              arrowprops=dict(arrowstyle='->', color='#d7191c', lw=0.7))

ax_b.annotate('3. Engraftment', (df_hemo.loc[idx_engraft, 'pca_1'], df_hemo.loc[idx_engraft, 'pca_2']),
              xytext=(15, -12), textcoords='offset points', fontsize=6.8, fontweight='bold', color='#005a32',
              arrowprops=dict(arrowstyle='->', color='#005a32', lw=0.7))

ax_b.plot(df_hemo.loc[idx_final, 'pca_1'], df_hemo.loc[idx_final, 'pca_2'], marker='*', markersize=12, color='gold', markeredgecolor='black', zorder=5)
ax_b.annotate('4. Homeostasis', (df_hemo.loc[idx_final, 'pca_1'], df_hemo.loc[idx_final, 'pca_2']),
              xytext=(8, 8), textcoords='offset points', fontsize=6.8, fontweight='bold', color='#2b5c8f',
              arrowprops=dict(arrowstyle='->', color='#2b5c8f', lw=0.7))

ax_b.set_xlim(-2.8, 4.3)
ax_b.set_ylim(-2.1, 2.6)
ax_b.set_xlabel('PC1: Marrow Cellularity (50.5%)', fontsize=8.5)
ax_b.set_ylabel('PC2: Lineage Asymmetry (27.8%)', fontsize=8.5)
ax_b.set_title('B. Recovery Loop (PCA & K-Means)', loc='left', fontweight='bold', fontsize=8.8)
ax_b.grid(True, linestyle=':', alpha=0.35)

plt.tight_layout()

# Save
out_dirs = ['paper', '../pet_project/paper']
for d in out_dirs:
    os.makedirs(d, exist_ok=True)
    pdf_path = os.path.join(d, 'fig2_unsupervised_models.pdf')
    png_path = os.path.join(d, 'fig2_unsupervised_models.png')
    plt.savefig(pdf_path, dpi=300)
    plt.savefig(png_path, dpi=300)
    print(f"[✓] Saved {pdf_path} and {png_path}")

plt.close()
