"""
Course-Aligned Data Mining Techniques Validation & Summary.
Author: Jorge Camacho Camacho (Universitat Pompeu Fabra)
Course: Mining of Massive Datasets (Prof. ChaTo / Carlos Castillo)

Computes and verifies:
1. Kernel Change Point Detection (RBF, K=4) vs. Linear L2 Cost baseline (ARI comparison).
2. Outlier Analysis (TT19-TT21 & PS07): Isolation Forest, Local Outlier Factor (LOF),
   Multivariate Mahalanobis Distance, and AR(1) Forecast Residual Shocks.
3. Time Series Analysis, Similarity & Forecasting (TT27-TT29):
   Lag-1/Lag-2 Autocorrelation, AR(1) Forecasting (RMSE/NRMSE), and Dynamic Time Warping (DTW).

Updates data/mining_summary.json with verified course-technique metrics.
"""

import json
import os
import numpy as np
import pandas as pd
import ruptures as rpt
from scipy.spatial.distance import mahalanobis
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler


CORE_FEATURES = ["hemoglobin_hb", "anc_neutrophils", "lymphocytes_abs", "platelets_plt"]


def compute_dtw_distance(s1: np.ndarray, s2: np.ndarray) -> float:
    """Compute Dynamic Time Warping distance via dynamic programming (TT28)."""
    n, m = len(s1), len(s2)
    dtw = np.full((n + 1, m + 1), np.inf)
    dtw[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = abs(s1[i - 1] - s2[j - 1])
            dtw[i, j] = cost + min(dtw[i - 1, j], dtw[i, j - 1], dtw[i - 1, j - 1])
    return float(dtw[n, m])


def main() -> None:
    data_path = "data/analiticas_mined.csv"
    summary_path = "data/mining_summary.json"

    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)

    X = df[CORE_FEATURES].values
    X_std = StandardScaler().fit_transform(X)
    gt = df["clinical_phase_ground_truth"].values

    # -------------------------------------------------------------------------
    # 1. Kernel CPD (RBF) vs. Linear L2 Cost Baseline
    # -------------------------------------------------------------------------
    cpd_results = {}
    for label, kernel in [("rbf", "rbf"), ("linear_l2", "linear")]:
        algo = rpt.KernelCPD(kernel=kernel, min_size=3).fit(X_std)
        bkps = algo.predict(n_bkps=4)
        preds = np.zeros(len(df), dtype=int)
        prev = 0
        for idx, b in enumerate(bkps):
            preds[prev:b] = idx
            prev = b
        ari = float(adjusted_rand_score(gt, preds))
        dates = [df.iloc[b - 1]["date"].strftime("%Y-%m-%d") for b in bkps[:-1]]
        days = [int(df.iloc[b - 1]["days_from_transplant"]) for b in bkps[:-1]]
        cpd_results[label] = {
            "ari": round(ari, 4),
            "dates": dates,
            "days_from_transplant": days,
        }

    print("=== 1. Kernel CPD vs. Linear L2 Cost ===")
    print(f"RBF Kernel CPD (K=4): ARI = {cpd_results['rbf']['ari']:.4f}, breaks = {list(zip(cpd_results['rbf']['dates'], cpd_results['rbf']['days_from_transplant']))}")
    print(f"Linear L2 Cost (K=4): ARI = {cpd_results['linear_l2']['ari']:.4f}, breaks = {list(zip(cpd_results['linear_l2']['dates'], cpd_results['linear_l2']['days_from_transplant']))}")

    # -------------------------------------------------------------------------
    # 2. Outlier Analysis (TT19-TT21 & PS07)
    # -------------------------------------------------------------------------
    iso = IsolationForest(contamination=0.08, random_state=42, n_estimators=150)
    iso_preds = iso.fit_predict(X_std)
    iso_scores = iso.decision_function(X_std)
    is_iso = iso_preds == -1

    lof = LocalOutlierFactor(n_neighbors=8, contamination=0.08)
    lof_preds = lof.fit_predict(X_std)
    is_lof = lof_preds == -1

    consensus_count = int((is_iso == is_lof).sum())
    consensus_pct = round(100.0 * consensus_count / len(df), 2)

    # Multivariate Mahalanobis Distance (TT19)
    cov = np.cov(X_std, rowvar=False)
    inv_cov = np.linalg.inv(cov)
    mean_vec = np.mean(X_std, axis=0)
    m_dist = np.array([mahalanobis(row, mean_vec, inv_cov) for row in X_std])
    df["mahalanobis_dist"] = m_dist

    # AR(1) Forecast Residual Shocks (TT29 + TT19)
    res_z = pd.DataFrame(index=df.index)
    ar1_metrics = {}
    for col in CORE_FEATURES:
        y = df[col].values
        r1 = float(pd.Series(y).autocorr(1))
        r2 = float(pd.Series(y).autocorr(2))
        beta1, beta0 = np.polyfit(y[:-1], y[1:], 1)
        y_pred = beta0 + beta1 * y[:-1]
        rmse = float(np.sqrt(np.mean((y[1:] - y_pred) ** 2)))
        nrmse = float(rmse / (y.max() - y.min()))
        ar1_metrics[col] = {
            "r1": round(r1, 3),
            "r2": round(r2, 3),
            "beta0": round(float(beta0), 3),
            "beta1": round(float(beta1), 3),
            "rmse": round(rmse, 3),
            "nrmse_pct": round(100.0 * nrmse, 1),
        }

        y_prev = np.roll(y, 1)
        y_prev[0] = y[0]
        y_hat = beta0 + beta1 * y_prev
        y_hat[0] = y[0]
        res = y - y_hat
        res_z[col] = (res - res.mean()) / res.std()

    df["ar1_shock_sigma"] = np.sqrt((res_z ** 2).sum(axis=1))

    # Flagged outliers (IF or LOF union for audit)
    outlier_mask = is_iso | is_lof
    outlier_rows = []
    for idx, row in df[outlier_mask].sort_values("days_from_transplant").iterrows():
        outlier_rows.append({
            "date": row["date"].strftime("%Y-%m-%d"),
            "days_from_transplant": int(row["days_from_transplant"]),
            "hb": round(float(row["hemoglobin_hb"]), 1),
            "anc": round(float(row["anc_neutrophils"]), 1),
            "lymph": round(float(row["lymphocytes_abs"]), 1),
            "plt": round(float(row["platelets_plt"]), 1),
            "is_if": bool(is_iso[idx]),
            "is_lof": bool(is_lof[idx]),
            "iso_score": round(float(iso_scores[idx]), 4),
            "mahalanobis": round(float(row["mahalanobis_dist"]), 2),
            "ar1_shock_sigma": round(float(row["ar1_shock_sigma"]), 2),
        })

    print("\n=== 2. Outlier Analysis (TT19-TT21 & PS07) ===")
    print(f"IF anomalies: {int(is_iso.sum())}, LOF anomalies: {int(is_lof.sum())}, Consensus: {consensus_count}/{len(df)} ({consensus_pct}%)")
    for r in outlier_rows:
        print(f"  Day {r['days_from_transplant']:+4d} ({r['date']}): IF={r['is_if']}, LOF={r['is_lof']}, D_M={r['mahalanobis']:.2f}, AR1_shock={r['ar1_shock_sigma']:.2f} | Hb={r['hb']}, ANC={r['anc']}, Lym={r['lymph']}, PLT={r['plt']}")

    # -------------------------------------------------------------------------
    # 3. Time Series Similarity & Forecasting (TT28-TT29)
    # -------------------------------------------------------------------------
    post = df[df["days_from_transplant"] >= 0].sort_values("days_from_transplant").reset_index(drop=True)
    norm_anc = (post["anc_neutrophils"] / 2.0).clip(0, 1.2).values
    norm_plt = (post["platelets_plt"] / 140.0).clip(0, 1.2).values
    norm_hb = (post["hemoglobin_hb"] / 13.0).clip(0, 1.2).values

    dtw_metrics = {
        "anc_vs_hb": round(compute_dtw_distance(norm_anc, norm_hb), 2),
        "anc_vs_plt": round(compute_dtw_distance(norm_anc, norm_plt), 2),
        "plt_vs_hb": round(compute_dtw_distance(norm_plt, norm_hb), 2),
    }

    print("\n=== 3. Time Series Autocorrelation, AR(1) & DTW (TT28-TT29) ===")
    for col, m in ar1_metrics.items():
        print(f"  {col:16s}: r1={m['r1']:.3f}, r2={m['r2']:.3f}, beta1={m['beta1']:.3f}, RMSE={m['rmse']:.2f} (NRMSE={m['nrmse_pct']}%)")
    print(f"  DTW distances (post-HSCT): ANC vs Hb = {dtw_metrics['anc_vs_hb']}, ANC vs PLT = {dtw_metrics['anc_vs_plt']}, PLT vs Hb = {dtw_metrics['plt_vs_hb']}")

    # Update mining_summary.json
    if os.path.exists(summary_path):
        with open(summary_path, "r", encoding="utf-8") as f:
            summary = json.load(f)
    else:
        summary = {}

    summary["changepoints_comparison"] = cpd_results
    summary["anomaly_detection"] = {
        "isolation_forest_count": int(is_iso.sum()),
        "lof_count": int(is_lof.sum()),
        "if_lof_agreement_count": consensus_count,
        "if_lof_agreement_pct": consensus_pct,
        "flagged_observations": outlier_rows,
    }
    summary["time_series_course_techniques"] = {
        "autocorrelation_and_ar1": ar1_metrics,
        "dtw_post_hsct": dtw_metrics,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[✓] Updated {summary_path}")


if __name__ == "__main__":
    main()
