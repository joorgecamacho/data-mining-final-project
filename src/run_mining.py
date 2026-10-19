"""
Data Mining & Longitudinal Analysis of Hematopoietic Reconstitution.
Author: Jorge Camacho Camacho (Universitat Pompeu Fabra)
Course: Mining of Massive Datasets (Prof. ChaTo / Carlos Castillo)

Implements:
1. Unsupervised Changepoint Detection (PELT / KernelCPD with RBF kernel).
2. Dimensionality Reduction (PCA) and Temporal Clustering (K-Means / GMM).
3. Cross-Lineage Dynamic Lag & Reconstitution Kinetics (Myeloid vs. Megakaryocyte vs. Erythroid).
4. Multi-modal Anomaly Detection (Isolation Forest & Local Outlier Factor).
"""

import json
import os
import argparse
from typing import Dict, Any, Tuple
import pandas as pd
import numpy as np
import ruptures as rpt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.metrics import silhouette_score, davies_bouldin_score, adjusted_rand_score


TRANSPLANT_DATE = pd.to_datetime("2023-11-20")


def load_and_preprocess(csv_path: str = "data/analiticas.csv") -> pd.DataFrame:
    """Load and prepare hemogram observations for unsupervised modeling."""
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    # Filter valid hemogram days
    df_hemo = df.dropna(subset=["hemoglobin_hb", "anc_neutrophils", "platelets_plt"]).copy()
    df_hemo = df_hemo.sort_values("date").reset_index(drop=True)
    return df_hemo


def run_changepoint_detection(df: pd.DataFrame) -> Tuple[np.ndarray, list, Dict[str, Any]]:  # AI (edited): KernelCPD implementation
    """
    Unsupervised structural break discovery using KernelCPD with radial basis function (RBF).
    Identifies major biological state transitions across the 4-year trajectory.
    """
    features = ["hemoglobin_hb", "anc_neutrophils", "lymphocytes_abs", "platelets_plt"]
    X = df[features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Kernel Change Point Detection
    # Evaluates kernel cost to detect non-linear distribution shifts
    algo = rpt.KernelCPD(kernel="rbf", min_size=3).fit(X_scaled)
    # Search for 4 major regime shifts (5 distinct phases)
    n_bkps = 4
    bkp_indices = algo.predict(n_bkps=n_bkps)

    changepoint_dates = [df.iloc[b - 1]["date"].strftime("%Y-%m-%d") for b in bkp_indices[:-1]]
    changepoint_days = [int(df.iloc[b - 1]["days_from_transplant"]) for b in bkp_indices[:-1]]

    # Map detected phases to time ranges
    phases = []
    prev_idx = 0
    phase_names = [
        "Phase 1: Pre-morbid / Early Aplasia",
        "Phase 2: Severe Pancytopenia & Pre-HSCT",
        "Phase 3: Acute Engraftment & Marrow Sprout",
        "Phase 4: Intermediate Consolidation",
        "Phase 5: Full Donor Homeostasis",
    ]
    for i, b in enumerate(bkp_indices):
        seg = df.iloc[prev_idx:b]
        phases.append({
            "phase_name": phase_names[i] if i < len(phase_names) else f"Phase {i+1}",
            "start_date": seg["date"].min().strftime("%Y-%m-%d"),
            "end_date": seg["date"].max().strftime("%Y-%m-%d"),
            "num_observations": len(seg),
            "mean_hb": round(float(seg["hemoglobin_hb"].mean()), 2),
            "mean_anc": round(float(seg["anc_neutrophils"].mean()), 2),
            "mean_plt": round(float(seg["platelets_plt"].mean()), 1),
            "mean_lymph": round(float(seg["lymphocytes_abs"].mean()), 2),
        })
        prev_idx = b

    metrics = {
        "n_changepoints": n_bkps,
        "changepoint_dates": changepoint_dates,
        "changepoint_days_from_transplant": changepoint_days,
        "phases": phases,
    }
    return X_scaled, bkp_indices, metrics


def run_pca_and_clustering(df: pd.DataFrame, X_scaled: np.ndarray) -> Dict[str, Any]:  # AI: PCA and clustering pipeline
    """
    Dimensionality reduction (PCA) and clustering into distinct hematological regimes.
    Captures variance along reconstitution trajectories.
    """
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    df["pca_1"] = X_pca[:, 0]
    df["pca_2"] = X_pca[:, 1]

    # Cluster using KMeans (k=4 corresponding to clinically meaningful states)
    km = KMeans(n_clusters=4, random_state=42, n_init=15)
    cluster_labels = km.fit_predict(X_pca)
    df["kmeans_cluster"] = cluster_labels

    # Also fit Gaussian Mixture Model (GMM)
    gmm = GaussianMixture(n_components=4, random_state=42)
    gmm_labels = gmm.fit_predict(X_pca)
    df["gmm_cluster"] = gmm_labels

    sil_score = silhouette_score(X_pca, cluster_labels)
    db_score = davies_bouldin_score(X_pca, cluster_labels)

    # Feature loadings on PCs
    features = ["hemoglobin_hb", "anc_neutrophils", "lymphocytes_abs", "platelets_plt"]
    loadings = {
        "pc1": {feat: round(float(pca.components_[0, idx]), 3) for idx, feat in enumerate(features)},
        "pc2": {feat: round(float(pca.components_[1, idx]), 3) for idx, feat in enumerate(features)},
        "explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "cumulative_variance": round(float(np.sum(pca.explained_variance_ratio_)), 4),
        "silhouette_score": round(float(sil_score), 4),
        "davies_bouldin_score": round(float(db_score), 4),
    }
    return loadings


def run_lineage_kinetics(df: pd.DataFrame) -> Dict[str, Any]:  # AI (edited): EBMT kinetic lag quantification
    """
    Quantify reconstitution lag and kinetics across myeloid, megakaryocytic, and erythroid branches.
    Computes time-to-threshold from transplant Day 0 and cross-correlations.
    """
    post = df[df["days_from_transplant"] >= 0].copy().sort_values("days_from_transplant")

    # Time-to-threshold calculations (EBMT criteria)
    def days_to_reach(col: str, threshold: float) -> Optional[int]:
        reached = post[post[col] >= threshold]
        if not reached.empty:
            return int(reached.iloc[0]["days_from_transplant"])
        return None

    kinetics = {
        # Neutrophil engraftment milestones
        "days_to_anc_0_5": days_to_reach("anc_neutrophils", 0.5),   # Standard EBMT engraftment definition
        "days_to_anc_1_0": days_to_reach("anc_neutrophils", 1.0),
        "days_to_anc_2_0_normal": days_to_reach("anc_neutrophils", 2.0),
        # Platelet engraftment milestones
        "days_to_plt_20": days_to_reach("platelets_plt", 20.0),    # Transfusion independence threshold
        "days_to_plt_50": days_to_reach("platelets_plt", 50.0),    # Hemostatic safety threshold
        "days_to_plt_100": days_to_reach("platelets_plt", 100.0),
        "days_to_plt_140_normal": days_to_reach("platelets_plt", 140.0),
        # Hemoglobin recovery milestones
        "days_to_hb_8_0": days_to_reach("hemoglobin_hb", 8.0),
        "days_to_hb_10_0": days_to_reach("hemoglobin_hb", 10.0),
        "days_to_hb_12_0": days_to_reach("hemoglobin_hb", 12.0),
        "days_to_hb_13_0_normal": days_to_reach("hemoglobin_hb", 13.0),
        # Lymphocyte recovery milestones
        "days_to_lymph_0_5": days_to_reach("lymphocytes_abs", 0.5),
        "days_to_lymph_1_2_normal": days_to_reach("lymphocytes_abs", 1.2),
    }

    # Cross-lineage correlation matrix
    corr_cols = ["hemoglobin_hb", "anc_neutrophils", "lymphocytes_abs", "platelets_plt"]
    corr_mat = df[corr_cols].corr().to_dict()

    return {"kinetics": kinetics, "correlation_matrix": corr_mat}


def run_anomaly_detection(df: pd.DataFrame, X_scaled: np.ndarray) -> pd.DataFrame:  # AI: Isolation Forest & LOF
    """
    Detect multi-parametric hematological anomalies using Isolation Forest and LOF.
    Flags acute infections, drug toxicity spikes, and unexpected cytopenias.
    """
    # Isolation Forest
    iso = IsolationForest(contamination=0.08, random_state=42, n_estimators=150)
    iso_preds = iso.fit_predict(X_scaled)
    iso_scores = iso.decision_function(X_scaled)
    df["is_anomaly_iso"] = (iso_preds == -1)
    df["anomaly_score_iso"] = iso_scores

    # Local Outlier Factor
    lof = LocalOutlierFactor(n_neighbors=8, contamination=0.08)
    lof_preds = lof.fit_predict(X_scaled)
    df["is_anomaly_lof"] = (lof_preds == -1)

    return df


def execute_pipeline(data_path: str = "data/analiticas.csv", output_dir: str = "data") -> None:
    """Execute all mining tasks, exporting enriched dataset and JSON report."""
    print("[*] Starting Post-Transplant Data Mining Analysis...")
    df = load_and_preprocess(data_path)
    print(f"    - Loaded {len(df)} hemogram records across timeline.")

    # 1. Changepoints
    X_scaled, bkp_indices, cpd_metrics = run_changepoint_detection(df)
    print(f"[+] Changepoint Detection completed: {len(cpd_metrics['changepoint_dates'])} transition dates identified:")
    for dt, day in zip(cpd_metrics["changepoint_dates"], cpd_metrics["changepoint_days_from_transplant"]):
        print(f"      * Date: {dt} (Day {day:+d})")

    # 2. PCA & Clustering
    pca_metrics = run_pca_and_clustering(df, X_scaled)
    print(f"[+] PCA & Clustering completed:")
    print(f"      * PC1 Variance: {pca_metrics['explained_variance_ratio'][0]:.1%}")
    print(f"      * PC2 Variance: {pca_metrics['explained_variance_ratio'][1]:.1%}")
    print(f"      * Total Variance Explained: {pca_metrics['cumulative_variance']:.1%}")
    print(f"      * Silhouette Score: {pca_metrics['silhouette_score']:.3f}")

    # 3. Lineage Kinetics
    kinetics_metrics = run_lineage_kinetics(df)
    k = kinetics_metrics["kinetics"]
    print(f"[+] Tri-lineage Reconstitution Kinetics:")
    print(f"      * Neutrophil Engraftment (ANC >= 0.5): Day {k['days_to_anc_0_5']:+d}")
    print(f"      * Neutrophil Normalization (ANC >= 2.0): Day {k['days_to_anc_2_0_normal']:+d}")
    print(f"      * Platelet Engraftment (PLT >= 20): Day {k['days_to_plt_20']:+d}")
    print(f"      * Platelet Normalization (PLT >= 140): Day {k['days_to_plt_140_normal']:+d}")
    print(f"      * Hemoglobin Normalization (Hb >= 13.0): Day {k['days_to_hb_13_0_normal']:+d}")
    print(f"      * Lymphocyte Normalization (Lymph >= 1.2): Day {k['days_to_lymph_1_2_normal']:+d}")

    # 4. Anomaly Detection
    df = run_anomaly_detection(df, X_scaled)
    n_anom = df["is_anomaly_iso"].sum()
    print(f"[+] Anomaly Detection: {n_anom} anomalous observations detected.")

    # Save enriched dataset
    enriched_csv = os.path.join(output_dir, "analiticas_mined.csv")
    df.to_csv(enriched_csv, index=False)
    print(f"[+] Saved enriched dataset: {enriched_csv}")

    # Export full metrics summary to JSON
    summary = {
        "changepoint_detection": cpd_metrics,
        "pca_and_clustering": pca_metrics,
        "lineage_kinetics": kinetics_metrics,
        "anomalies_detected": int(n_anom),
        "total_observations": len(df),
    }
    summary_path = os.path.join(output_dir, "mining_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[+] Saved analysis summary: {summary_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Data Mining Pipeline")
    parser.add_argument("--data_path", type=str, default="data/analiticas.csv")
    parser.add_argument("--output_dir", type=str, default="data")
    args = parser.parse_args()
    execute_pipeline(data_path=args.data_path, output_dir=args.output_dir)
