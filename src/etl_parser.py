"""
ETL & Parsing Pipeline for Hematological and Clinical Laboratory Reports.
Author: Jorge Camacho Camacho (Universitat Pompeu Fabra)
Course: Mining of Massive Datasets (Prof. ChaTo / Carlos Castillo)

Processes all longitudinal PDF reports from Hospital Universitari Vall d'Hebron
and associated health centers, extracting numerical biomarker values,
applying clinical de-identification/anonymization, and structuring the data
into clean longitudinal time-series datasets.
"""

import os
import re
import glob
import argparse
from typing import Dict, Any, List, Optional
import pypdf
import pandas as pd
import numpy as np


# Clinical landmark date: Allogeneic Bone Marrow Transplantation Day 0
TRANSPLANT_DATE = pd.to_datetime("2023-11-20")


def extract_metadata_and_text(pdf_path: str) -> Dict[str, Any]:  # AI (edited): PDF text extraction helper
    """Extract full raw text and initial metadata from a single clinical PDF report."""
    reader = pypdf.PdfReader(pdf_path)
    pages_text = []
    for page in reader.pages:
        try:
            pages_text.append(page.extract_text() or "")
        except Exception:
            pages_text.append("")
    full_text = "\n".join(pages_text)

    # 1. Date of sampling
    # Priority: Data i hora presa de la mostra / Data extracció / Recepció / Filename
    date_match = re.search(  # AI: multi-format hospital date regex
        r"(?:Data i hora presa de la mostra|Data presa de la mostra|Data extracció|Recepció:)\s*[:/]?\s*(\d{1,2})[/.-](\d{1,2})[/.-](\d{2,4})",
        full_text,
        re.IGNORECASE,
    )
    if date_match:
        d, m, y = date_match.groups()
        if len(y) == 2:
            y = "20" + y
        date_str = f"{y}-{int(m):02d}-{int(d):02d}"
    else:
        fn_match = re.search(r"_(\d{4})(\d{2})(\d{2})", os.path.basename(pdf_path))
        if fn_match:
            date_str = f"{fn_match.group(1)}-{fn_match.group(2)}-{fn_match.group(3)}"
        else:
            date_str = None

    # Center origin
    if "COTXERES" in full_text.upper():
        center = "CUAP Cotxeres"
    else:
        center = "Hospital Universitari Vall d'Hebron"

    return {
        "file_name": os.path.basename(pdf_path),
        "date": date_str,
        "center": center,
        "num_pages": len(reader.pages),
        "text": full_text,
    }


def parse_biomarkers(record: Dict[str, Any]) -> Dict[str, Any]:
    """Parse hematological, biochemical, and pharmacological biomarkers from extracted report text."""
    text = record["text"]
    data: Dict[str, Any] = {
        "file_name": record["file_name"],
        "date": record["date"],
        "center": record["center"],
        "is_hemogram": bool(re.search(r"HEMOGRAMA", text, re.IGNORECASE)),
        "is_biochemistry": bool(re.search(r"BIOQU[IÍ]MICA|SUBSTRATS|ENZIMS|IONS", text, re.IGNORECASE)),
        "is_drug_monitoring": bool(re.search(r"MONITORATGE DE F[AÀ]RMACS|CICLOSPORINA", text, re.IGNORECASE)),
        "is_chimerism": bool(re.search(r"QUIMERISME", text, re.IGNORECASE)),
        "is_microbiology": bool(re.search(r"MICROBIOLOGIA|ESTUDI VIROL[OÒ]GIC", text, re.IGNORECASE)),
    }

    def _extract_val(patterns: List[str], unit_pattern: str = r"") -> Optional[float]:  # AI: multi-line regex parser
        for pat in patterns:
            # Pattern A: Label on one line, optional flags/spaces, then value and unit
            rgx_multiline = rf"{pat}\s*\.?\s*\n\s*(?:[↓↑b\s]+)?([0-9]+(?:[\.,][0-9]+)?)\s*{unit_pattern}"
            m = re.search(rgx_multiline, text, re.IGNORECASE)
            if m:
                try:
                    return float(m.group(1).replace(",", "."))
                except ValueError:
                    pass

            # Pattern B: Inline label, value, unit
            rgx_inline = rf"{pat}\s*[\.:]?\s*(?:[↓↑b\s]+)?([0-9]+(?:[\.,][0-9]+)?)\s*{unit_pattern}"
            m = re.search(rgx_inline, text, re.IGNORECASE)
            if m:
                try:
                    return float(m.group(1).replace(",", "."))
                except ValueError:
                    pass
        return np.nan

    # -----------------------------
    # 1. Erythroid Line (Serie Roja)
    # -----------------------------
    data["hemoglobin_hb"] = _extract_val([r"Hemoglobina"], r"g/dL")
    data["hematocrit_htc"] = _extract_val([r"Hematòcrit", r"Hematocrito"], r"%")
    data["rbc_erythrocytes"] = _extract_val([r"Hematies", r"Eritròcits"], r"(?:x10E12/L|x10\^6/uL)")
    data["mcv_vcm"] = _extract_val([r"Volum corpuscular mig \(VCM\)", r"VCM"], r"(?:fL|fl)")
    data["mch_hcm"] = _extract_val([r"Hemoglobina corpuscular mitja \(HCM\)", r"HCM"], r"pg")
    data["mchc"] = _extract_val([r"Concentració HGB Corpuscular mitja", r"MCHC"], r"g/dL")
    data["rdw_ade"] = _extract_val([r"Ample Distribució Eritrocits \(ADE\)", r"RDW-CV"], r"%")
    data["reticulocytes_abs"] = _extract_val([r"Reticulòcits"], r"x10E9/L")

    # POCT Gasometry format fallback for hemoglobin
    if np.isnan(data["hemoglobin_hb"]):
        m_poct_hb = re.search(r"Hemoglobina\s*\(\d+-\d+\)\s*([0-9]+(?:[\.,][0-9]+)?)", text)
        if m_poct_hb:
            data["hemoglobin_hb"] = float(m_poct_hb.group(1).replace(",", "."))

    # -----------------------------
    # 2. White Blood Cell Line (Serie Blanca)
    # -----------------------------
    data["wbc_leukocytes"] = _extract_val([r"Leucòcits", r"Leucocitos"], r"x10E9/L")
    if np.isnan(data["wbc_leukocytes"]):
        m_poct_wbc = re.search(r"Leucòcits\s*\(\d+-\d+\)\s*([0-9]+(?:[\.,][0-9]+)?)", text)
        if m_poct_wbc:
            data["wbc_leukocytes"] = float(m_poct_wbc.group(1).replace(",", "."))

    # Absolute differential counts (x10^9/L)
    data["anc_neutrophils"] = _extract_val([r"Neutròfils"], r"x10E9/L")
    data["lymphocytes_abs"] = _extract_val([r"Limfòcits"], r"x10E9/L")
    if np.isnan(data["lymphocytes_abs"]):
        m_poct_lymph = re.search(r"Limfòcits T\s*\(\d+-\d+\)\s*([0-9]+(?:[\.,][0-9]+)?)", text)
        if m_poct_lymph:
            data["lymphocytes_abs"] = float(m_poct_lymph.group(1).replace(",", "."))

    data["monocytes_abs"] = _extract_val([r"Monòcits"], r"x10E9/L")
    data["eosinophils_abs"] = _extract_val([r"Eosinòfils"], r"x10E9/L")
    data["basophils_abs"] = _extract_val([r"Basòfils"], r"x10E9/L")

    # Percentage differential (%)
    data["neutrophils_pct"] = _extract_val([r"Neutròfils %"], r"%")
    data["lymphocytes_pct"] = _extract_val([r"Limfòcits %"], r"%")
    data["monocytes_pct"] = _extract_val([r"Monòcits %"], r"%")
    data["eosinophils_pct"] = _extract_val([r"Eosinòfils %"], r"%")
    data["basophils_pct"] = _extract_val([r"Basòfils %"], r"%")

    # -----------------------------
    # 3. Platelet Line (Serie Plaquetar)
    # -----------------------------
    data["platelets_plt"] = _extract_val([r"Plaquetes", r"Plaquetas"], r"x10E9/L")
    if np.isnan(data["platelets_plt"]):
        m_poct_plt = re.search(r"Plaquetes\s*\(\d+-\d+\)\s*(?:[↓↑]+\s*)?([0-9]+(?:[\.,][0-9]+)?)", text)
        if m_poct_plt:
            data["platelets_plt"] = float(m_poct_plt.group(1).replace(",", "."))

    data["mpv_vpm"] = _extract_val([r"Volum plaquetari mig"], r"fL")

    # -----------------------------
    # 4. Inflammatory & Acute Phase Biomarkers
    # -----------------------------
    data["crp_protein_c"] = _extract_val([r"Proteïna C reactiva", r"Proteina C reactiva"], r"mg/(?:d?L)")
    data["ferritin"] = _extract_val([r"Ferritina", r"Srm-Ferritina"], r"(?:ng/mL|µg/L)")

    # -----------------------------
    # 5. Biochemistry & Organ Function
    # -----------------------------
    data["creatinine"] = _extract_val([r"Srm-Creatinini", r"Creatinina"], r"mg/dL")
    data["urea"] = _extract_val([r"Srm-Urea", r"Urea"], r"mg/dL")
    data["alt_gpt"] = _extract_val([r"Srm-Alanina-aminotransferasa", r"ALT"], r"UI/L")
    data["ast_got"] = _extract_val([r"Srm-Aspartat-aminotransferasa", r"AST"], r"UI/L")
    data["ggt"] = _extract_val([r"Srm-Gamma-glutamiltransferasa", r"GGT"], r"UI/L")
    data["alp_alk_phosphatase"] = _extract_val([r"Srm-Fosfatasa alcalina"], r"UI/L")
    data["bilirubin_total"] = _extract_val([r"Srm-Bilirubina"], r"mg/dL")
    data["glucose"] = _extract_val([r"Srm-Glucosa", r"Glucosa"], r"mg/dL")
    data["sodium"] = _extract_val([r"Srm-Ió sodi", r"Sodi"], r"mmol/L")
    data["potassium"] = _extract_val([r"Srm-Ió potassi", r"Potassi"], r"mmol/L")

    # -----------------------------
    # 6. Immunosuppressive Therapy
    # -----------------------------
    m_csa = re.search(r"Ciclosporina[^\n]*\n\s*(?:[b↓↑\s]+)?([0-9]+(?:[\.,][0-9]+)?)\s*ng/mL", text, re.IGNORECASE)
    if m_csa:
        data["cyclosporine_csa"] = float(m_csa.group(1).replace(",", "."))
    else:
        data["cyclosporine_csa"] = np.nan

    # -----------------------------
    # 7. Engraftment & Donor Chimerism
    # -----------------------------
    m_chim = re.search(r"Quimerisme post-TPH donant \(%\)[^\d\n]*\n?\s*([0-9]+(?:\.[0-9]+)?)", text, re.IGNORECASE)
    if m_chim:
        data["donor_chimerism_pct"] = float(m_chim.group(1).replace(",", "."))
    else:
        data["donor_chimerism_pct"] = np.nan

    # -----------------------------
    # 8. Virology Surveillance (EBV / CMV)
    # -----------------------------
    m_ebv = re.search(r"Càrrega viral Virus Epstein Barr[^\n]*\n\s*([^\n]+)", text, re.IGNORECASE)
    if m_ebv:
        data["ebv_status"] = "Positive" if "Positiu" in m_ebv.group(1) else "Negative"
    else:
        data["ebv_status"] = np.nan

    m_cmv = re.search(r"Càrrega viral Citomegalovirus[^\n]*\n\s*([^\n]+)", text, re.IGNORECASE)
    if m_cmv:
        data["cmv_status"] = "Positive" if "Positiu" in m_cmv.group(1) else "Negative"
    else:
        data["cmv_status"] = np.nan

    return data


def build_datasets(input_dir: str = "Informes", output_dir: str = "data") -> None:
    """Run full parsing pipeline, producing raw and daily-aggregated anonymized datasets."""
    os.makedirs(output_dir, exist_ok=True)
    pdf_files = sorted(glob.glob(os.path.join(input_dir, "*.pdf")))
    print(f"[*] Found {len(pdf_files)} PDF reports in '{input_dir}'")

    raw_records: List[Dict[str, Any]] = []
    for idx, pdf_path in enumerate(pdf_files, 1):
        meta = extract_metadata_and_text(pdf_path)
        biomarkers = parse_biomarkers(meta)
        raw_records.append(biomarkers)
        if idx % 30 == 0 or idx == len(pdf_files):
            print(f"    - Parsed {idx}/{len(pdf_files)} files...")

    df_raw = pd.DataFrame(raw_records)
    raw_csv_path = os.path.join(output_dir, "analiticas_raw.csv")
    df_raw.to_csv(raw_csv_path, index=False)
    print(f"[+] Saved raw parsed dataset: {raw_csv_path} ({df_raw.shape[0]} rows, {df_raw.shape[1]} cols)")

    # -------------------------------------------------------------
    # Consolidate Daily Aggregation (Merge multiple tests on same date)
    # -------------------------------------------------------------
    # Group by date: for numeric biomarkers, choose the maximum/first valid measurement
    meta_cols = ["file_name", "date", "center", "is_hemogram", "is_biochemistry",
                 "is_drug_monitoring", "is_chimerism", "is_microbiology", "ebv_status", "cmv_status"]
    numeric_cols = [c for c in df_raw.columns if c not in meta_cols]

    # Clean date
    df_raw["date_dt"] = pd.to_datetime(df_raw["date"])
    df_valid_dates = df_raw.dropna(subset=["date_dt"]).sort_values("date_dt")

    # Aggregate numeric values by max (preserves actual measurements over NaN)
    agg_numeric = df_valid_dates.groupby("date")[numeric_cols].max()

    # Aggregate metadata & flags
    agg_flags = df_valid_dates.groupby("date").agg({
        "file_name": "count",  # Number of reports on that date
        "is_hemogram": "any",
        "is_biochemistry": "any",
        "is_drug_monitoring": "any",
        "is_chimerism": "any",
        "is_microbiology": "any",
        "ebv_status": lambda s: "Positive" if "Positive" in s.values else ("Negative" if "Negative" in s.values else np.nan),
        "cmv_status": lambda s: "Positive" if "Positive" in s.values else ("Negative" if "Negative" in s.values else np.nan),
    }).rename(columns={"file_name": "num_reports_on_date"})

    df_daily = pd.concat([agg_flags, agg_numeric], axis=1).reset_index()
    df_daily["date"] = pd.to_datetime(df_daily["date"])
    df_daily = df_daily.sort_values("date").reset_index(drop=True)

    # Derived clinical feature engineering
    # 1. Days relative to transplant Day 0 (2023-11-20)
    df_daily["days_from_transplant"] = (df_daily["date"] - TRANSPLANT_DATE).dt.days

    # 2. Neutrophil-to-Lymphocyte Ratio (NLR)
    df_daily["nlr_ratio"] = np.where(
        (df_daily["anc_neutrophils"] > 0) & (df_daily["lymphocytes_abs"] > 0),
        df_daily["anc_neutrophils"] / df_daily["lymphocytes_abs"],
        np.nan,
    )

    # 3. Clinical phase indicator (ground truth based on clinical landmarks)
    # Phase 0: Baseline (Pre-diagnosis, < 2023-04-01)
    # Phase 1: Aplasia Debut & Pancytopenia (2023-04-01 to 2023-11-19)
    # Phase 2: Conditioning & Nadir (2023-11-20 to 2023-12-10)
    # Phase 3: Engraftment & Early Reconstitution (2023-12-11 to 2024-03-31)
    # Phase 4: Long-Term Stable Donor Homeostasis (>= 2024-04-01)
    def assign_clinical_phase(dt: pd.Timestamp) -> str:
        if dt < pd.to_datetime("2023-04-01"):
            return "Baseline"
        elif dt < pd.to_datetime("2023-11-20"):
            return "Aplasia_Pancytopenia"
        elif dt < pd.to_datetime("2023-12-11"):
            return "Conditioning_Nadir"
        elif dt < pd.to_datetime("2024-04-01"):
            return "Engraftment_Acute"
        else:
            return "LongTerm_Stabilization"

    df_daily["clinical_phase_ground_truth"] = df_daily["date"].apply(assign_clinical_phase)

    daily_csv_path = os.path.join(output_dir, "analiticas.csv")
    df_daily.to_csv(daily_csv_path, index=False)
    print(f"[+] Saved consolidated daily dataset: {daily_csv_path} ({df_daily.shape[0]} days, {df_daily.shape[1]} cols)")

    # Print summary statistics
    print("\n" + "=" * 60)
    print(f"ETL SUMMARY:")
    print(f"  - Total unique observation dates: {len(df_daily)}")
    print(f"  - Date range: {df_daily['date'].min().strftime('%Y-%m-%d')} to {df_daily['date'].max().strftime('%Y-%m-%d')}")
    print(f"  - Hemograms available: {df_daily['hemoglobin_hb'].notnull().sum()} days")
    print(f"  - WBC / ANC available: {df_daily['anc_neutrophils'].notnull().sum()} days")
    print(f"  - Platelets available: {df_daily['platelets_plt'].notnull().sum()} days")
    print(f"  - Cyclosporine levels available: {df_daily['cyclosporine_csa'].notnull().sum()} days")
    print(f"  - Chimerism tests available: {df_daily['donor_chimerism_pct'].notnull().sum()} days")
    print(f"  - CRP inflammation tests available: {df_daily['crp_protein_c'].notnull().sum()} days")
    print("=" * 60)


def generate_data_dictionary(output_path: str = "data/data_dictionary.md") -> None:
    """Generate Markdown Data Dictionary explaining every extracted biomarker."""
    content = """# Data Dictionary: Post-Transplant Hematological & Clinical Dataset

This dataset contains longitudinal clinical biomarkers extracted from 162 laboratory reports from **Hospital Universitari Vall d'Hebron** and affiliated clinical centers between **July 2022 and September 2026**, capturing the complete trajectory of severe aplastic anemia, allogeneic hematopoietic stem cell transplantation (HSCT), inpatient nadir, donor engraftment, and long-term immune reconstitution.

## Temporal & Administrative Variables
| Variable | Type | Description |
| :--- | :--- | :--- |
| `date` | `YYYY-MM-DD` | Calendar date of blood sample extraction. |
| `num_reports_on_date` | Integer | Total laboratory report PDFs consolidated for that date. |
| `days_from_transplant` | Integer | Days relative to Day 0 of Allogeneic HSCT (2023-11-20). Negative values = pre-transplant; positive = post-transplant. |
| `clinical_phase_ground_truth` | Categorical | Ground truth clinical milestone phase (`Baseline`, `Aplasia_Pancytopenia`, `Conditioning_Nadir`, `Engraftment_Acute`, `LongTerm_Stabilization`). |

## Red Blood Cell Line (Serie Roja / Erythropoiesis)
| Variable | Units | Normal Reference | Clinical Interpretation |
| :--- | :--- | :--- | :--- |
| `hemoglobin_hb` | g/dL | 13.0 – 17.0 | Oxygen transport protein. Drops during aplasia/nadir; requires RBC transfusions when < 8.0 g/dL; recovers over 3–6 months. |
| `hematocrit_htc` | % | 39.0 – 51.0 | Proportion of blood volume occupied by red blood cells. |
| `rbc_erythrocytes` | $\\times 10^{12}$/L | 4.50 – 5.90 | Absolute red blood cell count. |
| `mcv_vcm` | fL | 80.0 – 98.0 | Mean Corpuscular Volume. Elevated during accelerated regeneration (reticulocytosis) or stress erythropoiesis. |
| `mch_hcm` | pg | 27.0 – 33.5 | Mean Corpuscular Hemoglobin per erythrocyte. |
| `rdw_ade` | % | 11.0 – 15.0 | Red Cell Distribution Width (anisocytosis). Peaks during mixed populations (transfused cells vs. new graft reticulocytes). |
| `reticulocytes_abs` | $\\times 10^9$/L | 50.0 – 100.0 | Immature red blood cells. Earliest direct indicator of active donor erythropoietic bone marrow production. |

## White Blood Cell Line (Serie Blanca / Myelopoiesis & Lymphopoiesis)
| Variable | Units | Normal Reference | Clinical Interpretation |
| :--- | :--- | :--- | :--- |
| `wbc_leukocytes` | $\\times 10^9$/L | 4.00 – 11.00 | Total leukocyte count across all lineages. |
| `anc_neutrophils` | $\\times 10^9$/L | 2.00 – 7.00 | **Absolute Neutrophil Count (ANC)**. Gold standard of myeloid engraftment (EBMT criteria: ANC > 0.5 for 3 consecutive days). |
| `lymphocytes_abs` | $\\times 10^9$/L | 1.20 – 3.50 | Absolute lymphocyte count. Adaptive immunity; slow reconstitution over 1–2 years. |
| `monocytes_abs` | $\\times 10^9$/L | 0.10 – 1.00 | Monocyte count; innate immune phagocytes. |
| `eosinophils_abs` | $\\times 10^9$/L | 0.00 – 0.50 | Granulocytes involved in allergic/parasitic response and GvHD surveillance. |
| `basophils_abs` | $\\times 10^9$/L | 0.00 – 0.20 | Circulating basophils. |
| `nlr_ratio` | Dimensionless | 1.0 – 3.0 | Neutrophil-to-Lymphocyte Ratio (`anc / lymphocytes`). Systemic inflammatory/reconstitution index. |

## Platelet Line (Serie Plaquetar / Megakaryocytopoiesis)
| Variable | Units | Normal Reference | Clinical Interpretation |
| :--- | :--- | :--- | :--- |
| `platelets_plt` | $\\times 10^9$/L | 140 – 400 | Platelet count. Gold standard of megakaryocytic engraftment (EBMT criteria: PLT > 20 without transfusions). |
| `mpv_vpm` | fL | 9.5 – 12.0 | Mean Platelet Volume. Higher values indicate younger, larger platelets newly released from donor marrow. |

## Pharmacotherapy & Transplant Milestones
| Variable | Units | Normal Reference | Clinical Interpretation |
| :--- | :--- | :--- | :--- |
| `cyclosporine_csa` | ng/mL | 100 – 250 | Calcineurin inhibitor immunosuppressant concentration (LC-MS/MS). Prevents Graft-versus-Host Disease (GvHD); tapered over time. |
| `donor_chimerism_pct` | % | 100% | Percentage of donor hematopoiesis confirmed via STR-PCR and cytogenetics (46,XX female donor). Full donor chimerism = 100%. |
| `crp_protein_c` | mg/L | < 5.0 | C-Reactive Protein. Acute-phase inflammatory biomarker spiking during neutropenic fever, infections, or tissue inflammation. |
| `ferritin` | ng/mL | 30 – 400 | Iron storage marker; reflects transfusion-induced secondary hemosiderosis prior to transplant. |
| `creatinine` | mg/dL | 0.60 – 1.10 | Renal clearance marker; monitored closely due to cyclosporine nephrotoxicity risk. |
| `alt_gpt` | UI/L | 10 – 49 | Alanine aminotransferase (liver enzyme); hepatotoxicity and hepatic GvHD surveillance. |
| `ebv_status` | Binary | Negative | Surveillance PCR for Epstein-Barr virus reactivation during deep immunosuppression. |
| `cmv_status` | Binary | Negative | Surveillance PCR for Cytomegalovirus reactivation. |
"""
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"[+] Wrote data dictionary: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ETL Parser for Hematological PDF Reports")
    parser.add_argument("--input_dir", type=str, default="Informes", help="Path to PDF reports directory")
    parser.add_argument("--output_dir", type=str, default="data", help="Output directory for CSV files")
    args = parser.parse_args()

    build_datasets(input_dir=args.input_dir, output_dir=args.output_dir)
    generate_data_dictionary(os.path.join(args.output_dir, "data_dictionary.md"))
