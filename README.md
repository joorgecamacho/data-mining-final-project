# Mining My Own Blood: Unsupervised Recovery Phases and Cell Dynamics After a Bone Marrow Transplant

**Author**: Jorge Camacho Camacho  
**Institution**: Universitat Pompeu Fabra (UPF), Barcelona, Spain  
**Course**: Mining of Massive Datasets / Minería de Datos (2026–2027)  
**Instructor**: Prof. ChaTo (Carlos Castillo, they/them, `chatox`)  
**Project Type**: Course Pet Project (Personal Academic Project)

---

## 1. Project Overview & Clinical Context

In June 2023, right at the end of my third year of engineering at UPF, a routine checkup revealed severe pancytopenia. Within two weeks, I was diagnosed with **severe aplastic anemia**—an autoimmune bone marrow failure syndrome where the marrow halts blood production. In November 2023, after five months surviving on frequent blood and platelet transfusions, I was admitted to the Hematology Isolation Unit at **Hospital Universitari Vall d'Hebron** (under the care of Dr. Olga Salamero) to undergo an **allogeneic hematopoietic stem cell transplantation (HSCT)** from an HLA-matched donor. I spent two months in an isolation room and three subsequent years in outpatient hematological monitoring.

This pet project analyzes that personal medical experience using the techniques learned in *Mining of Massive Datasets*. By extracting and structuring **162 longitudinal laboratory reports** spanning **July 2022 to September 2026**, I created an open-source, de-identified dataset covering 74 complete hemogram dates to study the mathematics of my own hematopoietic reconstitution.

### Core Research Questions
1. **Unsupervised Regime Discovery**: Can non-parametric change point detection discover clinical transplant milestones (onset $\rightarrow$ nadir $\rightarrow$ engraftment $\rightarrow$ stabilization) without medical supervision?
2. **Phase-Space Geometry**: How does the systemic recovery trajectory behave in a low-dimensional principal component manifold?
3. **Tri-Lineage Kinetics**: What is the mathematical hierarchy and temporal lag across myeloid, megakaryocytic, and erythroid reconstitution?
4. **Outlier Surveillance**: Can isolation forests flag sub-clinical infectious episodes, drug toxicities, and immune flares?

---

## 2. Quantitative Key Findings

| Clinical Landmark / Metric | Empirical Result | Clinical & Biological Significance |
| :--- | :--- | :--- |
| **Analyzed Reports / Dates** | **162 PDFs / 74 Hemograms** | Dense longitudinal time series spanning 4 years ($-469$ days pre-HSCT to $+1044$ days post-HSCT). |
| **Neutrophil Engraftment ($ANC \ge 0.5 \times 10^9/\text{L}$)** | **Day $+22$** | Rapid donor myeloid sprout fulfilling EBMT engraftment criteria ($ANC \ge 2.0$ at Day $+25$). |
| **Platelet Independence ($PLT \ge 20 \times 10^9/\text{L}$)** | **Day $+22$** | Cessation of prophylactic platelet transfusions; full normalization ($PLT \ge 140$) at Day $+52$. |
| **Erythroid Normalization ($Hb \ge 13.0\text{ g/dL}$)** | **Day $+165$** | 5.5-month delay governed by the 120-day circulating lifespan of transfused erythrocytes. |
| **Lymphoid Maturation ($Lymph \ge 1.2 \times 10^9/\text{L}$)** | **Day $+655$** | Protracted adaptive immune recovery ($\approx 1.8$ years) due to thymic education. |
| **Unsupervised Changepoints (KernelCPD)** | **4 Breaks ($\text{ARI}=0.976$)** | Autonomously detects SAA Collapse (Day $-76$), UTAH Conditioning (Day $-10$), Transfusion Independence (Day $+117$), and Homeostasis (Day $+431$). |
| **PCA Phase Portrait** | **$78.3\%$ Variance (2 PCs)** | Captures a closed hysteresis loop from health to aplastic collapse and homeostatic return. |
| **Donor Chimerism ($STR\text{-}PCR$)** | **$100\%$ Full Donor** | Confirms complete donor engraftment (donor karyotype $46,\text{XX}[20]$) sustained through 2026. |
| **Anomaly Detection (Isolation Forest)** | **6 Outliers ($8.1\%$)** | Flags supratherapeutic Cyclosporine ($399\text{ ng/mL}$) and an EBV viral reactivation episode (Day $+694$). |

---

## 3. Repository Architecture

```text
data-mining-final-project/
├── README.md                      # Comprehensive project documentation (this file)
├── requirements.txt               # Frozen Python dependencies
├── paper.zip                      # Standalone Overleaf-ready compilation bundle
├── concept_note_slide.pdf / .png  # Course pre-delivery milestone slide
├── data/
│   ├── analiticas_raw.csv         # 162 raw parsed report records (de-identified)
│   ├── analiticas.csv             # 74 daily-aggregated multi-modal time series
│   ├── analiticas_mined.csv       # Enriched dataset with PCA, clusters & anomaly scores
│   ├── data_dictionary.md         # Full clinical variable dictionary & normal ranges
│   └── mining_summary.json        # Machine-readable numerical metrics summary
├── src/
│   ├── 00_Data_Extraction.ipynb   # PDF extraction pipeline
│   ├── 01_Data_Preparation_and_Cleaning.ipynb # De-identification & aggregation
│   ├── 02_EDA_and_Timeline_Analysis.ipynb     # Exploratory time series analysis
│   ├── 03_Data_Mining_Models.ipynb            # KernelCPD, PCA, clustering & kinetics
│   ├── __init__.py
│   ├── etl_parser.py              # Multi-modal PDF extraction & de-identification pipeline
│   ├── run_mining.py              # Changepoint detection, PCA, clustering & kinetics
│   └── generate_figures.py        # Publication-grade vector (PDF) and raster (PNG) figures
├── figures/
│   ├── fig1_hematological_timeline.pdf / .png
│   ├── fig2_unsupervised_models.pdf / .png
│   └── fig3_lineage_dynamics_anomalies.pdf / .png
├── scripts/
│   └── build_fig2.py              # Figure 2 build script
└── paper/
    ├── main.tex                   # Exact IEEE conference paper (4-page format)
    ├── references.bib             # Academic BibTeX bibliography
    ├── IEEEtran.cls               # Official IEEE LaTeX conference class
    ├── Makefile                   # LaTeX compilation script
    └── paper.zip                  # Bundled paper zip
```
*(Note: Raw hospital report PDFs with patient CIP and doctor identities are omitted in compliance with GDPR and university ethics regulations. The complete de-identified numerical time series is provided in `data/`.)*

---

## 4. Reproducibility & Step-by-Step Execution

### Step 1: Environment Setup
Ensure Python 3.10+ is installed. Clone or open the repository and install dependencies:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Step 2: Run Multi-Modal ETL & Parsing Pipeline
Extracts all 162 PDFs, scrubs direct identifiers, merges same-day tests, and builds `data/analiticas.csv`:
```bash
python src/etl_parser.py --input_dir Informes --output_dir data
```

### Step 3: Execute Data Mining Models
Runs KernelCPD changepoint detection, PCA, K-Means/GMM clustering, lineage lag analysis, and Isolation Forest:
```bash
python src/run_mining.py --data_path data/analiticas.csv --output_dir data
```

### Step 4: Generate Publication Figures
Generates high-resolution PNG (300 DPI) and vector PDF figures adhering to IEEE guidelines:
```bash
python src/generate_figures.py
```

### Step 5: Compile Academic Paper (Optional)
The 4-page paper is written in IEEE conference format in `paper/main.tex`. It can be compiled locally or directly uploaded to Overleaf:
```bash
cd paper
make
# Or manually: pdflatex main && bibtex main && pdflatex main && pdflatex main
```

---

## 5. Overview of Figures

### Figure 1: Tri-Lineage Longitudinal Timeline
- **Panel A**: Hemoglobin dynamics, showing pre-transplant decline, nadir, and long-term recovery within the reference interval ($13.0$--$17.0\text{ g/dL}$).
- **Panel B**: White blood cell series comparing rapid innate myeloid engraftment ($ANC$) against slow adaptive lymphocyte maturation.
- **Panel C**: Platelet count trajectory, marking the nadir of $5.0 \times 10^9/\text{L}$ and subsequent safe hemostatic stabilization.
- **Panel D**: Pharmacological immunosuppressant tapering curve (Cyclosporine A, LC-MS/MS) and stable $100\%$ donor chimerism.

### Figure 2: Unsupervised Structural Break & Phase Portrait
- **Panel A**: 4 structural changepoints discovered by KernelCPD segmenting the 4-year span into 5 biologically distinct regimes.
- **Panel B**: 2D PCA phase portrait ($78.3\%$ explained variance) revealing the continuous closed hysteresis loop of immune collapse and restoration.

### Figure 3: Reconstitution Kinetics & Anomaly Surveillance
- **Panel A**: Normalized cumulative recovery curves highlighting the temporal hierarchy: Neutrophils (Day $+25$) $\rightarrow$ Platelets (Day $+52$) $\rightarrow$ Hemoglobin (Day $+165$) $\rightarrow$ Lymphocytes (Day $+655$).
- **Panel B**: Isolation Forest anomaly scores over time, highlighting clinically verified outliers (aplasia nadir, supratherapeutic Cyclosporine spike, and EBV viral reactivation).

---

## 6. Privacy & Ethics Statement

In compliance with European General Data Protection Regulation (GDPR) and UPF academic ethics standards:
- All direct personal identifiers (patient name, CIP healthcare number, NHC medical record number, address, contact details) have been irreversibly scrubbed from exported CSV datasets.
- Laboratory values are associated strictly with relative observation dates (`days_from_transplant`) and an anonymized identifier.
- The author is the sole patient whose records are analyzed, granting explicit consent for educational and scientific usage within this academic course.

---

## 7. Generative AI Statement
In accordance with the official course policy for *Mining of Massive Datasets* (Prof. ChaTo), I transparently state how Generative AI was used in this project:
- **Pair Programming & Script Drafting:** Google DeepMind's Antigravity assistant was used as a pair-programming partner to help draft Python regular expressions for extracting tables from the 162 clinical PDFs, set up initial Matplotlib visualization scripts, and format the IEEE LaTeX conference template.
- **Code Tagging:** In compliance with UPF course guidelines, all code blocks where the AI assisted in generating initial logic or complex regexes are explicitly annotated with `#AI` or `#AI (edited)`.
- **Authenticity of Authorship:** All clinical records belong to me. All data preparation decisions, algorithmic choices, statistical interpretations, figure selections, and narrative text were authored, verified, and reasoned by me.
