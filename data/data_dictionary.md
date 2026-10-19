# Data Dictionary: Longitudinal Hematological Post-Transplant Dataset

**Author**: Jorge Camacho Camacho  
**Institution**: Universitat Pompeu Fabra (UPF)  
**Course**: Mining of Massive Datasets (Prof. ChaTo / Carlos Castillo, `chatox`)

This dataset captures the multi-parametric longitudinal recovery of an allogeneic hematopoietic stem cell transplantation (HSCT) for severe aplastic anemia across clinical reports from Hospital Universitari Vall d'Hebron (July 2022 to September 2026), consolidated into an anonymized analytical dataset (`data/analiticas.csv`).

---

## 1. Variables Temporales y de Seguimiento

| Variable | Tipo | Unidades | Descripción y Utilidad Clínica |
| :--- | :--- | :--- | :--- |
| `date` | Date (`YYYY-MM-DD`) | Fecha calendario | Fecha de extracción de la muestra de sangre. |
| `days_from_transplant` | Integer | Días | Días relativos respecto al Día 0 del trasplante alogénico (9 de noviembre de 2023, `2023-11-09`). Valores negativos = fase pre-trasplante; valores positivos = fase post-trasplante. |

---

## 2. Serie Roja (Eritropoyesis / Oxigenación)

| Variable | Tipo | Unidades | Rango Referencia | Significado Biológico y Clínico |
| :--- | :--- | :--- | :--- | :--- |
| `hemoglobina` | Float | $\text{g/dL}$ | $13.0 - 17.0$ | Biomarcador primario de transporte de oxígeno. Cae drásticamente en aplasia ($<8.0$ requiere transfusión). Se normaliza progresivamente tras el trasplante. |
| `hematocrit` | Float | $\%$ | $39.0 - 51.0$ | Porcentaje del volumen de sangre ocupado por glóbulos rojos. |
| `hematies` | Float | $\times 10^{12}/\text{L}$ | $4.50 - 5.90$ | Recuento total de eritrocitos circulantes. |
| `vcm` | Float | $\text{fL}$ | $80.0 - 98.0$ | Volumen Corpuscular Medio. Se eleva transitoriamente durante la regeneración medular activa (reticulocitosis de estrés). |
| `ade` | Float | $\%$ | $11.0 - 15.0$ | Amplitud de Distribución Eritrocitaria (RDW / anisocitosis). Muestra el grado de heterogeneidad en el tamaño de los glóbulos rojos; tiene un pico post-injerto por la coexistencia de células transfundidas y células del donante. |

---

## 3. Serie Blanca (Mielopoyesis y Linfopoyesis / Inmunidad)

| Variable | Tipo | Unidades | Rango Referencia | Significado Biológico y Clínico |
| :--- | :--- | :--- | :--- | :--- |
| `leucocits` | Float | $\times 10^9/\text{L}$ | $4.00 - 11.00$ | Recuento total de glóbulos blancos circulantes en sangre periférica. |
| `neutrofils` | Float | $\times 10^9/\text{L}$ | $2.00 - 7.00$ | **Recuento Absoluto de Neutrófilos (ANC)**. Biomarcador estándar de injerto mieloide. Umbral EBMT: $ANC \ge 0.5 \times 10^9/\text{L}$ marca la salida del riesgo crítico de infección neutropénica. |
| `limfocits` | Float | $\times 10^9/\text{L}$ | $1.20 - 3.50$ | Linfocitos absolutos (inmunidad adaptativa T y B). Es la serie más lenta en recuperarse debido a la inmunosupresión y la maduración tímica. |
| `monocits` | Float | $\times 10^9/\text{L}$ | $0.10 - 1.00$ | Monocitos absolutos (fagocitos innatos). Se recuperan rápidamente junto a los neutrófilos tras el trasplante. |
| `eosinofils` | Float | $\times 10^9/\text{L}$ | $0.02 - 0.50$ | Eosinófilos absolutos (respuesta frente a alérgenos y parásitos). |
| `basofils` | Float | $\times 10^9/\text{L}$ | $0.01 - 0.10$ | Basófilos absolutos (mediadores de respuestas inflamatorias). |
| `nlr` | Float | Adimensional | $1.0 - 3.0$ | Ratio Neutrófilo/Linfocito (`neutrofils / limfocits`). Mide el equilibrio entre inmunidad innata y adaptativa, y se utiliza como índice de respuesta sistémica post-injerto. |

---

## 4. Serie Plaquetar (Megacariopoyesis / Hemostasia)

| Variable | Tipo | Unidades | Rango Referencia | Significado Biológico y Clínico |
| :--- | :--- | :--- | :--- | :--- |
| `plaquetes` | Float | $\times 10^9/\text{L}$ | $140 - 400$ | **Recuento de plaquetas**. Nadir crítico de aplasia en $3.0 - 5.0 \times 10^9/\text{L}$. Criterio EBMT de independencia transfusional: $PLT \ge 20 \times 10^9/\text{L}$. Normalización completa ($>140$). |
| `vpm` | Float | $\text{fL}$ | $9.5 - 12.0$ | Volumen Plaquetario Medio. Indica el tamaño medio de las plaquetas; las plaquetas jóvenes recién producidas por los megacariocitos del donante son de mayor tamaño. |

---

## 5. Inmunosupresión y Monitorización Farmacológica

| Variable | Tipo | Unidades | Rango Terapéutico | Significado Biológico y Clínico |
| :--- | :--- | :--- | :--- | :--- |
| `ciclosporina` | Float | $\text{ng/mL}$ | $100 - 250$ | Concentración plasmática de Ciclosporina A (CsA, determinada por LC-MS/MS). Fármaco inmunosupresor para prevenir la Enfermedad Injerto contra Huésped (EICH/GvHD); desescalada progresiva a lo largo de 2024. |

---

## 6. Hitos Clínicos y Contexto Biológico

Variables e hitos clínicos documentados:
- **Día 0 de Trasplante:** 9 de noviembre de 2023 (`2023-11-09`, `days_from_transplant = 0`).
- **Quimerismo de Donante ($STR\text{-}PCR$):** $97\%$ de células de donante en Día $+33$ (2023-12-12) y $100\%$ de quimerismo completo desde Día $+54$ (2024-01-02) hasta 2026.
- **Outliers y Eventos Clínicos:** 
  - Pico supraterapéutico de ciclosporina en Día $+43$ (2023-12-22, $399\text{ ng/mL}$).
  - Estimulación mieloide post-G-CSF en Día $+60$ (2024-01-08, $ANC = 7.3 \times 10^9/\text{L}$).
  - Reactivación viral asintomática por virus Epstein-Barr ($EBV$) en octubre de 2025 (Días $+693$ y $+705$), caracterizada por pico reactivo de neutrófilos ($14.3 - 15.8 \times 10^9/\text{L}$) y PCR elevada.
