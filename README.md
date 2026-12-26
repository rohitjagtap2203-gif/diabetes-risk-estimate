# Diabetes 5-Year Risk Estimate — Full-Stack ML Application (Educational)

> **Educational use only — NOT a medical diagnosis.**  
> Every prediction produced by this application is an **educational estimate of diabetes onset within 5 years** learned from the **NIDDK Pima Indians Diabetes Database** (Smith et al., 1988), which covers **only adult females aged 21–81 of Akimel O'odham (Pima) heritage**. **`Glucose` and `Insulin` are 2-hour oral glucose tolerance test (OGTT) values, not fasting values.**

The original project files ([app.py](app.py), [mycode.py](mycode.py), and [diabetes.csv](diabetes.csv)) remain completely unchanged at the repository root.

---

## Live Demo

- **Frontend (Web App):** [https://diabetes-risk-web.onrender.com](https://diabetes-risk-web.onrender.com)
- **Backend (FastAPI):** [https://diabetes-risk-api-zf56.onrender.com](https://diabetes-risk-api-zf56.onrender.com) ([`/health`](https://diabetes-risk-api-zf56.onrender.com/health) · [`/docs`](https://diabetes-risk-api-zf56.onrender.com/docs))

> **Cold start note:** The backend runs on Render's free tier and sleeps when idle, so the **first request can take about a minute** to wake up.

---

## Screenshots

### 5-Year Risk Estimate
![5-Year Risk Estimate tab showing the optional OGTT note, grouped inputs, and lower-estimate result card](docs/screenshots/risk-estimate.png)

### Model Performance
![Model Performance tab showing the post-test amendment notice, key metrics, and baseline comparison table](docs/screenshots/model-performance.png)

### Dataset Analytics
![Dataset Analytics tab showing cohort KPIs, class balance, and zero-encoded missingness charts](docs/screenshots/dataset-analytics.png)

### Feature Importance
![Feature Importance tab showing top predictors, evaluation scope, and permutation importance bars](docs/screenshots/feature-importance.png)

---

## Architecture

```mermaid
flowchart LR
    User["User Browser"] --> Web["React + Vite + Tailwind (Render Static Site)"]
    Web -->|"HTTPS JSON via VITE_API_URL and ALLOWED_ORIGINS"| API["FastAPI + Uvicorn (Render Free Web Service)"]
    API --> Model["artifacts/model.joblib (Logistic Regression)"]
    API --> Meta["artifacts/*.json (metadata, metrics, stats, importance)"]
```

---

## Project Structure

```text
diabetes-prediction-app/
├── app.py                        # UNCHANGED original Streamlit app
├── mycode.py                     # UNCHANGED original standalone script
├── diabetes.csv                  # UNCHANGED original dataset (768 rows × 9 cols)
├── ml/
│   ├── audit.py                  # Phase 1 read-only audit & original 70/30 baseline reproduction
│   ├── preprocessing.py          # ZeroToNaNTransformer, feature metadata, dataset loader
│   ├── train.py                  # Phase 2 nested 5×3 CV, model selection, bootstrap CIs, artifact export
│   └── amend_unweighted.py       # Documented post-test amendment (class_weight=None)
├── artifacts/
│   ├── model.joblib              # Deployed LogisticRegression (8 feat, class_weight=None) pipeline
│   ├── model_phase2_balanced.joblib  # Archived Phase 2 balanced LR winner (audit trail)
│   ├── baseline_model.joblib     # Original 7-feature RF fit on the same 80% train split
│   ├── model_metadata.json       # Feature order, threshold, training ranges, OGTT/5-yr docs, SHA-256
│   ├── metrics.json              # Full CV table, post-test amendment, test metrics & 95% CIs, curves
│   ├── feature_importance.json   # Permutation importance (test ROC-AUC drop, 30 repeats)
│   └── dataset_stats.json        # Class balance, missingness, histograms, correlation matrix
├── backend/
│   ├── schemas.py                # Pydantic v2 validation schemas
│   └── main.py                   # FastAPI service (/health, /metadata, /metrics, /dataset/stats, /feature-importance, /predict)
├── frontend/                     # React 19 + Vite + Tailwind CSS v4 + Recharts dashboard
│   ├── src/components/           # PredictionForm, PerformanceDashboard, DatasetDashboard, FeatureImportanceView
│   └── src/test/                 # Vitest + React Testing Library tests
├── tests/
│   ├── test_ml_and_integrity.py  # Preprocessing, imputation, leakage, amendment & SHA-256 integrity
│   └── test_api_and_validation.py # Endpoint, validation, warnings & direct-pipeline parity tests
├── docs/
│   └── screenshots/              # README screenshots of all four UI tabs
├── requirements.txt              # Pinned Python dependencies (runtime + test)
├── render.yaml                   # Render Blueprint (Python free web service + static site)
└── README.md
```

---

## Setup Instructions

**Prerequisites:** Python `3.13+` (tested on `3.13.6`), Node.js `20+` (tested on `24.19.0`), and npm `10+`.

### 1. Python Backend Environment

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

*(On macOS/Linux: `source .venv/bin/activate`.)*

### 2. React Frontend Environment

```powershell
cd frontend
npm install
cd ..
```

---

## How to Run Both Servers

Open **two terminals** inside the project root.

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn backend.main:app --reload --port 8000
```

Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

**Terminal 2 — React Frontend (`http://localhost:5173`):**

```powershell
cd frontend
npm run dev
```

Open `http://localhost:5173`. Vite proxies `/api/*` requests directly to `http://127.0.0.1:8000` (override with `VITE_API_URL` if deploying separately).

---

## How to Retrain From Scratch (Exact Order)

To reproduce all artifacts cleanly, run these three modules in order from the project root with `.venv` active:

```powershell
# 1. Read-only audit of diabetes.csv and unchanged original app.py 70/30 RF logic
python -m ml.audit

# 2. Phase 2 leak-free nested 5x3 CV across 12 candidates + fair baseline evaluation
python -m ml.train

# 3. Documented post-test amendment deploying LogisticRegression (8 feat, class_weight=None)
python -m ml.amend_unweighted
```

`ml.amend_unweighted` preserves the original Phase 2 selection inside `artifacts/metrics.json` (`phase2_original_test_evaluation`) and `artifacts/model_phase2_balanced.joblib`.

---

## Running Tests

**Backend / ML / Integrity (`pytest`):**

```powershell
.\.venv\Scripts\Activate.ps1
pytest -v
```

Covers zero-to-`NaN` preprocessing, median imputation, data-leakage verification (confirming `imputer.statistics_` and `scaler.mean_` match the 80% training split only), Pydantic input validation, every FastAPI endpoint, `/predict` parity against direct `model.joblib` inference, and SHA-256 verification that `app.py` and `diabetes.csv` remain unchanged.

**Frontend (`vitest`):**

```powershell
cd frontend
npm test
```

Covers blank optional fields (imputation display + missing-Glucose warning), out-of-training-range warnings (`Age < 21`), client-side required-field validation, backend `422` validation errors, and backend-unavailable error handling.

---

## Dataset Origin, Verified Definitions & Limitations

- **Source:** Pima Indians Diabetes Database, collected by the **National Institute of Diabetes and Digestive and Kidney Diseases (NIDDK)**; introduced by Smith et al. (1988), *"Using the ADAP learning algorithm to forecast the onset of diabetes mellitus"*.
- **Population:** **768 adult females aged 21–81** of Akimel O'odham (Pima) heritage near Phoenix, Arizona, USA. `0` duplicates, `0` literal NaN cells.
- **Verified clinical definitions:**
  - `Outcome`: Binary (`0`/`1`) indicator of diabetes onset/signs **within 5 years** of examination by WHO criteria (e.g., 2-hour post-load plasma glucose ≥ 200 mg/dL).
  - `Glucose`: Plasma glucose concentration **2 hours after an oral glucose tolerance test (OGTT)** (mg/dL) — *not* fasting glucose.
  - `Insulin`: **2-hour serum insulin** during the OGTT (µU/mL).
- **Class balance:** `0` = 500 (65.10%), `1` = 268 (34.90%).
- **Zero-encoded missing values:** 376 of 768 rows (48.96%) contain at least one physiologically invalid zero: `Insulin` 374 (48.70%), `SkinThickness` 227 (29.56%), `BloodPressure` 35 (4.56%), `BMI` 11 (1.43%), `Glucose` 5 (0.65%). (`Pregnancies=0` is valid: 111 rows.)
- **Key limitations:**
  1. Cannot generalize to males, individuals under 21, or other ethnic/geographic populations.
  2. High cohort prevalence (34.9%) means predicted probabilities reflect this study population and may overestimate risk in general populations.
  3. Heavy missingness masked as zeros (`Insulin` 48.7%, `SkinThickness` 29.6%).
  4. Small cross-sectional dataset (`n=768`) without HbA1c, fasting glucose, lifestyle factors, or medications.
  5. Predictions are educational risk estimates only — never medical diagnoses.

---

## ML Methodology & Results

### Phase 1 Audit (Unchanged `app.py` 70/30 Stratified Split)
- 7 features (`Pregnancies` excluded), raw zeros, `RandomForestClassifier(n_estimators=200, random_state=5)` (`train=537`, `test=231`).
- Train accuracy `1.0000`, test accuracy `0.7403`, precision `0.6567`, recall `0.5432`, F1 `0.5946`, ROC-AUC `0.8078`, Brier `0.1659`, confusion matrix `[[127, 23], [37, 44]]`.
- *(Not directly comparable to Phase 2's 80/20 split; the original 7-feature RF was re-evaluated on the exact same 80/20 folds and test set below.)*

### Phase 2 Nested 5×3-Fold CV (80% Training Split, n=614)
All preprocessing (`ZeroToNaNTransformer` → `SimpleImputer(median)` → `StandardScaler` where applicable) was fit strictly inside each fold. `SVM` used `CalibratedClassifierCV(SVC(), method="sigmoid", cv=3, ensemble=False)`.

| Rank | Candidate | Features | Class Weight | CV ROC-AUC (Mean ± SD) | CV Brier ↓ | CV F1 @ 0.5 |
| ---: | --- | :---: | :---: | :---: | :---: | :---: |
| 1 | `LogisticRegression__8_with_preg__balanced` *(Original Phase 2 pick)* | 8 | balanced | `0.8451 ± 0.0146` | `0.1600` | `0.6823` |
| **2** | **`LogisticRegression__8_with_preg__none` *(Deployed — amended)*** | **8** | **none** | **`0.8444 ± 0.0179`** | **`0.1508`** | `0.6404` |
| 3 | `LogisticRegression__7_no_preg__balanced` | 7 | balanced | `0.8428 ± 0.0206` | `0.1647` | `0.6888` |
| 4 | `SVM__8_with_preg__balanced` | 8 | balanced | `0.8403 ± 0.0155` | `0.1550` | `0.6314` |
| 5 | `RandomForest__8_with_preg__balanced` | 8 | balanced | `0.8391 ± 0.0239` | `0.1641` | `0.6954` |
| 6 | `SVM__8_with_preg__none` | 8 | none | `0.8391 ± 0.0132` | `0.1546` | `0.6565` |
| 7 | `RandomForest__8_with_preg__none` | 8 | none | `0.8379 ± 0.0218` | `0.1562` | `0.6350` |
| 8 | `LogisticRegression__7_no_preg__none` | 7 | none | `0.8374 ± 0.0217` | `0.1569` | `0.6369` |
| 9 | `SVM__7_no_preg__none` | 7 | none | `0.8354 ± 0.0282` | `0.1550` | `0.6479` |
| 10 | `RandomForest__7_no_preg__balanced` | 7 | balanced | `0.8351 ± 0.0251` | `0.1647` | `0.6980` |
| 11 | `RandomForest__7_no_preg__none` | 7 | none | `0.8341 ± 0.0250` | `0.1574` | `0.6287` |
| 12 | `SVM__7_no_preg__balanced` | 7 | balanced | `0.8331 ± 0.0245` | `0.1569` | `0.6360` |
| — | *Original RF Baseline (7 feat, raw, `random_state=5`)* | *7* | *none* | *`0.8092 ± 0.0302`* | *`0.1665`* | *`0.6262`* |

### Documented Post-Test Amendment
> **Important caveat:** The decision to deploy `LogisticRegression__8_with_preg__none` (`class_weight=None`, final refit `C=0.1`, OOF max-F1 threshold **`0.3601`**) instead of the original Phase 2 winner `LogisticRegression__8_with_preg__balanced` (`C=0.1`, OOF max-F1 threshold `0.5870`) was made **after the held-out test set had been viewed**. Its test metrics below are therefore **not** a fully untouched out-of-sample estimate.

Why the amendment was made: CV ROC-AUC was practically equal (`0.8444` vs `0.8451`), while CV Brier score improved meaningfully (`0.1508` vs `0.1600`) without the systematic upward probability distortion introduced by `class_weight="balanced"`.

### Held-Out Test Set Results (n=154, 95% Bootstrap CIs, 2,000 resamples)

| Metric | Deployed LR (8 feat, `none`) @ `thr=0.3601`* | Deployed LR @ `thr=0.50`* | Original Phase 2 Balanced LR @ `thr=0.5870` | Original RF Baseline (7 feat, raw) @ `thr=0.50` |
| --- | :---: | :---: | :---: | :---: |
| **Accuracy** | `0.7338` (`0.6623–0.8052`) | `0.6883` (`0.6169–0.7597`) | `0.7208` (`0.6494–0.7922`) | **`0.7662`** (`0.6948–0.8312`) |
| **Precision** | `0.6102` (`0.4902–0.7333`) | `0.5652` (`0.4167–0.7046`) | `0.6000` (`0.4706–0.7255`) | **`0.6957`** (`0.5600–0.8236`) |
| **Recall** | **`0.6667`** (`0.5385–0.7963`) | `0.4815` (`0.3469–0.6154`) | `0.6111` (`0.4800–0.7400`) | `0.5926` (`0.4643–0.7193`) |
| **F1** | `0.6372` (`0.5283–0.7368`) | `0.5200` (`0.3913–0.6306`) | `0.6055` (`0.4906–0.7087`) | **`0.6400`** (`0.5227–0.7434`) |
| **ROC-AUC** | **`0.8104`** (`0.7361–0.8714`) | `0.8104` (`0.7361–0.8714`) | `0.8104` (`0.7361–0.8710`) | `0.8094` (`0.7349–0.8740`) |
| **Brier Score ↓** | `0.1737` (`0.1404–0.2098`) | `0.1737` (`0.1404–0.2098`) | `0.1811` (`0.1487–0.2174`) | **`0.1662`** (`0.1338–0.2012`) |
| **Confusion Matrix** | `[[77, 23], [18, 36]]` | `[[80, 20], [28, 26]]` | `[[78, 22], [21, 33]]` | `[[86, 14], [22, 32]]` |

*\*Post-test amendment; not a fully untouched estimate. Notice that on this small 154-row split, all 95% confidence intervals overlap substantially, and the original 7-feature RF baseline scores higher on Accuracy, Precision, F1, and Brier score.*

### Permutation Feature Importance (Deployed Model, Test ROC-AUC Drop, 30 Repeats)
| Rank | Feature | Mean Drop | Std Dev |
| ---: | --- | ---: | ---: |
| 1 | `Glucose` (2-hr OGTT) | `+0.1556` | `±0.0287` |
| 2 | `Pregnancies` | `+0.0263` | `±0.0101` |
| 3 | `BMI` | `+0.0253` | `±0.0151` |
| 4 | `DiabetesPedigreeFunction` | `+0.0091` | `±0.0055` |
| 5 | `Age` | `+0.0048` | `±0.0040` |
| 6 | `BloodPressure` | `+0.0003` | `±0.0002` |
| 7 | `Insulin` (2-hr OGTT) | `+0.0002` | `±0.0003` |
| 8 | `SkinThickness` | `-0.0001` | `±0.0018` |
