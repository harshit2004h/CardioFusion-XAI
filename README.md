<h1 align="center">CardioFusion-XAI</h1>

<p align="center">
  <b>Explainable multimodal cardiovascular assessment from 12-lead ECG, echocardiography and serum / clinical biomarkers</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Next.js-16-000000?logo=nextdotjs" alt="Next.js 16">
  <img src="https://img.shields.io/badge/Express-5-000000?logo=express" alt="Express 5">
  <img src="https://img.shields.io/badge/FastAPI-ML%20service-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/PyTorch-2.4%2B-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch">
  <img src="https://img.shields.io/badge/scikit--learn-1.4%2B-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/PostgreSQL-Prisma-4169E1?logo=postgresql&logoColor=white" alt="PostgreSQL">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License">
</p>

<p align="center">
  <b>ECG</b> diagnostic AUROC <b>0.925</b> &nbsp;•&nbsp; <b>Echo</b> EF MAE <b>5.25</b> points &nbsp;•&nbsp; <b>10-year CHD</b> AUROC <b>0.70</b> &nbsp;•&nbsp; <b>XAI</b> for every modality
</p>

> [!IMPORTANT]
> CardioFusion-XAI is a research project, **not a medical device**. Its outputs and explanations are research support, not clinical diagnoses.

<p align="center">
  <img src="docs/images/heart-banner.png" alt="Illustration of a human heart over an ECG trace" width="100%">
</p>


## Contents

1. [Problem and objective](#1-problem-and-objective)
2. [System architecture](#2-system-architecture)
3. [Datasets](#3-datasets)
4. [Preprocessing](#4-preprocessing)
5. [ECG models](#5-ecg-models)
6. [Echocardiography models](#6-echocardiography-models)
7. [Biomarker models](#7-biomarker-models)
8. [Calibration](#8-calibration)
9. [Decision-level fusion](#9-decision-level-fusion)
10. [Explainable AI](#10-explainable-ai)
11. [Tech stack and repository layout](#11-tech-stack-and-repository-layout)
12. [Getting started](#12-getting-started)
13. [API](#13-api)
14. [Testing](#14-testing)
15. [Limitations and future work](#15-limitations-and-future-work)
16. [Team](#16-team)
17. [License and references](#17-license-and-references)

---

## 1. Problem and objective

Cardiovascular findings appear in very different data: electrical waveforms, cardiac motion videos and laboratory or clinical measurements. Isolated models do not give a consistent, traceable overall picture, and real patients rarely have every test.

**Objective:** build independent, calibrated ECG, echocardiography and biomarker specialists, then combine their evidence through an explainable, registry-driven, decision-level fusion workflow.

| Principle | What it means here |
|---|---|
| Progressive assessment | Start with any one modality and add others later |
| No fabricated pairing | The datasets share no patients, so no trimodal network is trained |
| No arbitrary averaging | Modality probabilities are never averaged or multiplied |
| Honest outputs | Uncalibrated scores are labelled as model scores; unsupported conditions are stated |
| Explainable | SHAP, Integrated Gradients and temporal occlusion |

The project aligns with UN Sustainable Development Goal 3, *Good Health and Well-Being*.

---

## 2. System architecture

```mermaid
flowchart TB
    U[User] --> C["Next.js client :3000<br/>upload, results, history"]
    C -->|Clerk-authenticated REST| S["Express server :4000<br/>auth, reports"]
    S --> DB[(PostgreSQL)]
    S --> CL[(Cloudinary)]
    S -->|HTTPS file references| API["FastAPI ML service :3002<br/>POST /v1/inference"]

    API --> E1["ECG<br/>12-lead waveform"]
    API --> E2["Echo<br/>video"]
    API --> E3["Blood / clinical<br/>report"]

    E1 --> M1["CNN-BiLSTM-Attention<br/>5 diagnostic + 9 rhythm"]
    E2 --> M2["PanEcho<br/>LVEF %"]
    E3 --> M3["Per-target experts<br/>task-specific risk"]

    M1 --> K1[Platt scaling]
    M2 --> K2[Conformal interval]
    M3 --> K3[Platt scaling]

    K1 --> F["Disease registry<br/>decision-level fusion"]
    K2 --> F
    K3 --> F
    F --> X["XAI + next-step suggestions"]
    X -.->|result| S
```

**Request flow**

1. The user signs in with Clerk and uploads one or more files.
2. Express validates the files, stores them in Cloudinary and creates a report record.
3. Express sends HTTPS file references to FastAPI. The browser never calls the ML service.
4. FastAPI preprocesses each file, runs its specialist, calibrates, applies the disease registry and builds explanations.
5. Express saves the result in PostgreSQL and the client displays it.

---

## 3. Datasets

Six public datasets across three modalities, each trained and evaluated independently.

| Modality | Dataset | Size used | Prediction target | Split | Role in the app |
|---|---|---|---|---|---|
| ECG | PTB-XL | 21,837 records, 18,885 patients | 5 diagnostic + 9 rhythm labels | Folds 1–8 / 9 / 10 | ECG label signals |
| Echo | EchoNet-Dynamic | 1,530 of 10,030 videos | Continuous LVEF (%) | 972 / 172 / 204 / 182 | LVEF and EF flags |
| Blood | Zheen Heart Attack | 1,319 patients | Binary heart-attack label | 70 / 15 / 15 | Research only |
| Blood | Framingham Heart Study | 4,240 participants | 10-year CHD risk | 70 / 15 / 15 | Research only |
| Blood | UCI Heart Failure | 299 patients | Death event in HF cohort | 70 / 15 / 15 | Unsupported (weak signal) |
| Blood | MI Complications | 1,700 post-MI patients | 12 binary complications | 70 / 15 / 15 | Offline research only |

**From exploratory analysis**

| Data | Observations |
|---|---|
| PTB-XL | Multi-label; rhythm is imbalanced (sinus rhythm 76.9%, AF 6.9%, PSVT only 24 records) |
| EchoNet-Dynamic | EF 55.7 ± 12.4% (range 6.9–97.0); EF < 50% in 22.4%, EF < 40% in 12.6% |
| Biomarkers | Missing cells: Zheen 0%, UCI 0%, Framingham 1.0%, MI 5.8%; MI targets heavily imbalanced |

**Leakage control:** the UCI follow-up `time` column, every MI outcome column and day-2/day-3 MI variables are excluded from predictors. Calibration and test partitions are reserved, and calibration never sees test data.

---

## 4. Preprocessing

Every fitted statistic (means, imputers, scalers) is learned on training data only and reused unchanged at inference.

| Step | ECG (PTB-XL) | Echo (EchoNet-Dynamic) | Blood / clinical |
|---|---|---|---|
| 1 | Load waveform, order 12 leads, convert to mV | Decode AVI / MP4 / DICOM with OpenCV | Parse report, map to source feature order |
| 2 | Validate values, shape and units | Resize frames to 256×256 | Convert units, reject unsafe values |
| 3 | 0.5 Hz zero-phase Butterworth high-pass | Sample 4 clips of 16 consecutive frames | Drop leakage columns |
| 4 | Resample to 100 Hz, first 10 s | Centre-crop to 224×224 | Median imputation fitted on development split |
| 5 | Per-lead z-score with training-fold statistics | ImageNet mean / std | Standard scaling (deep models) |
| Output | `12 × 1000` | `4 × 3 × 16 × 224 × 224` | Source-specific feature vector |

Applying the same high-pass filter and training statistics at inference matters: the PTB-XL test fold scores **0.925 / 0.922** (diagnostic / rhythm AUROC) through the served path, against **0.675 / 0.749** without them.

---

## 5. ECG models

### Served model: CNN + BiLSTM + temporal attention

1,018,255 trainable parameters.

```mermaid
flowchart LR
    I["Input<br/>12 × 1000"] --> C1["CNN block 1<br/>2× Conv1D, 128 ch, k=7<br/>MaxPool, dropout 0.3"]
    C1 --> C2["CNN block 2<br/>2× Conv1D, 128 ch, k=5<br/>MaxPool, dropout 0.3"]
    C2 --> L["2-layer BiLSTM<br/>128 per direction<br/>250 × 256"]
    L --> A["Temporal attention<br/>256 → 128 → 1"]
    A --> H["Shared head<br/>256 → 128, LayerNorm"]
    H --> D["Diagnostic head<br/>5 sigmoids"]
    H --> R["Rhythm head<br/>9 sigmoids"]
```

| Setting | Value |
|---|---|
| Optimiser | AdamW, learning rate 1e-4, weight decay 1e-4 |
| Batch size / epochs | 32 / up to 40, early stopping patience 10 (best epoch 23) |
| Stability | Gradient clipping 1.0, mixed precision, learning-rate reduction on plateau |
| Augmentation | Amplitude scaling 0.95–1.05, Gaussian noise (std 0.01), time shift |
| Splits | Patient-level; zero patient overlap between train, validation and test |

### Model comparison (diagnostic superclasses, held-out fold 10)

| Model | Macro AUROC | Macro AUPRC | Macro F1 | Precision | Recall |
|---|---|---|---|---|---|
| 1D CNN | 0.9176 | 0.7989 | 0.7307 | 0.7253 | 0.7467 |
| **CNN + BiLSTM + Attention** | **0.9254** | **0.8153** | **0.7421** | **0.7514** | 0.7387 |
| XResNet1D-34 (11.2 M parameters) | 0.9222 | 0.8034 | 0.7351 | 0.6813 | **0.8013** |

On the rhythm task XResNet1D leads (AUROC 0.953, AUPRC 0.594, macro F1 0.582, against 0.922, 0.584 and 0.551). CNN + BiLSTM + Attention was selected for its diagnostic results. A CNN-Transformer was also trained for comparison.

The served checkpoint is a retrained, calibration-ready run of the selected architecture: diagnostic AUROC **0.925**, AUPRC 0.814, F1 0.745; rhythm AUROC **0.921**, AUPRC 0.580, F1 0.514.

### Per-label results (served checkpoint)

| Diagnostic label | AUROC | AUPRC | F1 | Sensitivity | Specificity | Test positives |
|---|---|---|---|---|---|---|
| NORM (normal) | 0.951 | 0.932 | 0.865 | 0.924 | 0.835 | 964 |
| MI (myocardial infarction) | 0.924 | 0.831 | 0.716 | 0.660 | 0.938 | 553 |
| STTC (ST/T change) | 0.931 | 0.809 | 0.760 | 0.797 | 0.906 | 523 |
| CD (conduction disturbance) | 0.917 | 0.830 | 0.759 | 0.753 | 0.933 | 498 |
| HYP (hypertrophy) | 0.902 | 0.668 | 0.626 | 0.612 | 0.954 | 263 |

| Rhythm label | AUROC | AUPRC | F1 | Sensitivity | Specificity | Test positives |
|---|---|---|---|---|---|---|
| Sinus rhythm | 0.859 | 0.935 | 0.922 | 0.955 | 0.623 | 1678 |
| Atrial fibrillation | 0.981 | 0.876 | 0.815 | 0.842 | 0.983 | 152 |
| Atrial flutter | 0.964 | 0.648 | 0.364 | 0.571 | 0.995 | 7 |
| Sinus tachycardia | 0.993 | 0.850 | 0.828 | 0.939 | 0.987 | 82 |
| Sinus bradycardia | 0.952 | 0.539 | 0.487 | 0.453 | 0.988 | 64 |
| Sinus arrhythmia | 0.710 | 0.096 | 0.162 | 0.208 | 0.951 | 77 |
| PSVT | 0.998 | 0.361 | 0.167 | 1.000 | 0.991 | 2 |
| Bigeminy | 0.868 | 0.184 | 0.182 | 0.125 | 0.999 | 8 |
| Paced rhythm | 0.966 | 0.735 | 0.696 | 0.552 | 1.000 | 29 |

Labels with very few test positives (flutter, PSVT, bigeminy) have unreliable estimates.

---

## 6. Echocardiography models

### Served model: PanEcho, fine-tuned on EchoNet-Dynamic

A pretrained multi-view, multi-task echo model (Holste et al., JAMA 2025), about 42.0 M parameters.

```mermaid
flowchart LR
    I["4 clips<br/>16 frames, 224×224"] --> S["ConvNeXt-Tiny<br/>per frame, 768-d<br/>27.8 M params"]
    S --> P["Sinusoidal<br/>time encoding"]
    P --> T["Temporal Transformer<br/>4 layers, 8 heads<br/>14.2 M params"]
    T --> M["Mean pool<br/>over time"]
    M --> H["Task heads<br/>EF, LVEDV, LVESV"]
    H --> O["Average of 4 clips<br/>LVEF %"]
```

| Setting | Value |
|---|---|
| Loss | Variance-normalised MSE on EF, LVEDV and LVESV |
| Optimiser | AdamW, 5e-5 for heads and 5e-6 for backbone |
| Stability | Gradient clipping 1.0, mixed precision, learning-rate reduction on plateau |
| Selection | Early stopping on an internal holdout taken from the official training split |
| Calibration / test | Official validation split (204) / official test split (182) |

<img src="ml-service/artifacts/03_training/echo/echonet/selected_panecho/v1/training_history.png" alt="PanEcho fine-tuning loss curves" width="100%">

### Baseline: R(2+1)D-18

A Kinetics-400 3D ResNet (31.3 M parameters) with factorised spatial and temporal convolutions, using 32 frames at stride 4 and 112×112.

### Comparison on the same 182 test videos

| Metric | R(2+1)D-18 | **PanEcho** |
|---|---|---|
| EF MAE (points, lower is better) | 7.52 | **5.25** |
| EF RMSE (points, lower is better) | 9.28 | **7.20** |
| R² | 0.403 | **0.641** |
| EF < 50% accuracy | 0.846 | **0.896** |
| EF < 40% accuracy | 0.951 | 0.951 |
| AUROC, EF < 50% | 0.907 | **0.941** |
| AUROC, EF < 40% | 0.928 | **0.963** |
| Within ±10 EF points | 71% | **87%** |

PanEcho reduces EF error by about 30%. Only its EF output enters the disease registry. Its weights are licensed CC BY-NC-SA 4.0 (non-commercial).

---

## 7. Biomarker models

Four separate cohorts with different features and targets, so each target gets its own expert.

| Family | Configuration | Use |
|---|---|---|
| Logistic Regression | Balanced class weights | Selected for UCI-HF, Framingham and some MI targets |
| Random Forest | 300 trees, depth ≤ 8, min leaf 3, balanced | Selected for most MI targets |
| HistGradientBoosting | 200 iterations, 15 leaves, lr 0.05, L2 1.0 | Selected for Zheen |
| Stacked GBDT | XGBoost, LightGBM, CatBoost with logistic meta-learner | Benchmark |
| Multi-source ANN | Source adapters, shared Transformer, masked multi-task heads | Comparison |
| Per-source FT-Transformer | 64-d feature tokens, 3 layers, 4 heads | Comparison and service fallback |

The deployed expert is the candidate with the best development cross-validation AUROC (5-fold).

### Test results of the selected experts

| Cohort / target | Selected model | Test AUROC (95% CI) | Test positives | Platt calibrated |
|---|---|---|---|---|
| Zheen heart-attack label | HistGradientBoosting | 0.983 (0.951–1.000) | 121 | Yes |
| Framingham 10-year CHD | Logistic Regression | 0.696 (0.638–0.753) | 96 | Yes |
| UCI heart-failure death | Logistic Regression | 0.592 (0.398–0.803) | 14 | No |
| MI: atrial fibrillation | Logistic Regression | 0.699 (0.583–0.815) | 25 | Yes |
| MI: supraventricular tachycardia | Logistic Regression | 0.376 (0.295–0.446) | 3 | No |
| MI: ventricular tachycardia | Logistic Regression | 0.754 (0.507–0.902) | 6 | No |
| MI: ventricular fibrillation | Random Forest | 0.831 (0.722–0.931) | 10 | Yes |
| MI: AV block | Random Forest | 0.721 (0.583–0.865) | 8 | No |
| MI: pulmonary oedema (ICU) | Random Forest | 0.769 (0.665–0.848) | 17 | Yes |
| MI: pulmonary oedema | Random Forest | 0.806 (0.674–0.902) | 24 | Yes |
| MI: myocardial rupture | Random Forest | 0.746 (0.534–0.935) | 8 | No |
| MI: Dressler syndrome | Logistic Regression | 0.552 (0.422–0.683) | 11 | No |
| MI: chronic heart failure | Random Forest | 0.732 (0.655–0.798) | 59 | Yes |
| MI: recurrent MI | Random Forest | 0.606 (0.510–0.701) | 24 | No |
| MI: post-infarction angina | Logistic Regression | 0.575 (0.443–0.706) | 22 | Yes |

> [!WARNING]
> The Zheen score is not independent diagnostic skill: troponin > 0.01 ng/mL or CK-MB > 6.3 ng/mL alone reproduces that label with 98.7% accuracy.

Feature-impact and ROC / PR plots from the classical experiment pipeline:

<p align="center"><img src="ml-service/artifacts/metrics/biomarkers/cardiac_biomarker_pipeline/Zheen_shap_biomarkers.png" alt="SHAP summary for the Zheen experiment model" width="70%"></p>

<img src="ml-service/artifacts/metrics/biomarkers/cardiac_biomarker_pipeline/Framingham_roc_pr.png" alt="Framingham ROC and precision-recall curves" width="100%">

---

## 8. Calibration

A sigmoid score is not a probability, so each specialist is calibrated separately.

```mermaid
flowchart LR
    A[Reserved calibration split] --> B{"≥ 30 rows, ≥ 10 per class,<br/>AUROC CI excludes 0.5?"}
    B -->|yes| C[Platt scaling]
    B -->|no| D[Stays a raw model score]
    C --> E["Untouched test split<br/>Brier, log loss, ECE"]
    C --> F["Bound to checkpoint<br/>SHA-256"]
```

- **19 of 29** classification targets are Platt-calibrated. The UCI cohort is always left uncalibrated.
- **Echo:** 90% split-conformal interval fitted on 204 videos. Test coverage **92.9%**, mean width 24.3 EF points (about ±12).

| Target | Brier raw → calibrated | ECE raw → calibrated |
|---|---|---|
| Framingham 10-year CHD | 0.207 → 0.118 | 0.272 → 0.019 |
| ECG NORM | 0.105 → 0.088 | 0.091 → 0.025 |
| ECG sinus arrhythmia | 0.049 → 0.033 | 0.115 → 0.001 |

<p align="center"><img src="ml-service/artifacts/05_calibration_fusion/selected_models/v1/biomarker_ten_year_chd_risk_reliability.png" alt="Framingham reliability diagram, raw against Platt" width="60%"></p>

Full tables: [calibration report](ml-service/artifacts/05_calibration_fusion/selected_models/v1/calibration_report.md).

---

## 9. Decision-level fusion

A [disease registry](ml-service/config/disease_registry.yaml) of 27 endpoints routes each one to its primary modality.

| Stage | Evidence | What becomes available |
|---|---|---|
| 1 | Blood | Zheen heart-attack label score, Framingham 10-year CHD risk |
| 2 | + ECG | ST/T abnormalities, atrial fibrillation, sinus bradycardia, conduction disturbance, hypertrophy |
| 3 | + Echo | LVEF with interval, EF < 50% and EF < 40% flags |

**Rules**

1. Never average or multiply modality probabilities.
2. The primary modality owns the estimate; others appear as supporting signals.
3. Uncalibrated or unverified output is a "model score", not a patient risk percentage.
4. Agreement between modalities never raises confidence, which stays **LOW**.
5. A missing modality produces a recommendation to upload it.
6. Unsupported conditions are stated, never guessed.

**Example (blood and ECG uploaded, no echo):** the calibrated Zheen label probability is primary; the PTB-XL MI signal is shown separately; no combined probability is claimed; an echo is recommended for EF-dependent endpoints.

---

## 10. Explainable AI

| Modality | Method | Shows |
|---|---|---|
| Blood | SHAP on the selected expert | Which values raised or lowered the score |
| ECG | Integrated Gradients | Which leads and time points drove each output |
| Echo | Temporal window occlusion | How much EF changes when frames are masked |

### ECG: lead importance

<img src="docs/images/xai-ecg-leads.png" alt="Integrated Gradients lead importance for NORM" width="100%">

### ECG: importance over time

Attribution peaks line up with the QRS complexes.

<img src="docs/images/xai-ecg-time.png" alt="Integrated Gradients temporal importance for NORM" width="100%">

### Echo: temporal occlusion

<img src="docs/images/xai-echo-occlusion.png" alt="EF change under temporal window occlusion" width="100%">

Explanations summarise model sensitivity. They are not causal or clinical localisation, and there is no fusion-level attribution because there is no trained fusion model.

Optional Gemini next-step suggestions receive only whitelisted result fields, never raw files or identifiers, and cannot change any probability.

---

## 11. Tech stack and repository layout

| Layer | Technologies |
|---|---|
| Client | Next.js 16, React 19, TypeScript, Tailwind CSS 4, Clerk, lucide-react |
| Server | Express 5, TypeScript, Prisma 7, PostgreSQL, Clerk, Cloudinary, Multer |
| ML service | FastAPI, PyTorch, scikit-learn, SHAP, wfdb, pydicom, pyedflib, OpenCV |
| Optional | Gemini, Pinecone, Tesseract OCR |

```text
CardioFusion-XAI/
├── client/                 Next.js web workspace
├── server/                 Express API, Prisma schema, migrations
├── ml-service/
│   ├── api/                FastAPI app
│   ├── src/                ingestion, preprocessing, models, calibration, fusion, XAI
│   ├── config/             configuration and disease registry
│   ├── notebooks/          EDA → preprocessing → training → evaluation → calibration → XAI
│   ├── artifacts/          metrics, plots, reports
│   └── tests/
├── docs/images/            README images
└── LICENSE
```

Detailed guides: [client](client/README.md) · [server](server/README.md) · [ml-service](ml-service/README.md) · [folder structure](ml-service/folder_structure.txt) · [notebook workflow](ml-service/NOTEBOOK_WORKFLOW_INDEX.md)

---

## 12. Getting started

### Prerequisites

- Node.js 20.19 or newer
- Python 3.10 – 3.13
- PostgreSQL
- A [Clerk](https://clerk.com) application and a [Cloudinary](https://cloudinary.com) account
- Model checkpoints in `ml-service/checkpoints/` (not stored in Git)
- Optional: Tesseract OCR, Gemini API key, Pinecone index

Commands use PowerShell. Run each service in its own terminal from the repository root.

### ML service (`:3002`)

```powershell
cd ml-service
python -m venv .venv-cardio
.\.venv-cardio\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -m api.main
```

### Server (`:4000`)

```powershell
cd server
if (-not (Test-Path .env)) { Copy-Item .env.example .env }   # then fill in the values
npm install
npm run prisma:generate
npm run prisma:deploy
npm run dev
```

### Client (`:3000`)

```powershell
cd client
if (-not (Test-Path .env)) { Copy-Item .env.example .env }   # then fill in the values
npm install
npm run dev
```

### Environment variables

| File | Required | Optional |
|---|---|---|
| [client/.env.example](client/.env.example) | `NEXT_PUBLIC_CLERK_PUBLISHABLE_KEY`, `NEXT_PUBLIC_SERVER_URL` | `CLERK_SECRET_KEY` |
| [server/.env.example](server/.env.example) | `DATABASE_URL`, `CLERK_PUBLISHABLE_KEY`, `CLERK_SECRET_KEY`, `CLOUDINARY_*` | `PORT`, `CLIENT_URL`, `ML_SERVICE_URL`, `ML_EXPLAIN`, `GEMINI_*` |
| [ml-service/.env.example](ml-service/.env.example) | none | Host, port, device, `GEMINI_*`, `PINECONE_*`, checkpoint overrides |

Never commit `.env` files or put secrets in `NEXT_PUBLIC_*` variables.

---

## 13. API

| Service | Method and route | Purpose |
|---|---|---|
| Server | `GET /health` | Liveness |
| Server | `GET`, `PATCH /api/profile` | User profile |
| Server | `GET`, `POST /api/reports` | List reports, upload and assess |
| Server | `GET /api/reports/:id` | One report |
| ML | `GET /v1/health` | Device and loaded models |
| ML | `GET /v1/registry` | Disease registry |
| ML | `POST /v1/inference` | `{ biomarkers, ecg, echo, explain }` |

| Upload | Formats |
|---|---|
| Blood report | PDF, JPG, JPEG, PNG |
| ECG | DICOM, WFDB (`.dat` + `.hea`), CSV, EDF |
| Echo | AVI, MP4, multi-frame DICOM |

Blood reports are parsed line by line and converted to training units. Troponin without a unit, high-sensitivity troponin and out-of-range values are rejected with a reason, never guessed.

---

## 14. Testing

| Service | Command |
|---|---|
| Client | `npm run lint` and `npm run build` |
| Server | `npm run build` and `npm test` |
| ML service | `python -m pytest -q` |

---

## 15. Limitations and future work

**Limitations**

- No patient has blood, ECG and echo data together, so there is no learned joint model.
- Only 1,530 of 10,030 EchoNet-Dynamic videos were available.
- The Zheen label is close to a troponin / CK-MB rule.
- Several rare labels have very few test positives.
- No external or prospective clinical validation.

**Future work**

- A paired cohort and learned fusion
- Training on the full EchoNet-Dynamic dataset
- External validation
- An API adapter for the MI-complication models

---

## 16. Team

**Group 8**, Department of Computer Science and Engineering, Punjab Engineering College (Deemed to be University), Chandigarh. End-semester major project, 2026–27.

| Member | Primary responsibility |
|---|---|
| Harshit Srivastava | Research, biomarker ANN, echo R(2+1)D, ECG XResNet1D and CNN-BiLSTM, fusion |
| Kavya Sharma | Research, ECG 1D CNN, PanEcho tuning, fusion |
| Piyush Goyal | Research, data preprocessing, biomarker FT-Transformer, fusion |
| Aditya Chauhan | Research, exploratory data analysis, full-stack web development, XAI |

**Mentor:** Dr. Satnam Kaur

---

## 17. License and references

Code is released under the [MIT License](LICENSE) © 2026 Harshit Srivastava. Datasets and pretrained weights keep their own terms.

- Wagner et al., *PTB-XL, a large publicly available electrocardiography dataset*, Scientific Data, 2020
- Ouyang et al., *Video-based AI for beat-to-beat assessment of cardiac function* (EchoNet-Dynamic), Nature, 2020
- Holste et al., *Complete AI-enabled echocardiography interpretation with multitask deep learning* (PanEcho), JAMA, 2025

---

<p align="center">Made with ❤️ by <b>Harshit</b></p>
