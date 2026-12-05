# CardioFusion-XAI ML service

PyTorch and FastAPI service of [CardioFusion-XAI](../README.md) for cardiovascular research signals from three modalities: blood/clinical data, 12-lead ECG and echocardiography.

> This is a research implementation, **not a clinical diagnostic device**.

## Contents

- [Quick start](#quick-start)
- [API](#api)
- [Pipeline](#pipeline)
- [Input handling](#input-handling)
- [Datasets](#datasets)
- [Models](#models)
- [Calibration and confidence](#calibration-and-confidence)
- [Fusion](#fusion)
- [Disease registry](#disease-registry)
- [Explainability](#explainability)
- [Training and evaluation](#training-and-evaluation)
- [Testing](#testing)
- [Limitations](#limitations)

Related: [folder structure](folder_structure.txt) · [notebook workflow](NOTEBOOK_WORKFLOW_INDEX.md)

## Quick start

Requires Python 3.10 – 3.13. CUDA is used when a suitable PyTorch build is installed.

```powershell
cd ml-service
python -m venv .venv-cardio
.\.venv-cardio\Scripts\Activate.ps1        # Linux/macOS: source .venv-cardio/bin/activate
python -m pip install -e ".[dev]"          # with Jupyter: ".[dev,notebooks]"
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
python -m api.main
```

The service listens on `http://localhost:3002`. Configuration is described in [.env.example](.env.example). Reading image blood reports also needs the Tesseract OCR program.

### Checkpoints and data

Model weights and datasets are not stored in Git. The service reads:

```text
checkpoints/biomarkers/<dataset>/<target>/selected_gbdt_stacking/v1/model.joblib
checkpoints/ecg/ptbxl/selected_cnn_bilstm/v1/model.pt
checkpoints/echo/echonet/selected_panecho/v1/model.pt
checkpoints/calibration/selected_models/v1/manifest.json
```

`GET /v1/health` reports which models actually loaded.

Check for a GPU:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

## API

| Method | Route | Description |
|---|---|---|
| `GET` | `/health` | Liveness |
| `GET` | `/v1/health` | Device and loaded-artifact status |
| `GET` | `/v1/registry` | Configured disease registry |
| `POST` | `/v1/inference` | Run inference on uploaded files |
| `POST` | `/predict` | Evaluate supplied modality predictions with the fusion engine |

Interactive documentation is at `http://localhost:3002/docs`.

`POST /v1/inference` needs at least one of `biomarkers`, `ecg` or `echo`, each with an HTTPS `url`:

```json
{
  "ecg": {
    "url": "https://example.com/record.dat",
    "header_url": "https://example.com/record.hea",
    "filename": "record.dat",
    "header_filename": "record.hea"
  },
  "echo": { "url": "https://example.com/study.avi" },
  "explain": true
}
```

`ecg.sampling_rate` can be supplied for text files without a time column.

## Pipeline

```text
Upload references
      │
      ▼
Ingestion      download to request-local temp files, check content signatures
      │
      ▼
Preprocessing  convert to the exact training representation
      │
      ▼
Models         blood expert · ECG expert · echo expert
      │
      ▼
Calibration    applied only when a matching artifact exists
      │
      ▼
Registry       staged, rule-based decision-level fusion
      │
      ▼
XAI + advice   per-modality explanations, optional next-step suggestions
```

Temporary files are removed after processing. Modalities can be uploaded in stages (blood, then ECG, then echo); the assessment updates as evidence is added, and missing modalities can produce recommendations.

## Input handling

| Modality | Supported uploads |
|---|---|
| Blood / serum | PDF, JPG, JPEG, PNG |
| ECG | DICOM, WFDB (DAT + HEA), CSV, EDF |
| Echo | AVI, MP4, multi-frame DICOM |

SCP-ECG is a binary format with no parser here, so it is rejected rather than misread. A DICOM file must contain usable modality data, and ECG text without waveform data is rejected.

### ECG input contract

`src/preprocessing/ecg/model_input.py` reproduces `notebooks/02_preprocessing/02_ptbxl_ecg_preprocessing.ipynb` step for step:

1. Leads are selected and ordered I, II, III, aVR, aVL, aVF, V1–V6 by their labels in the file (WFDB `sig_name`, EDF labels, DICOM channel source, CSV header). Unlabelled files are assumed to be in standard order, and the response says so.
2. Amplitudes are converted to millivolts from the declared unit (WFDB/EDF/DICOM), or inferred for unlabelled CSV.
3. Zero-phase 3rd-order Butterworth high-pass at 0.5 Hz, at the source sampling rate.
4. `scipy.signal.resample_poly` to 100 Hz, first 10 s. Shorter recordings are rejected.
5. Per-lead z-score with the PTB-XL **training-fold** mean and standard deviation from `config/ecg_model_input.json`, which is bound to the checkpoint's SHA-256. Without a matching file the ECG model is not served, and `/v1/health` reports why.

CSV sampling rate comes from a `time`/`ms` column, the request field `ecg.sampling_rate`, or a standard rate inferred from a 10-second recording; otherwise the file is rejected. After retraining, regenerate the contract with `python scripts/export_ecg_model_input.py`.

On the 2,203-record PTB-XL test fold this path gives diagnostic macro-AUROC 0.925 and rhythm macro-AUROC 0.922 from both the 100 Hz and 500 Hz WFDB files. The earlier path without steps 3 and 5 gave 0.675 / 0.749. The preprocessing directory name `100hz_record_zscore` is historical; the checkpoint was trained with train-global z-score.

### Blood-report parsing and units

`src/extraction/document.py` parses each line separately, accepts only whitelisted units, never splits a number, reads `BP 140/90` and `Male`/`Yes`/`No` values, and ignores qualified analytes such as "urine creatinine". `src/extraction/units.py` converts values to the training unit (for example glucose mmol/L → mg/dL, creatinine µmol/L → mg/dL, platelets 10⁹/L → /µL) and checks plausible ranges.

Unusable values are returned with a reason under `modalities.biomarkers.details.rejected_values`, never guessed:

- troponin without a printed unit (ng/mL and ng/L differ 1000×);
- high-sensitivity troponin (ng/L, pg/mL or labelled "hs"): the Zheen label behaves like a ~0.01 ng/mL conventional-assay cut-off, below many healthy hs-troponin values;
- CK-MB activity in U/L (the model was trained on CK-MB mass in ng/mL);
- any unknown unit or out-of-range value.

Reports are mapped to the Zheen, UCI Heart Failure or Framingham feature order when every required field is present. Incomplete reports return `partial_extraction` with the missing fields. No clinical value is filled with zero or a language-model guess.

## Datasets

The project uses six datasets. They contain **no paired patients** across blood, ECG and echo. No CCTA data is used.

| Dataset | Modality | Endpoint | Notes |
|---|---|---|---|
| Zheen Heart Attack | Blood | Binary heart-attack label | See label circularity below |
| UCI Heart Failure Clinical Records | Blood | Death event in diagnosed heart failure | `time` excluded; not reported by the service |
| MI Complications | Blood | Post-MI complications and outcomes | Offline research only |
| Framingham Heart Study | Blood | 10-year CHD risk (`TenYearCHD`) | Fixed-horizon risk, not a diagnosis |
| PTB-XL | ECG | Diagnostic superclasses and rhythm labels | Multi-label |
| EchoNet-Dynamic | Echo | Ejection fraction | 1,530 of 10,030 videos available locally |

**Zheen label circularity.** Troponin > 0.01 ng/mL or CK-MB > 6.3 ng/mL reproduces the label with 98.7% accuracy (depth-2 tree on the full dataset). The near-perfect test Brier score (0.014) reflects that rule, not independent diagnostic skill, and the registry returns this limitation with every `acute_mi` result.

**UCI heart failure.** `DEATH_EVENT` is observed over differing follow-up periods, so the classifier does not model timing or censoring. Held-out test AUROC is 0.59 (95% CI 0.40–0.80, 14 events), so the registry marks `hf_mortality` unsupported.

**MI complications.** These patients already had a myocardial infarction, so the labels are not general-population diagnoses. Prediction time is the end of hospital day 1. All outcome columns and day-2/day-3 variables (`R_AB_2_n`, `R_AB_3_n`, `NA_R_2_n`, `NA_R_3_n`, `NOT_NA_2_n`, `NOT_NA_3_n`) are excluded from predictors, including the `OTEK_LANC` outcome that an earlier misspelling had leaked in. There is no inference adapter for this dataset yet.

## Models

### Blood / clinical

A separate estimator is selected for each source and binary target. The service loads the matching source-specific joblib model, and uses the FT-Transformer only as a fallback.

### ECG

CNN + BiLSTM + Attention on 12-lead waveforms, with multi-label sigmoid outputs: five diagnostic superclasses (NORM, MI, STTC, CD, HYP) and nine rhythm labels. It has no output for specific AV-block, bundle-branch or fascicular-block labels, so those registry entries are unsupported and the CD superclass is reported instead. The 1D CNN, XResNet1D and CNN-Transformer models are kept for research comparison only.

### Echo

PanEcho (Holste et al., JAMA 2025), a pretrained multi-task echo video model (ConvNeXt-Tiny frame encoder, temporal Transformer, 40 task heads), is used when its checkpoint is present: 16 consecutive frames at 224×224, ImageNet-normalised, 4 clips averaged. Otherwise the R(2+1)D-18 baseline with input `(3, 32, 112, 112)` is used. Select with `ECHO_MODEL_BACKEND=auto|panecho|r2plus1d`.

Only the EF output enters the disease registry. Other PanEcho heads are returned under `extraction.echo.panecho_auxiliary` as non-validated research outputs. PanEcho weights are licensed CC BY-NC-SA 4.0 (non-commercial).

```powershell
# 1. install the weights (accepts panecho.pt or panecho.pt.zip)
python scripts/prepare_panecho_checkpoint.py --source C:\path\to\panecho.pt.zip

# 2. zero-shot EchoNet-Dynamic evaluation of the EF head
python -m src.evaluation.evaluate_echo_panecho --data-root data/raw/echo/echonet --tag zero_shot

# 3. optional fine-tuning (GPU recommended)
python -m src.training.train_echo_panecho --data-root data/raw/echo/echonet

# 4. start the API; /v1/health shows loaded_panecho_pretrained or loaded_panecho_finetuned
python -m api.main
```

## Calibration and confidence

A sigmoid output is not automatically a real-world probability.

- Platt scaling is fitted on reserved calibration predictions. Brier score, log loss, ECE and test-set bootstrap intervals are reported.
- A target is calibrated only with at least 30 calibration rows, at least 10 examples of each class, and a calibration-split AUROC 95% CI that excludes 0.5. Dressler syndrome and recurrent MI fail the last test. The UCI cohort is always left uncalibrated.
- Calibration artifacts are accepted only when their SHA-256 matches the exact model checkpoint.
- Uncalibrated outputs are returned as model scores, not patient-risk percentages.
- EF intervals use split-conformal calibration on the served predictor, giving nominal marginal coverage under exchangeability, not patient-specific uncertainty. They are fitted with `scripts/export_panecho_predictions.py` and withheld if the served clip count differs.
- Confidence stays **LOW**. A 0.5 threshold is a configured decision rule, not a clinical action threshold.

Full results: [calibration report](artifacts/05_calibration_fusion/selected_models/v1/calibration_report.md).

![Reliability diagram for 10-year CHD risk](artifacts/05_calibration_fusion/selected_models/v1/biomarker_ten_year_chd_risk_reliability.png)

## Fusion

Fusion is **decision-level and rule-based**. Scores are not averaged or multiplied, and no combined probability is invented without paired training data.

1. Each modality produces its own output.
2. A matching calibrator is applied when available.
3. The registry names the primary modality for each condition.
4. Confirmatory decisions are compared only when both outputs are calibrated.
5. Agreement never raises confidence.

Example:

```text
Blood  Zheen heart-attack cohort label = 91%   (primary, if calibrated)
ECG    PTB-XL MI superclass signal             (supporting, shown separately)
Result 91% primary estimate, confidence LOW, no combined probability
```

## Disease registry

[config/disease_registry.yaml](config/disease_registry.yaml) is the single source of truth.

| Primary modality | Active (research-only) entries |
|---|---|
| Blood | Zheen heart-attack label score, 10-year CHD risk |
| ECG | ST/T abnormalities, atrial fibrillation, sinus bradycardia, conduction disturbance, hypertrophy |
| Echo | Left ventricular ejection fraction, reduced EF flag below 50%, reduced EF flag below 40% |

All other entries, including myocardial ischemia, VT/VF, AV block, bundle branch blocks, HFrEF, heart-failure mortality and the post-MI complications, are marked unsupported. EF alone does not establish cardiomyopathy or heart failure.

## Explainability

Requested with `"explain": true`. The Express server sends it by default (disable with `ML_EXPLAIN=false`).

| Modality | Method | Output |
|---|---|---|
| Blood | SHAP on the selected model | Feature contributions |
| ECG | Integrated Gradients on the top outputs | Lead and time sensitivity; the zero baseline is each lead's training mean |
| Echo | Temporal window occlusion | Change in EF per frame window |

These summarise model sensitivity. They are not causal or clinical localisation evidence, and there is no fusion-level attribution.

## Gemini and Pinecone (optional)

Gemini recommendations are generated after model outputs, calibration and fusion, and returned under `gemini_recommendations` with `source` set to `gemini` or `local_fallback`. Gemini receives only whitelisted result fields (disease name, model risk, confidence, status, primary and detected modalities), never raw reports, waveforms, frames or patient identifiers. It cannot change probabilities or create results.

Pinecone can add explanation context when configured. It never contributes to probabilities.

## Training and evaluation

The research workflow is notebook-first. Follow the order in [NOTEBOOK_WORKFLOW_INDEX.md](NOTEBOOK_WORKFLOW_INDEX.md):

```text
01_eda → 02_preprocessing → 03_training → 04_evaluation → 05_calibration_fusion → 06_explainability
```

Script entry points also exist:

```powershell
python -m src.training.train_biomarkers
python -m src.training.train_ecg
python -m src.training.train_echo
python -m src.training.train_echo_panecho --data-root data/raw/echo/echonet
```

## Testing

```powershell
python -m pytest -q
python -m pytest --cov=src --cov=api
```

## Limitations

- No dataset pairs blood, ECG and echo for the same patient.
- Some datasets represent specific populations.
- Post-MI complication models apply only to patients like those in that cohort.
- Rare labels have limited statistical power, and dataset shift can reduce performance.
- Diagnosis requires qualified medical interpretation and may need further investigation.

## Data integrity rules

1. Never invent labels that do not exist in the training data.
2. Never treat risk factors as direct diagnostic biomarkers.
3. Never use leakage-prone variables as predictors.
4. Never fabricate multimodal pairing.
5. Never turn arbitrary network scores into "clinical percentages".
6. Keep validation metrics per disease and keep modality evidence visible.
7. Report explicitly when a condition is unsupported or needs more evidence.

## License

Code is released under the [MIT License](../LICENSE). Dataset and pretrained-weight terms belong to their providers and must be reviewed before use or redistribution.

---

<p align="center">Made with ❤️ by <b>Harshit</b></p>
