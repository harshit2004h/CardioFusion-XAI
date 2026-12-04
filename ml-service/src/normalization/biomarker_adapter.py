from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.extraction.schemas import DocumentExtraction, ExtractedTest
from src.extraction.units import to_training_unit


@dataclass(frozen=True)
class BiomarkerInput:
    source: str
    values: np.ndarray
    feature_names: tuple[str, ...]
    task: str
    missing_features: tuple[str, ...]
    # Feature -> why an extracted value for it could not be used (unit, range, ...).
    rejected_features: dict[str, str] = field(default_factory=dict)


SOURCE_SCHEMAS: dict[str, tuple[tuple[str, ...], str, str]] = {
    "zheen": (
        ("age", "gender", "heart_rate", "systolic_bp", "diastolic_bp", "blood_glucose", "ck_mb", "troponin"),
        "acute_mi",
        "zheen_acute_mi",
    ),
    "uci_heart_failure": (
        ("age", "anaemia", "creatinine_phosphokinase", "diabetes", "ejection_fraction", "high_blood_pressure", "platelets", "serum_creatinine", "serum_sodium", "sex", "smoking"),
        "hf_mortality",
        "uci_heart_failure_hf_mortality",
    ),
    "framingham": (
        ("sex", "age", "education", "current_smoker", "cigarettes_per_day", "bp_medication", "prevalent_stroke", "prevalent_hypertension", "diabetes", "total_cholesterol", "systolic_bp", "diastolic_bp", "bmi", "heart_rate", "glucose"),
        "ten_year_chd_risk",
        "framingham_ten_year_chd_risk",
    ),
}

# Same measured quantity, named differently by the source datasets (all coded
# identically: sex 1 = male; glucose mg/dL; smoking / hypertension 0/1).
SYNONYMS: tuple[tuple[str, ...], ...] = (
    ("gender", "sex"),
    ("blood_glucose", "glucose"),
    ("smoking", "current_smoker"),
    ("high_blood_pressure", "prevalent_hypertension"),
)


def _normalised(test: ExtractedTest) -> tuple[float | None, str | None]:
    """Value in the training unit, or (None, reason). Converts tests built outside the parser too."""
    if test.unit_status is None and test.value is not None:
        result = to_training_unit(str(test.canonical_candidate), float(test.value), test.unit)
        return result.value, result.reason
    return test.normalized_value, test.rejection_reason


def select_biomarker_input(extraction: DocumentExtraction) -> BiomarkerInput | None:
    values: dict[str, float] = {}
    rejected: dict[str, str] = {}
    for test in extraction.tests:
        if not test.canonical_candidate or test.value is None:
            continue
        value, reason = _normalised(test)
        if value is None:
            rejected.setdefault(test.canonical_candidate, reason or "value could not be used")
        elif test.canonical_candidate not in values:  # first usable occurrence wins
            values[test.canonical_candidate] = float(value)
    for group in SYNONYMS:
        known = next((values[name] for name in group if name in values), None)
        if known is not None:
            for name in group:
                values.setdefault(name, known)
                rejected.pop(name, None)
    candidates: list[tuple[int, str, tuple[str, ...], str, str]] = []
    for source, (features, task, calibration_task) in SOURCE_SCHEMAS.items():
        present = sum(feature in values for feature in features)
        candidates.append((present, source, features, task, calibration_task))
    present, source, features, task, _ = max(candidates, key=lambda item: item[0])
    missing = tuple(feature for feature in features if feature not in values)
    relevant_rejections = {feature: rejected[feature] for feature in features if feature in rejected and feature not in values}
    if present < len(features):
        return BiomarkerInput(source, np.empty((0,), dtype=np.float32), features, task, missing, relevant_rejections)
    return BiomarkerInput(
        source, np.asarray([values[feature] for feature in features], dtype=np.float32), features, task, (), {}
    )
