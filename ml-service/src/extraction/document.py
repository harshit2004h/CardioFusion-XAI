"""Extract labelled numeric and categorical values from blood-report text.

Parsing rules (each fixes a failure seen with the previous single-regex parser):

* Lines are parsed independently, so a value on one line can never take the next
  line's label as its unit.
* Units are matched only from a whitelist, so a unit can never swallow a label
  that follows on the same line ("Age 63 Gender 1").
* A number is never split: "Serum sodium 137" yields 137, not label "...13", value 7.
* "BP 140/90" yields systolic and diastolic values; "Gender: Male", "Smoker: Yes"
  yield 1/0 codes.
* Every recognised value is converted to the model's training unit
  (``src.extraction.units``); high-sensitivity troponin, values with unknown or
  ambiguous units, or values outside
  plausible ranges, are kept in the extraction with a rejection reason and are
  never fed to a model.
"""
from __future__ import annotations

import re
from pathlib import Path

from src.ingestion.dicom import read_document

from .schemas import DocumentExtraction, ExtractedTest
from .units import HS_TROPONIN_REASON, KNOWN_UNIT_TOKENS, to_training_unit


def normalise_label(label: str) -> str:
    text = re.sub(r"\(.*?\)|\[.*?\]", " ", str(label)).lower()
    text = re.sub(r"[-_.,:#*]+", " ", text)
    return " ".join(text.split())


_RAW_ALIASES = {
    "age": "age",
    "gender": "gender",
    "sex": "sex",
    "male": "sex",
    "heart rate": "heart_rate",
    "heart_rate": "heart_rate",
    "pulse": "heart_rate",
    "pulse rate": "heart_rate",
    "hr": "heart_rate",
    "impluse": "heart_rate",
    "systolic blood pressure": "systolic_bp",
    "systolic bp": "systolic_bp",
    "systolic": "systolic_bp",
    "sbp": "systolic_bp",
    "sysbp": "systolic_bp",
    "diastolic blood pressure": "diastolic_bp",
    "diastolic bp": "diastolic_bp",
    "diastolic": "diastolic_bp",
    "dbp": "diastolic_bp",
    "diabp": "diastolic_bp",
    "blood sugar": "blood_glucose",
    "blood glucose": "blood_glucose",
    "random blood sugar": "blood_glucose",
    "random blood glucose": "blood_glucose",
    "glucose": "glucose",
    "plasma glucose": "glucose",
    "education": "education",
    "cigarettes per day": "cigarettes_per_day",
    "cigsperday": "cigarettes_per_day",
    "current smoker": "current_smoker",
    "currentsmoker": "current_smoker",
    "smoker": "current_smoker",
    "bp meds": "bp_medication",
    "bpmeds": "bp_medication",
    "bp medication": "bp_medication",
    "antihypertensive medication": "bp_medication",
    "prevalent stroke": "prevalent_stroke",
    "prevalentstroke": "prevalent_stroke",
    "prior stroke": "prevalent_stroke",
    "prevalent hypertension": "prevalent_hypertension",
    "prevalenthyp": "prevalent_hypertension",
    "hypertension": "prevalent_hypertension",
    "diabetes": "diabetes",
    "diabetes mellitus": "diabetes",
    "total cholesterol": "total_cholesterol",
    "cholesterol total": "total_cholesterol",
    "cholesterol": "total_cholesterol",
    "totchol": "total_cholesterol",
    "bmi": "bmi",
    "body mass index": "bmi",
    "anaemia": "anaemia",
    "anemia": "anaemia",
    "creatinine phosphokinase": "creatinine_phosphokinase",
    "creatine phosphokinase": "creatinine_phosphokinase",
    "creatine kinase": "creatinine_phosphokinase",
    "creatine kinase total": "creatinine_phosphokinase",
    "total ck": "creatinine_phosphokinase",
    "cpk": "creatinine_phosphokinase",
    "ejection fraction": "ejection_fraction",
    "lvef": "ejection_fraction",
    "ef": "ejection_fraction",
    "high blood pressure": "high_blood_pressure",
    "platelets": "platelets",
    "platelet count": "platelets",
    "plt": "platelets",
    "serum creatinine": "serum_creatinine",
    "s creatinine": "serum_creatinine",
    "creatinine": "serum_creatinine",
    "smoking": "smoking",
    "troponin": "troponin",
    "troponin i": "troponin",
    "ctni": "troponin",
    "tni": "troponin",
    "hs troponin i": "troponin",
    "hs ctni": "troponin",
    "high sensitivity troponin i": "troponin",
    "ck mb": "ck_mb",
    "ckmb": "ck_mb",
    "ck mb mass": "ck_mb",
    "sodium": "serum_sodium",
    "serum sodium": "serum_sodium",
    "na+": "serum_sodium",
    "na": "serum_sodium",
}
ALIASES = {normalise_label(key): value for key, value in _RAW_ALIASES.items()}

# Leading words that change the analyte, so the alias must not be matched by
# dropping them ("Urine creatinine" is not serum creatinine).
_BLOCKING_QUALIFIERS = {"urine", "urinary", "csf", "fluid", "24h", "24", "ratio", "spot", "troponin t", "tnt", "ctnt"}

_UNIT_PATTERN = "|".join(re.escape(token) for token in sorted(set(KNOWN_UNIT_TOKENS), key=len, reverse=True))
_VALUE = r"(?<![A-Za-z0-9.])(?P<value>-?\d+(?:\.\d+)?)(?![\d.])"
_NUMERIC_RE = re.compile(
    r"(?P<label>[A-Za-z][A-Za-z0-9 +_./()\[\]-]*?)\s*[:=]?\s*" + _VALUE
    + r"(?:[ \t]*(?P<unit>" + _UNIT_PATTERN + r")(?![A-Za-z0-9]))?",
    re.IGNORECASE,
)
_BP_RE = re.compile(
    r"(?P<label>blood pressure|bp)\s*[:=]?\s*(?P<sys>\d{2,3})\s*/\s*(?P<dia>\d{2,3})\s*(?P<unit>mm\s?hg)?",
    re.IGNORECASE,
)
_CATEGORICAL_RE = re.compile(
    r"(?P<label>[A-Za-z][A-Za-z0-9 +_./()-]*?)(?:\s*[:=]\s*|\s+)"
    # "(?![/\w])" keeps "N/A" or "Mild" from being read as "No" / "Male".
    r"(?P<word>male|female|m|f|yes|no|y|n|true|false|positive|negative|present|absent)(?![/\w])",
    re.IGNORECASE,
)
_CATEGORICAL_VALUES = {
    "male": 1.0, "m": 1.0, "female": 0.0, "f": 0.0,
    "yes": 1.0, "y": 1.0, "true": 1.0, "positive": 1.0, "present": 1.0,
    "no": 0.0, "n": 0.0, "false": 0.0, "negative": 0.0, "absent": 0.0,
}
_SEX_FEATURES = {"gender", "sex"}


def canonical_feature(label: str) -> str | None:
    """Exact alias match, then the longest alias that ends the label (unless a qualifier blocks it)."""
    key = normalise_label(label)
    if key in ALIASES:
        return ALIASES[key]
    words = key.split()
    for start in range(1, len(words)):
        dropped = " ".join(words[:start])
        if any(word in _BLOCKING_QUALIFIERS for word in words[:start]) or dropped in _BLOCKING_QUALIFIERS:
            return None
        candidate = " ".join(words[start:])
        if candidate in ALIASES:
            return ALIASES[candidate]
    return None


def _unit_from_label(label: str) -> str | None:
    """'Troponin I (ng/mL)' -> 'ng/mL'."""
    match = re.search(r"[(\[]\s*([^()\[\]]+?)\s*[)\]]", label)
    if match and match.group(1).lower() in {token.lower() for token in KNOWN_UNIT_TOKENS}:
        return match.group(1)
    return None


def _make_test(label: str, value: float, unit: str | None, *, categorical_word: str | None = None) -> ExtractedTest:
    canonical = canonical_feature(label)
    unit = unit or _unit_from_label(label)
    test = ExtractedTest(
        canonical_candidate=canonical,
        source_label=" ".join(label.split()).strip(" -_:"),
        value=value,
        unit=unit,
        confidence=0.85 if canonical else 0.50,
    )
    if canonical is None:
        return test
    if categorical_word is not None and canonical not in _SEX_FEATURES and categorical_word.lower() in {"male", "female", "m", "f"}:
        test.rejection_reason = f"'{categorical_word}' is not a valid value for {canonical}."
        test.unit_status = "rejected"
        return test
    if categorical_word is not None and canonical in _SEX_FEATURES and categorical_word.lower() not in {"male", "female", "m", "f"}:
        test.rejection_reason = f"'{categorical_word}' is not a valid value for {canonical}."
        test.unit_status = "rejected"
        return test
    if canonical == "troponin" and re.search(r"\bhs\b|high[\s-]*sensitiv", label, re.IGNORECASE):
        test.unit_status = "rejected"
        test.rejection_reason = HS_TROPONIN_REASON
        return test
    normalised = to_training_unit(canonical, value, unit)
    test.normalized_value = normalised.value
    test.normalized_unit = normalised.unit
    test.unit_status = normalised.status
    test.rejection_reason = normalised.reason
    return test


def parse_report_text(text: str) -> list[ExtractedTest]:
    tests: list[ExtractedTest] = []
    for raw_line in text.splitlines():
        line = raw_line.replace("|", "  ").replace("\t", "  ")
        consumed: list[tuple[int, int]] = []
        for match in _BP_RE.finditer(line):
            unit = match.group("unit") or "mmHg"
            tests.append(_make_test("systolic blood pressure", float(match.group("sys")), unit))
            tests.append(_make_test("diastolic blood pressure", float(match.group("dia")), unit))
            consumed.append(match.span())
        for match in _CATEGORICAL_RE.finditer(line):
            if any(start <= match.start() < end for start, end in consumed):
                continue
            word = match.group("word")
            tests.append(_make_test(match.group("label"), _CATEGORICAL_VALUES[word.lower()], None, categorical_word=word))
            consumed.append(match.span())
        for match in _NUMERIC_RE.finditer(line):
            if any(start <= match.start("value") < end for start, end in consumed):
                continue
            label = match.group("label").strip()
            if not label:
                continue
            tests.append(_make_test(label, float(match.group("value")), match.group("unit")))
    return tests


def _read_text(path: Path, file_format: str) -> str:
    if file_format == "pdf":
        try:
            from pypdf import PdfReader

            return "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
        except Exception:
            return ""
    if file_format in {"jpg", "jpeg", "png"}:
        try:
            import pytesseract
            from PIL import Image

            return pytesseract.image_to_string(Image.open(path))
        except Exception:
            return ""
    if file_format in {"txt", "text"}:
        return path.read_text(encoding="utf-8", errors="replace")
    return ""


def extract_document(path: Path, file_format: str) -> DocumentExtraction:
    text = read_document(path).text if file_format == "dicom" else _read_text(path, file_format)
    return extract_text(text)


def extract_text(text: str) -> DocumentExtraction:
    tests = parse_report_text(text)
    usable = {test.canonical_candidate for test in tests if test.canonical_candidate and test.normalized_value is not None}
    return DocumentExtraction(
        raw_text_available=bool(text.strip()),
        tests=tests,
        ignored_extra_tests=[test.source_label for test in tests if not test.canonical_candidate],
        extraction_quality=0.85 if usable else (0.25 if text.strip() else 0.0),
        missing_required_features=[] if usable else ["configured biomarker features"],
    )
