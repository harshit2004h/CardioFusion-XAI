import pandas as pd
import pytest

from src.extraction.document import extract_text
from src.extraction.schemas import DocumentExtraction, ExtractedTest
from src.extraction.units import to_training_unit
from src.normalization.biomarker_adapter import select_biomarker_input
from src.preprocessing.biomarkers.leakage_guard import make_training_features

ZHEEN_ORDER = ["age", "gender", "heart_rate", "systolic_bp", "diastolic_bp", "blood_glucose", "ck_mb", "troponin"]


def _values(text: str) -> dict[str, float]:
    result = select_biomarker_input(extract_text(text))
    assert result is not None
    return dict(zip(result.feature_names, result.values.tolist(), strict=False)) if result.values.size else {}


def test_zheen_report_maps_to_exact_feature_order():
    values = [63.0, 1.0, 72.0, 140.0, 90.0, 160.0, 3.2, 0.05]
    units = [None, None, "bpm", "mmHg", "mmHg", "mg/dL", "ng/mL", "ng/mL"]
    extraction = DocumentExtraction(
        raw_text_available=True,
        tests=[
            ExtractedTest(canonical_candidate=name, source_label=name, value=value, unit=unit)
            for name, value, unit in zip(ZHEEN_ORDER, values, units, strict=True)
        ],
    )
    result = select_biomarker_input(extraction)
    assert result is not None
    assert result.source == "zheen"
    assert result.task == "acute_mi"
    assert result.values.tolist() == pytest.approx(values)
    assert result.missing_features == ()


def test_incomplete_biomarker_report_never_fabricates_missing_values():
    extraction = DocumentExtraction(
        raw_text_available=True,
        tests=[ExtractedTest(canonical_candidate="troponin", source_label="Troponin", value=0.8, unit="ng/mL")],
    )
    result = select_biomarker_input(extraction)
    assert result is not None
    assert result.values.size == 0
    assert "age" in result.missing_features


def test_one_value_per_line_does_not_swallow_the_next_label():
    text = "Age: 63\nGender: 1\nHeart rate: 72\nSystolic BP: 140\nDiastolic BP: 90\nBlood glucose: 160\nCK-MB: 3.2\nTroponin: 0.05 ng/mL\n"
    values = _values(text)
    assert [values[name] for name in ZHEEN_ORDER] == pytest.approx([63, 1, 72, 140, 90, 160, 3.2, 0.05])


def test_numbers_are_never_split_and_units_are_converted():
    text = (
        "Patient age 63 years\nSex: Male\nPulse 72 bpm   BP 140/90 mmHg\nRandom blood sugar 8.9 mmol/L\n"
        "CK-MB mass 3.2 ng/mL (ref < 5)\nTroponin I 0.3 ug/L  (ref < 0.04)\n"
    )
    values = _values(text)
    assert values["gender"] == 1.0
    assert values["systolic_bp"] == 140 and values["diastolic_bp"] == 90
    assert values["blood_glucose"] == pytest.approx(8.9 * 18.016)
    assert values["troponin"] == pytest.approx(0.3)


def test_table_layout_and_categorical_words():
    text = (
        "Test | Result | Unit\nAge | 63 | years\nGender | Female |\nHeart Rate | 72 | bpm\n"
        "Systolic Blood Pressure | 140 | mmHg\nDiastolic Blood Pressure | 90 | mmHg\n"
        "Blood Glucose | 160 | mg/dL\nCK-MB | 3.2 | ng/mL\nTroponin I | 0.05 | ng/mL | <0.04"
    )
    values = _values(text)
    assert values["gender"] == 0.0 and values["troponin"] == pytest.approx(0.05)


def test_ambiguous_or_incompatible_units_are_rejected_with_reasons():
    result = select_biomarker_input(extract_text(
        "Age 63\nGender M\nHR 72\nBP 140/90\nBlood sugar 160\nCK-MB 25 U/L\nTroponin 0.05\n"
    ))
    assert set(result.missing_features) == {"ck_mb", "troponin"}
    assert "different assay" in result.rejected_features["ck_mb"]
    assert "printed unit" in result.rejected_features["troponin"]


def test_uci_report_conversions_and_qualified_analytes():
    text = (
        "Age 70\nAnaemia: No\nCPK 582 U/L\nDiabetes: yes\nEjection fraction 20 %\nHigh blood pressure: No\n"
        "Platelets 265 x10^9/L\nSerum creatinine 168 umol/L\nSodium 130 mmol/L\nSex: Female\nSmoking: No\n"
        "Urine creatinine 90 mg/dL\n"
    )
    values = _values(text)
    assert values["platelets"] == pytest.approx(265_000)
    assert values["serum_creatinine"] == pytest.approx(168 / 88.42)
    assert values["sex"] == 0.0 and values["smoking"] == 0.0


def test_not_applicable_is_not_read_as_no():
    result = select_biomarker_input(extract_text("Smoking: N/A\nDiabetes: n/a"))
    assert "smoking" in result.missing_features or result.source != "uci_heart_failure"
    tests = extract_text("Smoking: N/A").tests
    assert all(test.canonical_candidate != "smoking" for test in tests)


def test_implausible_values_are_rejected():
    assert to_training_unit("serum_sodium", 13.0, None).value is None
    assert to_training_unit("heart_rate", 720.0, "bpm").value is None
    assert to_training_unit("troponin", 0.03, "ng/mL").value == pytest.approx(0.03)


@pytest.mark.parametrize("line", ["hs-Troponin I 45 ng/L", "Troponin I 15 pg/mL", "High sensitivity troponin I: 0.02 ng/mL"])
def test_high_sensitivity_troponin_is_rejected_not_converted(line):
    test = next(item for item in extract_text(line).tests if item.canonical_candidate == "troponin")
    assert test.normalized_value is None
    assert "High-sensitivity" in test.rejection_reason


def test_uci_training_features_remove_target_and_follow_up_time():
    source = pd.DataFrame({
        "age": [60.0, 72.0],
        "serum_creatinine": [1.0, 2.1],
        "time": [120, 8],
        "DEATH_EVENT": [0, 1],
    })
    features = make_training_features(source, dataset_name="uci_heart_failure")

    assert features.columns.tolist() == ["age", "serum_creatinine"]


def test_mi_complication_outcomes_and_post_day_one_variables_never_become_features():
    from src.training.biomarker_training_data import _canonicalize_mi

    frame = pd.DataFrame({
        "ID": [1, 2, 3, 4], "AGE": [60, 70, 55, 80], "K_BLOOD": [4.1, 3.9, 4.4, 5.0],
        "NA_R_1_n": [0, 1, 0, 1], "NA_R_2_n": [0, 1, 1, 0], "NOT_NA_3_n": [1, 0, 0, 1], "R_AB_2_n": [0, 0, 1, 1],
        "OTEK_LANC": [0, 1, 0, 1], "O_L_POST": [0, 1, 1, 0], "ZSN": [1, 0, 0, 1],
    })
    data = _canonicalize_mi(frame)
    assert set(data.features.columns) == {"age", "k_blood", "na_r_1_n"}
    assert {"otek_lanc", "o_l_post", "zsn"} <= set(data.targets)
