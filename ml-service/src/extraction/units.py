"""Convert extracted report values to the units each biomarker model was trained on.

Training units (from the source datasets):

* Zheen: troponin and CK-MB as mass concentration in ng/mL, blood sugar in mg/dL.
* UCI heart failure: serum creatinine mg/dL, sodium mEq/L, CPK U/L ("mcg/L" in the
  dataset card), platelets per microlitre ("kiloplatelets/mL"), EF in %.
* Framingham: cholesterol and glucose mg/dL.

A value is used only when its unit is known and convertible, or when no unit is
printed and the feature's training unit is unambiguous. Troponin is never accepted
without a unit because ng/mL and ng/L (hs-troponin) differ by a factor of 1000.
Every converted value must also fall in a physiologically plausible range.

Troponin is accepted only as a conventional assay in ng/mL (= ug/L). High-sensitivity
results (ng/L, pg/mL, or a label saying "hs") are rejected: the Zheen label behaves
like a ~0.01 ng/mL conventional cut-off, so hs values, which are often 5-20 ng/L in
healthy people, would be misread as positive after unit conversion.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class FeatureSpec:
    unit: str
    low: float
    high: float
    factors: dict[str, float] = field(default_factory=dict)
    require_unit: bool = False
    rejected_units: dict[str, str] = field(default_factory=dict)
    categorical: bool = False


def normalise_unit(unit: str | None) -> str | None:
    if unit is None:
        return None
    text = str(unit).strip().lower()
    text = text.replace("10³", "10^3").replace("10⁹", "10^9")
    text = text.replace("µ", "u").replace("μ", "u").replace("³", "3").replace("²", "2").replace("×", "x")
    text = re.sub(r"\s+", "", text)
    text = text.removeprefix("x")
    text = text.replace("**", "^").replace("e9/l", "^9/l").replace("e3/ul", "^3/ul")
    return text or None


HS_TROPONIN_REASON = (
    "High-sensitivity troponin (ng/L) is a different assay: the Zheen model learned a conventional-assay cut-off near 0.01 ng/mL (10 ng/L), below many healthy hs-troponin values, so converting units would make normal results look positive. Provide a conventional troponin I in ng/mL."
)

_YEARS = {"years": 1.0, "year": 1.0, "yrs": 1.0, "yr": 1.0, "y": 1.0, "yo": 1.0}
_BPM = {"bpm": 1.0, "beats/min": 1.0, "/min": 1.0, "b/min": 1.0, "beats/minute": 1.0, "min-1": 1.0}
_MMHG = {"mmhg": 1.0}
_FLAG = {"": 1.0}
_GLUCOSE = {"mg/dl": 1.0, "mmol/l": 18.016}
_MASS_NG_ML = {"ng/ml": 1.0, "ug/l": 1.0, "mcg/l": 1.0}

FEATURE_SPECS: dict[str, FeatureSpec] = {
    "age": FeatureSpec("years", 1, 120, _YEARS),
    "gender": FeatureSpec("1=male, 0=female", 0, 1, _FLAG, categorical=True),
    "sex": FeatureSpec("1=male, 0=female", 0, 1, _FLAG, categorical=True),
    "heart_rate": FeatureSpec("bpm", 20, 300, _BPM),
    "systolic_bp": FeatureSpec("mmHg", 50, 300, _MMHG),
    "diastolic_bp": FeatureSpec("mmHg", 20, 200, _MMHG),
    "blood_glucose": FeatureSpec("mg/dL", 20, 1500, _GLUCOSE),
    "glucose": FeatureSpec("mg/dL", 20, 1500, _GLUCOSE),
    "ck_mb": FeatureSpec(
        "ng/mL", 0, 500, _MASS_NG_ML,
        rejected_units={
            "u/l": "CK-MB activity (U/L) is a different assay from the CK-MB mass (ng/mL) the model was trained on.",
            "iu/l": "CK-MB activity (IU/L) is a different assay from the CK-MB mass (ng/mL) the model was trained on.",
            "%": "CK-MB relative index (%) is not the CK-MB mass the model was trained on.",
        },
    ),
    "troponin": FeatureSpec(
        "ng/mL", 0, 100,
        _MASS_NG_ML,
        require_unit=True,
        rejected_units={"ng/l": HS_TROPONIN_REASON, "pg/ml": HS_TROPONIN_REASON},
    ),
    "creatinine_phosphokinase": FeatureSpec("U/L", 1, 100_000, {"u/l": 1.0, "iu/l": 1.0, "mcg/l": 1.0, "ukat/l": 60.0}),
    "ejection_fraction": FeatureSpec("%", 5, 95, {"%": 1.0}),
    "platelets": FeatureSpec(
        "platelets/uL", 10_000, 2_000_000,
        {
            "/ul": 1.0, "cells/ul": 1.0, "/mm3": 1.0, "cells/mm3": 1.0, "kiloplatelets/ml": 1.0, "platelets/ul": 1.0,
            "10^9/l": 1000.0, "10^3/ul": 1000.0, "k/ul": 1000.0, "thou/ul": 1000.0, "giga/l": 1000.0, "g/l": 1000.0,
            "10^3/mm3": 1000.0, "lakh/ul": 100_000.0, "lakhs/ul": 100_000.0, "lakh/mm3": 100_000.0,
        },
    ),
    "serum_creatinine": FeatureSpec("mg/dL", 0.1, 25, {"mg/dl": 1.0, "umol/l": 1 / 88.42, "mmol/l": 1000 / 88.42}),
    "serum_sodium": FeatureSpec("mEq/L", 100, 180, {"meq/l": 1.0, "mmol/l": 1.0}),
    "anaemia": FeatureSpec("0/1", 0, 1, _FLAG, categorical=True),
    "diabetes": FeatureSpec("0/1", 0, 1, _FLAG, categorical=True),
    "high_blood_pressure": FeatureSpec("0/1", 0, 1, _FLAG, categorical=True),
    "smoking": FeatureSpec("0/1", 0, 1, _FLAG, categorical=True),
    "current_smoker": FeatureSpec("0/1", 0, 1, _FLAG, categorical=True),
    "bp_medication": FeatureSpec("0/1", 0, 1, _FLAG, categorical=True),
    "prevalent_stroke": FeatureSpec("0/1", 0, 1, _FLAG, categorical=True),
    "prevalent_hypertension": FeatureSpec("0/1", 0, 1, _FLAG, categorical=True),
    "education": FeatureSpec("level 1-4", 1, 4, _FLAG, categorical=True),
    "cigarettes_per_day": FeatureSpec("cigarettes/day", 0, 100, {"cigs/day": 1.0, "cigarettes/day": 1.0, "/day": 1.0, "perday": 1.0}),
    "total_cholesterol": FeatureSpec("mg/dL", 50, 800, {"mg/dl": 1.0, "mmol/l": 38.67}),
    "bmi": FeatureSpec("kg/m2", 10, 90, {"kg/m2": 1.0, "kg/m^2": 1.0}),
}

# Every unit spelling the parser may attach to a value (so units never swallow labels).
KNOWN_UNIT_TOKENS: tuple[str, ...] = (
    "ng/mL", "ng/ml", "ng/L", "ng/l", "pg/mL", "pg/ml", "µg/L", "μg/L", "ug/L", "mcg/L", "mcg/l",
    "U/L", "IU/L", "u/l", "iu/l", "µkat/L", "ukat/L",
    "mg/dL", "mg/dl", "mmol/L", "mmol/l", "µmol/L", "μmol/L", "umol/L", "umol/l", "mEq/L", "meq/l", "mEq/l",
    "mmHg", "mm Hg", "mmhg", "bpm", "beats/min", "b/min", "/min", "%",
    "years", "year", "yrs", "yr", "y/o",
    "kg/m2", "kg/m²", "kg/m^2",
    "x10^9/L", "x 10^9/L", "×10^9/L", "10^9/L", "x10^3/µL", "x10^3/uL", "10^3/µL", "10^3/uL", "10³/µL",
    "K/µL", "K/uL", "k/uL", "thou/µL", "thou/uL", "/µL", "/uL", "/mm3", "/mm³", "cells/µL", "cells/uL",
    "lakh/µL", "lakhs/µL", "lakh/uL", "lakh/mm3", "kiloplatelets/mL",
    "cigs/day", "cigarettes/day", "/day",
)


@dataclass(frozen=True)
class Normalised:
    value: float | None
    unit: str
    status: str  # "converted", "assumed_training_unit", "rejected"
    reason: str | None = None


def to_training_unit(feature: str, value: float, unit: str | None) -> Normalised:
    spec = FEATURE_SPECS.get(feature)
    if spec is None:
        return Normalised(None, "", "rejected", f"No unit contract for {feature}.")
    key = normalise_unit(unit)
    if key in {"years", "year", "yrs", "yr", "y/o"}:
        key = "years"
    if key is None:
        if spec.require_unit:
            return Normalised(
                None, spec.unit, "rejected",
                f"{feature} needs a printed unit (ng/mL, ng/L or pg/mL differ by up to 1000x).",
            )
        converted, status = float(value), "assumed_training_unit"
    elif key in spec.rejected_units:
        return Normalised(None, spec.unit, "rejected", spec.rejected_units[key])
    elif key in spec.factors:
        converted, status = float(value) * spec.factors[key], "converted"
    else:
        return Normalised(None, spec.unit, "rejected", f"Unit '{unit}' cannot be converted to {spec.unit} for {feature}.")
    if not spec.low <= converted <= spec.high:
        return Normalised(
            None, spec.unit, "rejected",
            f"{feature} = {converted:g} {spec.unit} is outside the plausible range {spec.low:g}-{spec.high:g}; check the value and unit.",
        )
    if spec.categorical and spec.unit in {"0/1", "1=male, 0=female"} and converted not in (0.0, 1.0):
        return Normalised(None, spec.unit, "rejected", f"{feature} must be coded 0 or 1.")
    return Normalised(converted, spec.unit, status)
