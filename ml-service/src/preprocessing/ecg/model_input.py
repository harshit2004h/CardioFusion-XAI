"""Turn an uploaded 12-lead ECG into exactly the representation the ECG model was trained on.

The selected CNN-BiLSTM checkpoint was trained on PTB-XL arrays produced by
``notebooks/02_preprocessing/02_ptbxl_ecg_preprocessing.ipynb``:

1. signal in millivolts, leads ordered I, II, III, aVR, aVL, aVF, V1-V6
2. zero-phase 3rd-order Butterworth high-pass at 0.5 Hz, applied at the *source* rate
3. ``scipy.signal.resample_poly`` to 100 Hz
4. exactly 10 s (1000 samples)
5. per-lead z-score with mean/std estimated on the PTB-XL training folds only

Steps 1-4 happen here (:func:`standardize_ecg`); step 5 needs the training
statistics shipped next to the checkpoint and is applied by
:func:`apply_training_zscore`. Skipping any step changes the input distribution;
on the PTB-XL test fold, omitting 2 and 5 dropped diagnostic macro-AUROC from
0.925 to 0.675.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from fractions import Fraction

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

STANDARD_LEADS: tuple[str, ...] = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")
TARGET_FS = 100
DURATION_SECONDS = 10
TARGET_SAMPLES = TARGET_FS * DURATION_SECONDS
HIGHPASS_CUTOFF_HZ = 0.5
HIGHPASS_ORDER = 3

_UNIT_FACTORS_TO_MV = {
    "mv": 1.0,
    "millivolt": 1.0,
    "millivolts": 1.0,
    "uv": 1e-3,
    "µv": 1e-3,
    "μv": 1e-3,
    "microvolt": 1e-3,
    "microvolts": 1e-3,
    "v": 1e3,
    "volt": 1e3,
    "volts": 1e3,
    "nv": 1e-6,
}


class ECGInputError(ValueError):
    """The ECG cannot be converted to the model's training representation."""


def canonical_lead_name(name: str) -> str | None:
    """Map a lead label from WFDB/EDF/DICOM/CSV headers to a standard lead name."""
    text = re.sub(r"\(.*?\)", "", str(name)).upper()
    text = re.sub(r"[^A-Z0-9]", "", text)
    for prefix in ("MDCECGLEAD", "ECGLEAD", "LEAD", "ECG"):
        if text.startswith(prefix) and len(text) > len(prefix):
            text = text[len(prefix):]
    return text if text in STANDARD_LEADS else None


def order_leads(signal: np.ndarray, lead_names: Sequence[str] | None) -> tuple[np.ndarray, str]:
    """Return ``(signal ordered as STANDARD_LEADS, lead_order_source)``.

    When the file names its channels, the 12 standard leads are selected by name
    (extra channels such as rhythm strips are ignored). Without names the first
    12 channels are assumed to already be in standard order, and that assumption
    is reported back.
    """
    signal = np.asarray(signal)
    if signal.ndim != 2:
        raise ECGInputError(f"ECG data must be two-dimensional, got {signal.shape}.")
    if lead_names:
        canonical = [canonical_lead_name(name) for name in lead_names]
        if len(canonical) != signal.shape[0]:
            raise ECGInputError("The number of lead labels does not match the number of channels.")
        positions: dict[str, int] = {}
        for index, lead in enumerate(canonical):
            if lead is not None and lead not in positions:
                positions[lead] = index
        missing = [lead for lead in STANDARD_LEADS if lead not in positions]
        if not missing:
            return signal[[positions[lead] for lead in STANDARD_LEADS]], "labels"
        if any(lead is not None for lead in canonical):
            raise ECGInputError(f"ECG is missing standard leads: {', '.join(missing)}.")
        # Labels exist but are all non-standard (e.g. "ch1"): fall through to positional.
    if signal.shape[0] < 12:
        raise ECGInputError(f"ECG data must contain 12 leads, got {signal.shape[0]}.")
    return signal[:12], "assumed_standard_order"


def unit_factor_to_mv(unit: str | None) -> float | None:
    if unit is None:
        return None
    key = re.sub(r"\s+", "", str(unit)).lower()
    return _UNIT_FACTORS_TO_MV.get(key)


def to_millivolts(signal: np.ndarray, units: Sequence[str | None] | str | None) -> tuple[np.ndarray, str]:
    """Scale every lead to millivolts. Returns ``(signal, amplitude_unit_source)``."""
    signal = np.asarray(signal, dtype=np.float64)
    if isinstance(units, str) or units is None:
        units = [units] * signal.shape[0]
    if len(units) != signal.shape[0]:
        raise ECGInputError("The number of amplitude units does not match the number of leads.")
    factors = [unit_factor_to_mv(unit) for unit in units]
    if all(factor is not None for factor in factors):
        return signal * np.asarray(factors, dtype=np.float64).reshape(-1, 1), "declared"
    declared = [unit for unit, factor in zip(units, factors, strict=True) if unit and factor is None]
    if declared:
        raise ECGInputError(f"Unsupported ECG amplitude unit(s): {sorted(set(map(str, declared)))}.")
    # No units: infer from amplitude. A diagnostic ECG lead has a standard
    # deviation well under 5 mV; microvolt-scaled data is ~1000x larger.
    centred = signal - np.median(signal, axis=1, keepdims=True)
    typical = float(np.median(np.std(centred, axis=1)))
    if typical > 20.0:
        return signal * 1e-3, "inferred_microvolts"
    return signal, "assumed_millivolts"


def _resample(signal: np.ndarray, source_fs: float) -> np.ndarray:
    if abs(source_fs - TARGET_FS) < 1e-9:
        return signal
    ratio = Fraction(TARGET_FS / source_fs).limit_denominator(1000)
    if abs(float(ratio) - TARGET_FS / source_fs) > 1e-6:
        raise ECGInputError(f"Cannot resample from {source_fs} Hz to {TARGET_FS} Hz exactly.")
    return resample_poly(signal, up=ratio.numerator, down=ratio.denominator, axis=1)


def standardize_ecg(signal: np.ndarray, source_fs: float) -> np.ndarray:
    """Millivolt, standard-order ``[12, T]`` ECG -> filtered ``[12, 1000]`` at 100 Hz (not z-scored)."""
    x = np.asarray(signal, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != 12:
        raise ECGInputError(f"Expected a [12, samples] ECG, got {x.shape}.")
    if not np.isfinite(source_fs) or source_fs <= 0:
        raise ECGInputError("ECG sampling rate must be a positive number.")
    if source_fs <= 2 * HIGHPASS_CUTOFF_HZ:
        raise ECGInputError(f"ECG sampling rate {source_fs} Hz is too low.")
    if not np.isfinite(x).all():
        raise ECGInputError("ECG contains missing or non-finite samples.")
    needed = int(np.ceil(DURATION_SECONDS * source_fs))
    if x.shape[1] < needed:
        raise ECGInputError(
            f"ECG recording is shorter than the required {DURATION_SECONDS} seconds "
            f"({x.shape[1] / source_fs:.2f} s at {source_fs:g} Hz)."
        )
    # Training records were exactly 10 s; analyse the first 10 s of longer ones.
    x = x[:, :needed]
    sos = butter(HIGHPASS_ORDER, HIGHPASS_CUTOFF_HZ, btype="highpass", fs=source_fs, output="sos")
    x = sosfiltfilt(sos, x, axis=1)
    x = _resample(x, source_fs)
    if x.shape[1] < TARGET_SAMPLES:
        raise ECGInputError("Resampled ECG is shorter than 10 seconds.")
    x = x[:, :TARGET_SAMPLES]
    if not np.isfinite(x).all():
        raise ECGInputError("ECG filtering produced non-finite values.")
    return x.astype(np.float32)


def apply_training_zscore(waveform: np.ndarray, mean: np.ndarray, std: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """Per-lead z-score with statistics estimated on the PTB-XL training folds."""
    x = np.asarray(waveform, dtype=np.float32)
    mean = np.asarray(mean, dtype=np.float32).reshape(-1, 1)
    std = np.maximum(np.asarray(std, dtype=np.float32).reshape(-1, 1), epsilon)
    if x.shape[0] != mean.shape[0] or x.shape[0] != std.shape[0]:
        raise ECGInputError("Normalization statistics do not match the number of leads.")
    return ((x - mean) / std).astype(np.float32)


__all__ = [
    "STANDARD_LEADS",
    "TARGET_FS",
    "TARGET_SAMPLES",
    "ECGInputError",
    "canonical_lead_name",
    "order_leads",
    "to_millivolts",
    "standardize_ecg",
    "apply_training_zscore",
]
