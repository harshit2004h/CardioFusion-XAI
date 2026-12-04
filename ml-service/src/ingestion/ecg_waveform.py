"""Read uploaded 12-lead ECG files and convert them to the model's training representation.

Each reader returns the raw signal with whatever the file declares about it
(lead labels, amplitude units, sampling rate); :func:`_finalise` then applies
the exact PTB-XL training preprocessing from ``src.preprocessing.ecg.model_input``.
The training-set z-score is applied by the model manager, which owns the
statistics that belong to the loaded checkpoint.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from src.preprocessing.ecg.model_input import (
    TARGET_FS,
    ECGInputError,
    order_leads,
    standardize_ecg,
    to_millivolts,
)

# One error type for every "this ECG cannot be used" condition.
ECGWaveformError = ECGInputError

COMMON_SAMPLING_RATES = (100, 125, 128, 200, 250, 256, 300, 360, 400, 500, 512, 1000)
_TIME_COLUMNS = {"time", "t", "sec", "secs", "second", "seconds", "times", "time_s", "times_s", "time_sec"}
_TIME_MS_COLUMNS = {"ms", "time_ms", "times_ms", "msec", "milliseconds"}


def _finalise(
    signal: np.ndarray,
    source_fs: float,
    *,
    file_format: str,
    lead_names: Sequence[str] | None,
    units: Sequence[str | None] | str | None,
    sampling_rate_source: str,
) -> tuple[np.ndarray, dict[str, int | float | str]]:
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 2:
        raise ECGWaveformError(f"ECG data must be two-dimensional, got {signal.shape}.")
    unit_list: Sequence[str | None] | str | None = units
    if lead_names is not None and not isinstance(units, str) and units is not None and len(units) == signal.shape[0]:
        # Keep units aligned with leads through the reorder below.
        ordered_units, _ = order_leads(np.asarray(list(units), dtype=object).reshape(-1, 1), lead_names)
        unit_list = [None if value is None else str(value) for value in ordered_units.reshape(-1)]
    ordered, lead_order_source = order_leads(signal, lead_names)
    millivolts, amplitude_source = to_millivolts(ordered, unit_list)
    waveform = standardize_ecg(millivolts, float(source_fs))
    return waveform, {
        "format": file_format,
        "leads": 12,
        "duration_seconds": 10.0,
        "sampling_rate": TARGET_FS,
        "source_sampling_rate": float(source_fs),
        "sampling_rate_source": sampling_rate_source,
        "lead_order_source": lead_order_source,
        "amplitude_unit_source": amplitude_source,
        "preprocessing": "highpass_0.5hz_order3_zero_phase+resample_poly_100hz+train_zscore",
    }


def _read_csv(path: Path, declared_fs: float | None) -> tuple[np.ndarray, float, list[str] | None, str]:
    import pandas as pd

    try:
        raw = pd.read_csv(path, header=None, dtype=str, sep=r"[,;\t]", engine="python", skip_blank_lines=True)
    except Exception as exc:
        raise ECGWaveformError(f"Could not parse ECG text data: {exc}") from exc
    raw = raw.apply(lambda column: column.str.strip())
    numeric = raw.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.loc[:, ~numeric.isna().all(axis=0) | raw.iloc[0].notna()]
    raw = raw[numeric.columns]
    if numeric.size == 0:
        raise ECGWaveformError("ECG text file contains no numeric samples.")

    names: list[str] | None = None
    if numeric.shape[0] > 1 and numeric.iloc[0].isna().all():
        names = [str(value) for value in raw.iloc[0]]
        data = numeric.iloc[1:]
    elif numeric.shape[1] > 1 and numeric.iloc[:, 0].isna().all():
        names = [str(value) for value in raw.iloc[:, 0]]
        data = numeric.iloc[:, 1:].T
    else:
        data = numeric
    data = data.dropna(axis=1, how="all") if names is None else data
    values = data.to_numpy(dtype=np.float64)

    fs = declared_fs
    source = "declared" if declared_fs else ""
    if names is not None:
        lowered = [re.sub(r"[^a-z_]", "", name.lower()) for name in names]
        time_index = next((i for i, name in enumerate(lowered) if name in _TIME_COLUMNS | _TIME_MS_COLUMNS), None)
        if time_index is not None:
            times = values[:, time_index]
            step = float(np.median(np.diff(times))) if len(times) > 1 else 0.0
            if lowered[time_index] in _TIME_MS_COLUMNS:
                step /= 1000.0
            if fs is None:
                if not np.isfinite(step) or step <= 0:
                    raise ECGWaveformError("The ECG time column does not increase.")
                fs = round(1.0 / step, 6)
                source = "time_column"
            values = np.delete(values, time_index, axis=1)
            names = [name for i, name in enumerate(names) if i != time_index]
        signal = values.T
    else:
        if values.ndim != 2:
            raise ECGWaveformError("ECG data must be two-dimensional.")
        signal = values.T if values.shape[1] == 12 or values.shape[0] != 12 else values
    if np.isnan(signal).any():
        raise ECGWaveformError("ECG text file contains missing or non-numeric samples.")
    if fs is None:
        # A standard resting 12-lead ECG is a 10-second recording.
        inferred = signal.shape[1] / 10.0
        if not any(abs(inferred - rate) < 1e-9 for rate in COMMON_SAMPLING_RATES):
            raise ECGWaveformError(
                "The CSV does not state its sampling rate. Add a time column (seconds or ms) "
                "or provide a 10-second recording at a standard rate."
            )
        fs = inferred
        source = "inferred_10_second_recording"
    return signal, float(fs), names, source


def _read_wfdb(path: Path) -> tuple[np.ndarray, float, list[str], list[str]]:
    try:
        import wfdb

        record = wfdb.rdrecord(str(path.with_suffix("")))
    except Exception as exc:
        raise ECGWaveformError("WFDB .dat input requires a matching .hea header file.") from exc
    if record.p_signal is None:
        raise ECGWaveformError("WFDB record contains no physical signal.")
    return np.asarray(record.p_signal, dtype=np.float64).T, float(record.fs), list(record.sig_name), list(record.units)


def _read_edf(path: Path) -> tuple[np.ndarray, float, list[str], list[str]]:
    try:
        import pyedflib

        reader = pyedflib.EdfReader(str(path))
    except ImportError as exc:
        raise ECGWaveformError("EDF support requires the pyedflib dependency.") from exc
    except Exception as exc:
        raise ECGWaveformError(f"Could not open EDF file: {exc}") from exc
    try:
        count = reader.signals_in_file
        labels = [reader.getLabel(index) for index in range(count)]
        from src.preprocessing.ecg.model_input import canonical_lead_name

        named = [index for index, label in enumerate(labels) if canonical_lead_name(label)]
        indices = named if len({canonical_lead_name(labels[i]) for i in named}) == 12 else list(range(min(count, 12)))
        if len(indices) < 12:
            raise ECGWaveformError("EDF input must contain the 12 standard leads.")
        rates = {float(reader.getSampleFrequency(index)) for index in indices}
        if len(rates) != 1:
            raise ECGWaveformError("The 12 EDF ECG leads must use the same sampling rate.")
        length = min(reader.getNSamples()[index] for index in indices)
        signals = np.asarray([reader.readSignal(index)[:length] for index in indices], dtype=np.float64)
        units = [reader.getPhysicalDimension(index) or None for index in indices]
        names = [labels[index] for index in indices]
    finally:
        reader.close()
    return signals, rates.pop(), names, units


def read_ecg_file(
    path: Path,
    file_format: str,
    sampling_rate: float | None = None,
) -> tuple[np.ndarray, dict[str, int | float | str]]:
    """Return a filtered ``[12, 1000]`` 100 Hz millivolt ECG and provenance metadata."""
    if file_format == "dicom":
        from .dicom import read_ecg_signal

        signal, fs, names, units = read_ecg_signal(path)
        return _finalise(signal, fs, file_format="dicom", lead_names=names, units=units, sampling_rate_source="declared")
    if file_format == "csv":
        signal, fs, names, source = _read_csv(path, sampling_rate)
        return _finalise(signal, fs, file_format="csv", lead_names=names, units=None, sampling_rate_source=source)
    if file_format == "dat":
        signal, fs, names, units = _read_wfdb(path)
        return _finalise(signal, fs, file_format="dat", lead_names=names, units=units, sampling_rate_source="declared")
    if file_format == "edf":
        signal, fs, names, units = _read_edf(path)
        return _finalise(signal, fs, file_format="edf", lead_names=names, units=units, sampling_rate_source="declared")
    raise ECGWaveformError(f"Unsupported ECG format: {file_format}")
