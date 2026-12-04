import json
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import butter, resample_poly, sosfiltfilt

from src.ingestion.cloudinary import ALLOWED_FORMATS, _format_from_bytes
from src.ingestion.ecg_waveform import ECGWaveformError, read_ecg_file
from src.preprocessing.ecg.model_input import (
    STANDARD_LEADS,
    ECGInputError,
    apply_training_zscore,
    canonical_lead_name,
    order_leads,
    standardize_ecg,
    to_millivolts,
)


def _synthetic_ecg(fs: int, seconds: float = 10.0, seed: int = 0) -> np.ndarray:
    """[12, T] millivolt-scale signal with baseline wander, so the high-pass matters."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(fs * seconds)) / fs
    beats = np.sin(2 * np.pi * 1.2 * t) ** 21
    leads = [(0.5 + 0.1 * i) * beats + 0.3 * np.sin(2 * np.pi * 0.15 * t + i) + 0.02 * rng.standard_normal(t.size) for i in range(12)]
    return np.asarray(leads)


def _notebook_reference(signal: np.ndarray, fs: int) -> np.ndarray:
    """The exact steps of notebooks/02_preprocessing/02_ptbxl_ecg_preprocessing.ipynb (time on axis 0)."""
    x = signal.T.astype(np.float64)
    x = sosfiltfilt(butter(N=3, Wn=0.5, btype="highpass", fs=fs, output="sos"), x, axis=0)
    if fs != 100:
        g = np.gcd(fs, 100)
        x = resample_poly(x, up=100 // g, down=fs // g, axis=0)
    return x.T.astype(np.float32)


def test_supported_upload_formats_match_product_contract():
    assert ALLOWED_FORMATS["biomarkers"] == {"pdf", "jpg", "jpeg", "png"}
    # SCP-ECG is binary and has no parser, so it is not accepted.
    assert ALLOWED_FORMATS["ecg"] == {"dicom", "dat", "csv", "edf"}
    assert ALLOWED_FORMATS["echo"] == {"mp4", "avi", "dicom"}
    assert _format_from_bytes(b"", "text/csv", ".csv") == "csv"


@pytest.mark.parametrize("fs", [100, 250, 500])
def test_standardization_matches_training_preprocessing(fs):
    signal = _synthetic_ecg(fs)
    np.testing.assert_allclose(standardize_ecg(signal, fs), _notebook_reference(signal, fs), atol=1e-5)


def test_longer_recordings_use_the_first_ten_seconds_and_short_ones_fail():
    signal = _synthetic_ecg(500, seconds=12)
    np.testing.assert_allclose(standardize_ecg(signal, 500), _notebook_reference(signal[:, :5000], 500), atol=1e-5)
    with pytest.raises(ECGInputError, match="shorter"):
        standardize_ecg(_synthetic_ecg(500, seconds=9), 500)


def test_training_zscore_uses_supplied_statistics():
    waveform = np.ones((12, 1000), dtype=np.float32) * 0.3
    mean, std = np.full(12, 0.1), np.full(12, 0.2)
    np.testing.assert_allclose(apply_training_zscore(waveform, mean, std), 1.0, atol=1e-6)


def test_lead_labels_are_canonicalised_and_reordered():
    assert canonical_lead_name("Lead aVR") == "AVR"
    assert canonical_lead_name("Lead I (Einthoven)") == "I"
    assert canonical_lead_name("MDC_ECG_LEAD_V3") == "V3"
    signal = np.arange(12, dtype=float).reshape(12, 1)
    shuffled = list(reversed(STANDARD_LEADS))
    ordered, source = order_leads(signal[::-1], shuffled)
    assert source == "labels"
    assert ordered.reshape(-1).tolist() == list(range(12))
    with pytest.raises(ECGInputError, match="missing standard leads"):
        order_leads(signal, [*STANDARD_LEADS[:11], "II"])


def test_microvolt_input_is_converted_to_millivolts():
    signal = _synthetic_ecg(100)
    as_uv, source = to_millivolts(signal * 1000.0, None)
    assert source == "inferred_microvolts"
    np.testing.assert_allclose(as_uv, signal)
    declared, source = to_millivolts(signal * 1000.0, "uV")
    assert source == "declared"
    np.testing.assert_allclose(declared, signal)
    with pytest.raises(ECGInputError, match="Unsupported"):
        to_millivolts(signal, "furlongs")


def test_unlabelled_csv_infers_rate_from_a_ten_second_recording(tmp_path: Path):
    path = tmp_path / "ecg.csv"
    signal = _synthetic_ecg(100)
    np.savetxt(path, signal.T, delimiter=",")
    waveform, metadata = read_ecg_file(path, "csv")
    assert waveform.shape == (12, 1000)
    assert metadata["source_sampling_rate"] == 100
    assert metadata["sampling_rate_source"] == "inferred_10_second_recording"
    np.testing.assert_allclose(waveform, _notebook_reference(signal, 100), atol=1e-4)


def test_csv_with_time_column_and_shuffled_lead_header(tmp_path: Path):
    signal = _synthetic_ecg(500)
    order = [11, 3, 0, 7, 1, 9, 2, 10, 4, 8, 5, 6]
    names = ["aVR" if STANDARD_LEADS[i] == "AVR" else STANDARD_LEADS[i] for i in order]
    times = np.arange(signal.shape[1]) / 500
    table = np.column_stack([times, signal[order].T])
    path = tmp_path / "ecg.csv"
    np.savetxt(path, table, delimiter=",", header=",".join(["time", *names]), comments="")
    waveform, metadata = read_ecg_file(path, "csv")
    assert metadata["source_sampling_rate"] == 500
    assert metadata["sampling_rate_source"] == "time_column"
    assert metadata["lead_order_source"] == "labels"
    np.testing.assert_allclose(waveform, _notebook_reference(signal, 500), atol=1e-4)


def test_csv_with_unknown_rate_is_rejected_rather_than_misread(tmp_path: Path):
    path = tmp_path / "ecg.csv"
    np.savetxt(path, _synthetic_ecg(100, seconds=12.3).T, delimiter=",")
    with pytest.raises(ECGWaveformError, match="sampling rate"):
        read_ecg_file(path, "csv")
    waveform, metadata = read_ecg_file(path, "csv", sampling_rate=100)
    assert waveform.shape == (12, 1000)
    assert metadata["sampling_rate_source"] == "declared"


def test_wfdb_record_uses_header_rate_units_and_lead_names(tmp_path: Path):
    wfdb = pytest.importorskip("wfdb")
    signal = _synthetic_ecg(500)
    order = list(range(11, -1, -1))
    wfdb.wrsamp(
        "rec", fs=500, units=["uV"] * 12, sig_name=[STANDARD_LEADS[i] for i in order],
        p_signal=(signal[order] * 1000.0).T, fmt=["32"] * 12, adc_gain=[1000.0] * 12, baseline=[0] * 12,
        write_dir=str(tmp_path),
    )
    waveform, metadata = read_ecg_file(tmp_path / "rec.dat", "dat")
    assert metadata["amplitude_unit_source"] == "declared"
    assert metadata["lead_order_source"] == "labels"
    np.testing.assert_allclose(waveform, _notebook_reference(signal, 500), atol=1e-3)


def _manager_with_stats(mean, std):
    from src.inference.model_manager import ModelManager

    manager = ModelManager.__new__(ModelManager)
    manager.ecg_input_mean = np.asarray(mean, dtype=np.float32)
    manager.ecg_input_std = np.asarray(std, dtype=np.float32)
    manager.ecg_input_epsilon = 1e-8
    return manager


def test_model_receives_training_zscored_input():
    import torch

    seen = {}

    class Recorder(torch.nn.Module):
        def forward(self, x):
            seen["x"] = x.clone()
            return {"diagnostic": torch.zeros(1, 1), "rhythm": torch.zeros(1, 1)}

    manager = _manager_with_stats(np.full(12, 0.05), np.full(12, 0.15))
    manager.ecg_model, manager.device = Recorder(), "cpu"
    manager.ecg_diagnostic_targets, manager.ecg_rhythm_targets = ["NORM"], ["RHYTHM_SR"]
    manager.ecg_calibrators = {}
    waveform = np.full((12, 1000), 0.35, dtype=np.float32)
    manager.predict_ecg(waveform)
    np.testing.assert_allclose(seen["x"].numpy()[0], 2.0, atol=1e-5)


def test_ecg_model_is_not_served_without_matching_normalization(tmp_path: Path, monkeypatch):
    from src.inference.model_manager import ModelManager

    checkpoint = tmp_path / "model.pt"
    checkpoint.write_bytes(b"weights")
    contract = tmp_path / "contract.json"
    contract.write_text(json.dumps({
        "base_model_sha256": "0" * 64,
        "normalization": {"mode": "train_global_zscore", "mean": [0.0] * 12, "std": [1.0] * 12},
    }), encoding="utf-8")
    monkeypatch.setenv("ECG_MODEL_INPUT_CONFIG", str(contract))
    manager = ModelManager.__new__(ModelManager)
    manager.project_root, manager.status, manager._sha_cache = tmp_path, {}, {}
    assert manager._load_ecg_input_contract(checkpoint) is False
    assert manager.status["ecg"] == "model_input_contract_checkpoint_mismatch"

    payload = json.loads(contract.read_text(encoding="utf-8"))
    payload["base_model_sha256"] = manager._sha256(checkpoint)
    contract.write_text(json.dumps(payload), encoding="utf-8")
    assert manager._load_ecg_input_contract(checkpoint) is True

    missing = ModelManager.__new__(ModelManager)
    missing.ecg_input_mean = missing.ecg_input_std = None
    with pytest.raises(RuntimeError, match="normalization"):
        missing.ecg_model_input(np.zeros((12, 1000)))


def test_shipped_contract_matches_preprocessing_statistics():
    root = Path(__file__).resolve().parents[1]
    contract = json.loads((root / "config/ecg_model_input.json").read_text(encoding="utf-8"))
    assert contract["normalization"]["mode"] == "train_global_zscore"
    assert len(contract["normalization"]["mean"]) == 12
    assert contract["highpass"]["cutoff_hz"] == 0.5 and contract["highpass"]["order"] == 3
    assert contract["sampling_rate_hz"] == 100 and contract["duration_seconds"] == 10
