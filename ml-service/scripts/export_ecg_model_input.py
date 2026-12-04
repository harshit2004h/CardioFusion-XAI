"""Export the ECG model-input contract (train-only z-score statistics) next to the code.

The CNN-BiLSTM checkpoint does not contain the PTB-XL training normalization
statistics, yet inference must apply them. This script copies them from the
preprocessing run into ``config/ecg_model_input.json`` and binds them to the
SHA-256 of the checkpoint they belong to, so a different checkpoint can never
silently reuse them.

    python scripts/export_ecg_model_input.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints/ecg/ptbxl/selected_cnn_bilstm/v1/model.pt")
    parser.add_argument("--preprocessing-dir", type=Path, default=ROOT / "data/processed/ecg/ptbxl/100hz_record_zscore")
    parser.add_argument("--output", type=Path, default=ROOT / "config/ecg_model_input.json")
    args = parser.parse_args()

    config = json.loads((args.preprocessing_dir / "preprocessing_config.json").read_text(encoding="utf-8"))
    stats = json.loads((args.preprocessing_dir / "stats" / "normalization_metadata.json").read_text(encoding="utf-8"))
    if stats.get("mode") != "train_global_zscore" or stats.get("fit_split") != "train":
        raise SystemExit("Expected train-only global z-score statistics.")
    if len(stats["mean"]) != 12 or len(stats["std"]) != 12:
        raise SystemExit("Expected 12-lead statistics.")
    payload = {
        "version": 1,
        "model": "cnn_bilstm_attention",
        "base_model_sha256": sha256(args.checkpoint),
        "note": (
            "Despite the historical directory name '100hz_record_zscore', this checkpoint was trained with "
            "per-lead train-global z-score statistics (preprocessing notebook cell 24 overrides record_zscore)."
        ),
        "lead_order": config["signal"]["lead_names"],
        "amplitude_unit": "mV",
        "sampling_rate_hz": config["sampling"]["target_fs_hz"],
        "duration_seconds": config["sampling"]["duration_seconds"],
        "highpass": config["filter"],
        "resampling": config["resampling"]["method"],
        "normalization": {
            "mode": stats["mode"],
            "mean": stats["mean"],
            "std": stats["std"],
            "epsilon": config["normalization"]["epsilon"],
            "sample_count": stats["sample_count"],
            "fit_folds": stats["fit_folds"],
        },
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output.relative_to(ROOT)} for checkpoint {payload['base_model_sha256'][:12]}")


if __name__ == "__main__":
    main()
