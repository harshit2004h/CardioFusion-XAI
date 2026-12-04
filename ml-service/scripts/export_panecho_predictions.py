"""Re-create PanEcho EF calibration/test predictions with the *deployed* predictor.

The conformal EF interval is only valid for the predictor whose residuals it was
fitted on. The fine-tuning notebook exported predictions from a 1-clip
evaluation, but the service averages ``PANECHO_NUM_CLIPS`` (default 4) clips, so
the interval did not describe the served model. This script runs every
calibration and test video through the same reader and ``ModelManager`` the API
uses and records ``num_clips`` with each prediction. Then rerun
``notebooks/05_calibration_fusion/03_selected_models_calibration_fusion.ipynb``.

    python scripts/export_panecho_predictions.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.echo_processing.panecho_reader import read_echo_for_panecho  # noqa: E402
from src.inference.model_manager import ModelManager  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=ROOT / "artifacts/03_training/echo/echonet/selected_panecho/v1")
    args = parser.parse_args()

    manager = ModelManager(ROOT)
    if manager.echo_backend != "panecho" or not manager.echo_model.checkpoint_metadata.get("fine_tuned"):
        raise SystemExit(f"Fine-tuned PanEcho is not loaded: {manager.status.get('echo')}")
    checkpoint = ROOT / "checkpoints/echo/echonet/selected_panecho/v1/model.pt"
    model_hash = manager._sha256(checkpoint)
    labels = pd.read_csv(ROOT / "data/raw/echo/echonet/FileList.csv")
    labels["name"] = labels.FileName.astype(str).map(lambda name: name if name.endswith(".avi") else f"{name}.avi")
    ef_by_name = dict(zip(labels.name, labels.EF.astype(float), strict=True))
    split_manifest = pd.read_csv(args.folder / "split_manifest.csv")

    for split, filename in (("calibration", "validation_predictions.csv"), ("test", "test_predictions.csv")):
        destination = args.folder / filename
        legacy = args.folder / filename.replace(".csv", "_1clip_legacy.csv")
        if destination.exists() and not legacy.exists():
            previous = pd.read_csv(destination)
            if "num_clips" not in previous.columns:
                previous.to_csv(legacy, index=False)
        rows = []
        for video_path in split_manifest.loc[split_manifest.split == split, "video_path"].astype(str):
            path = Path(video_path)
            if not path.is_absolute():
                path = ROOT / path
            clips, _ = read_echo_for_panecho(path, "avi", num_clips=manager.echo_num_clips)
            prediction, _ = manager.predict_echo_panecho(clips)
            rows.append({
                "video_path": video_path,
                "EF_true": ef_by_name[Path(video_path).name],
                "EF_pred": prediction["EF"],
                "num_clips": manager.echo_num_clips,
                "base_model_sha256": model_hash,
            })
        pd.DataFrame(rows).to_csv(destination, index=False)
        frame = pd.DataFrame(rows)
        mae = (frame.EF_true - frame.EF_pred).abs().mean()
        print(f"{split}: {len(frame)} videos, {manager.echo_num_clips} clips, MAE {mae:.2f} -> {destination.name}")


if __name__ == "__main__":
    main()
