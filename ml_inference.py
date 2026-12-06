"""Predict the steering command for the included test image."""
from pathlib import Path

import torch
from powervision_cnn_test import LABELS, build_model, frame_dataset

ROOT = Path(__file__).resolve().parent


def main():
    checkpoint = ROOT / "cnn_output_8epochs" / "cnn_best.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if tuple(saved["labels"]) != LABELS:
        raise ValueError("Unexpected label order in checkpoint")
    model = build_model()
    model.load_state_dict(saved["state_dict"])
    model.eval()
    sample = ROOT / "test_sample.jpg"
    # The dataset API expects a label, which is ignored for inference.
    pixels, _, _ = frame_dataset([(sample.stem, sample, LABELS[0])])[0]
    with torch.inference_mode():
        print(LABELS[model(pixels.unsqueeze(0)).argmax(dim=1).item()])


if __name__ == "__main__":
    main()
