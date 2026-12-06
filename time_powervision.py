"""Time one-frame inference on the same test images used by PowerVision."""
import argparse
import csv
import platform
import subprocess
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import torch
from powervision_cnn_test import LABELS, build_model, frame_dataset, test_examples


def edge_prediction(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Cannot read {path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    lower = edges[int(0.4 * edges.shape[0]):]
    regions = np.array_split(lower, 3, axis=1)
    return ("Left", "Straight", "Right")[np.argmin([part.mean() for part in regions])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("cnn_output_8epochs/cnn_best.pt"))
    parser.add_argument("--ground-truth", type=Path, default=Path("ground_truth.csv"))
    parser.add_argument("--symbolic-csv", type=Path, help="Original image_id,symbolic_prediction CSV")
    args = parser.parse_args()
    examples = test_examples(args.root, args.ground_truth)
    frames = frame_dataset(examples)
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if tuple(saved["labels"]) != tuple(LABELS):
        raise ValueError("Checkpoint labels differ from test script")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = build_model()
    model.load_state_dict(saved["state_dict"])
    model.eval()
    def cnn(i):
        image, _, _ = frames[i]
        return LABELS[model(image.unsqueeze(0)).argmax(1).item()]

    print(platform.platform(), platform.machine())
    if platform.system() == "Darwin":
        print(subprocess.getoutput("sysctl -n machdep.cpu.brand_string"))
    print(f"{len(frames)} test frames, batch size 1; CPU; file read through prediction")
    with torch.inference_mode():
        for name, predict in [("CNN", cnn), ("Edge rule (report implementation)", lambda i: edge_prediction(examples[i][1]))]:
            for i in range(min(10, len(frames))):
                predict(i)
            start = perf_counter()
            answers = [predict(i) for i in range(len(frames))]
            elapsed = perf_counter() - start
            print(f"{name}: {1000 * elapsed / len(frames):.3f} ms/frame")
            if name.startswith("Edge") and args.symbolic_csv:
                with args.symbolic_csv.open(encoding="utf-8-sig", newline="") as f:
                    original = {row["image_id"]: row["symbolic_prediction"].strip() for row in csv.DictReader(f)}
                diff = sum(original.get(item[0]) != pred for item, pred in zip(examples, answers))
                print(f"Edge predictions differing from or absent in original CSV: {diff}/{len(frames)}")


if __name__ == "__main__":
    main()
