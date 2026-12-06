"""Train a three-class CNN on HDIN and export validation predictions."""

import argparse
from bisect import bisect_left
from collections import Counter
import csv
from pathlib import Path
import random

import numpy as np

LABELS = ("Left", "Straight", "Right")
THRESHOLD = 0.103


def steering_examples(sequence):
    """Apply HDIN's scalable angular velocity method to one flight."""
    images = sorted((sequence / "images").glob("*.jpg"), key=lambda path: int(path.stem))
    with (sequence / "label.txt").open(newline="") as source:
        readings = [(int(stamp), float(angle)) for stamp, angle in csv.reader(source)]
    timestamps, angles = zip(*readings)
    if len(angles) < 21 or any(a > b for a, b in zip(timestamps, timestamps[1:])):
        raise ValueError(f"Invalid steering timestamps or too few readings in {sequence}")

    relative = np.array(angles) - angles[0]
    if angles[0] > 0:
        relative[relative < -180] += 360
    elif angles[0] < 0:
        relative[relative > 180] -= 360

    # HDIN selects the degree with minimum in-sample mean squared error.
    seconds = np.array([stamp - timestamps[0] for stamp in timestamps]) * 1e-9
    fits = [np.polyfit(seconds, relative, degree) for degree in range(21)]
    best = min(fits, key=lambda fit: np.mean((np.polyval(fit, seconds) - relative) ** 2))
    velocity = np.polyval(np.polyder(best), seconds) / 40

    if not images or not np.isfinite(velocity).all():
        raise ValueError(f"Missing images or invalid steering values in {sequence}")
    for image in images:
        index = bisect_left(timestamps, int(image.stem))
        if index == len(timestamps) or int(image.stem) < timestamps[0]:
            raise ValueError(f"Image timestamp is outside the recorded steering interval: {image}")
        score = velocity[index]
        label = "Left" if score > THRESHOLD else "Right" if score < -THRESHOLD else "Straight"
        yield f"{sequence.name}_{image.stem}", image, label


def load_split(root, name):
    sequences = sorted(path for path in (root / name).glob("steer*") if path.is_dir())
    if not sequences:
        raise ValueError(f"No steering sequences found under {root / name}")
    return [example for sequence in sequences for example in steering_examples(sequence)]


def write_csv(path, header, rows):
    with path.open("w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)


def frame_dataset(examples):
    import torch
    from PIL import Image
    from torch.utils.data import Dataset

    class Frames(Dataset):
        def __init__(self, examples):
            self.examples = examples

        def __len__(self):
            return len(self.examples)

        def __getitem__(self, index):
            image_id, path, label = self.examples[index]
            with Image.open(path) as image:
                rgb = image.convert("RGB").resize((160, 120), Image.Resampling.BILINEAR)
                pixels = np.array(rgb, dtype=np.float32) / 255
            return torch.from_numpy(pixels.transpose(2, 0, 1)), LABELS.index(label), image_id

    return Frames(examples)


def build_model():
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        # Retain spatial layout so features on the two sides stay distinguishable.
        nn.AdaptiveAvgPool2d((3, 4)), nn.Flatten(), nn.Linear(64 * 3 * 4, len(LABELS)),
    )


def evaluate_checkpoint(root, checkpoint, ground_truth, output, batch_size):
    import torch
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from torch.utils.data import DataLoader

    examples = test_examples(root, ground_truth)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if tuple(saved["labels"]) != LABELS:
        raise ValueError(f"Unexpected checkpoint labels: {saved['labels']}")
    model = build_model()
    model.load_state_dict(saved["state_dict"])
    model.eval()

    actual, predicted, ids = [], [], []
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    with torch.inference_mode():
        for images, labels, image_ids in DataLoader(frame_dataset(examples), batch_size=batch_size):
            predicted.extend(model(images).argmax(dim=1).tolist())
            actual.extend(labels.tolist())
            ids.extend(image_ids)

    output.mkdir(parents=True, exist_ok=True)
    write_csv(
        output / "cnn_test_predictions.csv",
        ("image_id", "ground_truth", "cnn_prediction"),
        ((i, LABELS[y], LABELS[p]) for i, y, p in zip(ids, actual, predicted)),
    )
    classes = range(len(LABELS))
    print(f"Checkpoint epoch: {saved['epoch']} | Test frames: {len(ids)}")
    print(f"Test accuracy: {accuracy_score(actual, predicted):.4f}")
    print(f"Test macro-F1: {f1_score(actual, predicted, labels=classes, average='macro', zero_division=0):.4f}")
    print("Confusion matrix (rows: actual, columns: predicted):", LABELS)
    print(confusion_matrix(actual, predicted, labels=classes))
    print(f"Predictions saved to {output / 'cnn_test_predictions.csv'}")


def test_examples(root, ground_truth):
    examples = []
    seen = set()
    with ground_truth.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            image_id, label = row["image_id"].strip(), row["ground_truth"].strip()
            sequence, separator, stamp = image_id.partition("_")
            if (separator != "_" or not sequence.startswith("steer")
                    or not sequence[5:].isdigit() or not stamp.isdigit()
                    or label not in LABELS or image_id in seen):
                raise ValueError(f"Invalid or duplicate test row: {row}")
            image = root / "testing" / sequence / "images" / f"{stamp}.jpg"
            if not image.is_file():
                raise FileNotFoundError(f"Missing test frame: {image}")
            seen.add(image_id)
            examples.append((image_id, image, label))
    if not examples:
        raise ValueError(f"No test examples found in {ground_truth}")
    return examples


def train(training, validation, output, epochs, batch_size):
    import torch
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
    from torch import nn
    from torch.utils.data import DataLoader

    random.seed(42)
    torch.manual_seed(42)
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    )
    print(f"Training on {device}", flush=True)
    train_loader = DataLoader(frame_dataset(training), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(frame_dataset(validation), batch_size=batch_size)
    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    best_f1 = -1
    for epoch in range(1, epochs + 1):
        model.train()
        loss_total = 0.0
        for images, labels, _ in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(images.to(device)), labels.to(device))
            loss.backward()
            optimizer.step()
            loss_total += loss.item() * len(labels)

        model.eval()
        actual, predicted, ids = [], [], []
        with torch.inference_mode():
            for images, labels, image_ids in val_loader:
                predicted.extend(model(images.to(device)).argmax(dim=1).cpu().tolist())
                actual.extend(labels.tolist())
                ids.extend(image_ids)
        accuracy = accuracy_score(actual, predicted)
        macro_f1 = f1_score(actual, predicted, labels=range(len(LABELS)), average="macro", zero_division=0)
        print(
            f"Epoch {epoch:2d} | train loss {loss_total / len(training):.4f} | "
            f"val accuracy {accuracy:.4f} | val macro-F1 {macro_f1:.4f}",
            flush=True,
        )
        if macro_f1 > best_f1:
            best_f1 = macro_f1
            torch.save(
                {"state_dict": model.state_dict(), "labels": LABELS, "epoch": epoch,
                 "accuracy": accuracy, "macro_f1": macro_f1},
                output / "cnn_best.pt",
            )
            write_csv(
                output / "cnn_val_predictions.csv",
                ("image_id", "ground_truth", "cnn_prediction"),
                ((i, LABELS[y], LABELS[p]) for i, y, p in zip(ids, actual, predicted)),
            )
            best_epoch = epoch
            best_matrix = confusion_matrix(actual, predicted, labels=range(len(LABELS)))

    print(f"Best epoch: {best_epoch}. Confusion matrix (rows: actual, columns: predicted).")
    print(LABELS)
    print(best_matrix)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="HDIN folder containing training/ and validation/")
    parser.add_argument("--output", type=Path, default=Path("cnn_output"))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--labels-only", action="store_true")
    parser.add_argument("--checkpoint", type=Path, help="Evaluate this saved CNN on the test split")
    parser.add_argument("--ground-truth", type=Path, help="CSV with test image_id and ground_truth")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")

    if args.checkpoint or args.ground_truth:
        if not (args.checkpoint and args.ground_truth) or args.labels_only:
            parser.error("Test evaluation requires --checkpoint and --ground-truth")
        evaluate_checkpoint(args.root, args.checkpoint, args.ground_truth, args.output, args.batch_size)
        return

    training = load_split(args.root, "training")
    validation = load_split(args.root, "validation")
    overlap = {path.parent.parent.name for _, path, _ in training} & {
        path.parent.parent.name for _, path, _ in validation
    }
    if overlap:
        raise ValueError(f"Flight sequences overlap between splits: {sorted(overlap)}")
    args.output.mkdir(parents=True, exist_ok=True)
    for split, examples in (("train", training), ("val", validation)):
        counts = Counter(label for _, _, label in examples)
        print(f"{split}: {len(examples)} frames | " + ", ".join(f"{label}={counts[label]}" for label in LABELS))
        write_csv(
            args.output / f"{split}_labels.csv",
            ("image_id", "ground_truth"),
            ((image_id, label) for image_id, _, label in examples),
        )
    if not args.labels_only:
        train(training, validation, args.output, args.epochs, args.batch_size)


if __name__ == "__main__":
    main()
