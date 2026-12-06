"""PowerVision Lab 8. Run from the HDIN project root. See the worksheet for commands."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

MODEL = "qwen3-vl:8b-instruct"
OPTIONS = {"temperature": 0, "seed": 0, "num_ctx": 4096, "num_predict": 64}
LABELS = ("Left", "Straight", "Right")
SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string", "enum": list(LABELS)}},
    "required": ["answer"],
    "additionalProperties": False,
}

V0 = (
    "You are given one forward-facing image from an indoor drone. "
    "Predict the drone's next steering command from the attached image. "
    "Choose one command: Left, Straight, or Right. "
    "Return a JSON object with one field named answer."
)

PROMPTS = {
    "v0": V0,
    # Control: rephrase only the opening sentence. Expect no systematic gain.
    "v1": V0.replace(
        "You are given one forward-facing image from an indoor drone.",
        "The attached image is a forward-facing view from an indoor drone.",
    ),
    # Add one visual cue. Expect fewer confusions between Straight and turns.
    "v2": V0 + " Use the direction of the open path ahead relative to the center of the image.",
}
PROMPTS["v3"] = (

    "Look at the indoor drone camera image and identify the direction of the "

    "traversable floor or corridor ahead. Use the drone's viewpoint. "

    "Choose Left if the path bends or opens to the left of the camera center. "

    "Choose Right if it bends or opens to the right. "

    "Choose Straight if the path continues approximately through the center. "

    "Return a JSON object with one field named answer, containing Left, Straight, or Right."

)

PROMPTS["v4"] = (

    "Predict the drone's next steering adjustment from this single frame. "

    "Look at where the center of the open passage ahead lies relative to the camera's center. "

    "If the drone is aimed to the right of that passage, choose Left. "

    "If it is aimed to the left, choose Right. "

    "If it is already aligned, choose Straight. "

    "A straight hallway can still require a left or right adjustment. "

    "Return a JSON object with one field named answer, containing Left, Straight, or Right."

)

FOLDERS = {"train": "training", "val": "validation", "test": "testing"}


def load_examples(args):
    # HDIN already has saved JPG frames. The ID is the same as in ground_truth.csv.
    folder = args.root / FOLDERS[args.split]
    sequences = sorted(folder.glob("steer*"))
    examples = {}
    for sequence in sequences:
        images = sorted((sequence / "images").glob("*.jpg"))
        labels = [None] * len(images)
        if args.split != "test" and args.labels is None and images:
            path = sequence / "sync_steering.txt"
            values = [
                float(line) for line in path.read_text().splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
            if len(values) != len(images) or not all(map(math.isfinite, values)):
                raise ValueError(f"Steering values do not align with the images in {sequence}")
            cutoff = args.steering_threshold
            labels = [
                "Left" if value < -cutoff else "Right" if value > cutoff else "Straight"
                for value in values
            ]
        for image, label in zip(images, labels):
            examples[f"{sequence.name}_{image.stem}"] = (image, label)

    if args.labels:
        # CSV overrides directory enumeration and preserves the baseline IDs.
        # For test runs, only image_id is used, even if other columns exist.
        chosen = {}
        with args.labels.open(newline="", encoding="utf-8-sig") as source:
            for row in csv.DictReader(source):
                image_id = row["image_id"].strip()
                if image_id in chosen:
                    raise ValueError(f"Duplicate image_id: {image_id}")
                image, _ = examples[image_id]
                label = None if args.split == "test" else row["ground_truth"].strip()
                if args.split != "test" and label not in LABELS:
                    raise ValueError(f"Unexpected ground truth {label!r} for {image_id}")
                chosen[image_id] = (image, label)
        examples = chosen

    if not examples:
        raise ValueError(f"No images found under {folder}/steer*/images")
    return [(image_id, *examples[image_id]) for image_id in sorted(examples)]


def training_subset(examples, size):
    # Shuffle each label group with a fixed seed, then take turns across groups.
    # All three prompts are zero-shot, so no examples need to be excluded.
    groups = [[row for row in examples if row[2] == label] for label in LABELS]
    rng = random.Random(0)
    for group in groups:
        rng.shuffle(group)
    selected = []
    while len(selected) < min(size, len(examples)):
        for group in groups:
            if group and len(selected) < size:
                selected.append(group.pop())
    return selected


def parse_prediction(raw):
    try:
        output = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if isinstance(output, dict) and output.keys() == {"answer"} and output["answer"] in LABELS:
        return output["answer"]
    return None


def predict(chat, prompt, image):
    message = {"role": "user", "content": prompt}
    start = perf_counter()
    if image is not None:
        # Pass bytes as an image attachment so the model never sees the path.
        message["images"] = [image.read_bytes()]
    reply = chat(
        model=MODEL, messages=[message], format=SCHEMA, options=OPTIONS, think=False
    )
    raw = reply.message.content or ""
    return {
        "raw": raw,
        "prediction": parse_prediction(raw),
        "seconds": perf_counter() - start,
        "prompt_tokens": reply.prompt_eval_count,
    }


def run(args, version, examples):
    prompt = PROMPTS[version]
    print(f"\n{version} prompt for the first example:\n{prompt}", flush=True)
    print(f"Image attachment: {'none' if args.no_image else 'one HDIN frame'}", flush=True)
    setup = {
        "model": MODEL,
        "options": OPTIONS,
        "think": False,
        "schema": SCHEMA,
        "prompt": prompt,
        "version": version,
        "split": args.split,
        "with_images": not args.no_image,
        "examples": [
            [image_id, label, None if args.no_image else sha256(image.read_bytes()).hexdigest()]
            for image_id, image, label in examples
        ],
    }
    fingerprint = sha256(json.dumps(setup, sort_keys=True).encode()).hexdigest()[:16]
    folder = args.root / "eval" / "llm_runs"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{version}_{args.split}_{fingerprint}.jsonl"
    results = []
    if path.exists():
        with path.open(encoding="utf-8") as source:
            if json.loads(source.readline()) != setup:
                raise ValueError(f"Run setup does not match {path}")
            results = [json.loads(line) for line in source]
        expected_ids = [row[0] for row in examples[:len(results)]]
        if [row["image_id"] for row in results] != expected_ids:
            raise ValueError(f"Saved responses do not match the requested image IDs: {path}")
        print(f"Loaded {len(results)} saved responses.", flush=True)
    else:
        path.write_text(json.dumps(setup) + "\n", encoding="utf-8")

    if len(results) < len(examples):
        import ollama

        with path.open("a", encoding="utf-8") as sink:
            for index, (image_id, image, label) in enumerate(
                examples[len(results):], start=len(results) + 1
            ):
                output = predict(ollama.chat, prompt, None if args.no_image else image)
                row = {"image_id": image_id, "ground_truth": label, **output}
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                results.append(row)
                preview = f" raw={row['raw']!r}" if args.smoke else ""
                print(
                    f"{index}/{len(examples)} {row['prediction'] or 'INVALID'} "
                    f"({row['seconds']:.2f}s, {row['prompt_tokens']} prompt tokens){preview}",
                    flush=True,
                )

    print(f"Responses: {path}")
    return results


def report(rows):
    print(f"Invalid: {sum(row['prediction'] is None for row in rows)}/{len(rows)}")
    print(f"Mean seconds per example: {mean(row['seconds'] for row in rows):.2f}")
    peak = max((row["prompt_tokens"] or 0 for row in rows))
    print(f"Peak prompt tokens: {peak}/{OPTIONS['num_ctx']}")
    if rows[0]["ground_truth"] is None:
        return

    pairs = [(row["ground_truth"], row["prediction"]) for row in rows]
    counts = Counter(truth for truth, _ in pairs)
    accuracy = sum(truth == prediction for truth, prediction in pairs) / len(pairs)
    per_class = []
    for label in LABELS:
        hits = sum(truth == prediction == label for truth, prediction in pairs)
        predicted = sum(prediction == label for _, prediction in pairs)
        denominator = counts[label] + predicted
        per_class.append(2 * hits / denominator if denominator else 0)
    print(f"Class counts: {dict(counts)}")
    print(f"Accuracy: {accuracy:.4f} | Macro-F1: {mean(per_class):.4f}")
    print(f"Majority-class accuracy: {max(counts.values()) / len(rows):.4f}")
    print("Confusion matrix columns: " + ", ".join((*LABELS, "INVALID")))
    for label in LABELS:
        print(label, [pairs.count((label, predicted)) for predicted in (*LABELS, None)])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=FOLDERS)
    parser.add_argument("versions", nargs="+", choices=PROMPTS)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--labels", type=Path, help="Existing split CSV with image_id and ground_truth")
    parser.add_argument(
        "--steering-threshold", type=float,
        help="The existing lab's symmetric cutoff, if it uses Left < -cutoff and Right > cutoff",
    )
    parser.add_argument("--size", type=int, default=18, help="Number of training images")
    parser.add_argument("--smoke", action="store_true", help="Run and display three training outputs")
    parser.add_argument("--no-image", action="store_true", help="Training-only leakage diagnostic")
    args = parser.parse_args()
    if args.split == "test" and len(args.versions) != 1:
        parser.error("Select one final prompt for the test set.")
    if args.split != "train" and (args.smoke or args.no_image):
        parser.error("--smoke and --no-image use training images.")
    if args.split != "test" and args.labels is None and args.steering_threshold is None:
        parser.error("Use --labels with your split CSV or --steering-threshold with your existing cutoff.")
    if args.steering_threshold is not None and (
        not math.isfinite(args.steering_threshold) or args.steering_threshold < 0
    ):
        parser.error("--steering-threshold must be a finite nonnegative number.")
    if args.size < 1:
        parser.error("--size must be positive.")
    try:
        examples = load_examples(args)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    if args.split == "train":
        examples = training_subset(examples, 3 if args.smoke else args.size)

    baseline = None
    for version in args.versions:
        rows = run(args, version, examples)
        report(rows)
        if baseline is None:
            baseline = rows
        elif args.split != "test":
            before_after = [
                (before["prediction"] == before["ground_truth"],
                 after["prediction"] == after["ground_truth"])
                for before, after in zip(baseline, rows)
            ]
            print(f"Versus {args.versions[0]}: {before_after.count((False, True))} fixes, "
                  f"{before_after.count((True, False))} breaks")
    if args.split == "test":
        path = args.root / "eval" / "llm.csv"
        with path.open("w", newline="", encoding="utf-8") as sink:
            writer = csv.writer(sink)
            writer.writerow(["image_id", "llm_prediction"])
            writer.writerows((row["image_id"], row["prediction"] or "INVALID") for row in rows)
        print(f"Wrote {len(rows)} predictions to {path}")


if __name__ == "__main__":
    main()

