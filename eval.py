"""Score PowerVision predictions against saved HDIN labels."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path

LABELS = ("Left", "Straight", "Right")


def read_labels(path, column, allowed):
    labels = {}
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row in csv.DictReader(source):
            image_id, label = row["image_id"].strip(), row[column].strip()
            if not image_id or image_id in labels or label not in allowed:
                raise ValueError(f"{path}: invalid or duplicate row {row}")
            labels[image_id] = label
    if not labels:
        raise ValueError(f"{path}: no rows")
    return labels


def print_score(method, subset, ids, truth, predictions):
    if ids - predictions.keys():
        print(f"{method},{subset},{len(ids)},NA,NA")
        return
    counts = Counter((truth[i], predictions[i]) for i in ids)
    hits = sum(counts[label, label] for label in LABELS)
    scores = []
    for label in LABELS:
        support = sum(n for (actual, _), n in counts.items() if actual == label)
        selected = sum(n for (_, predicted), n in counts.items() if predicted == label)
        scores.append(2 * counts[label, label] / (support + selected) if support + selected else 0)
    print(f"{method},{subset},{len(ids)},{hits / len(ids):.4f},{sum(scores) / len(LABELS):.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--truth", type=Path, default=Path("ground_truth.csv"))
    parser.add_argument("--human", type=Path, default=Path("human_eval.csv"))
    parser.add_argument("--symbolic", type=Path, default=Path("symbolic_eval.csv"))
    parser.add_argument("--ml", type=Path, default=Path("ml_eval.csv"))
    parser.add_argument("--llm", type=Path, default=Path("llm_eval.csv"))
    parser.add_argument("--diagnostics", action="store_true", help="Print full-test error counts")
    args = parser.parse_args()

    truth = read_labels(args.truth, "ground_truth", LABELS)
    human = read_labels(args.human, "human_prediction", LABELS)
    methods = {
        "Human": (args.human, human),
        "Symbolic": (args.symbolic, read_labels(args.symbolic, "symbolic_prediction", LABELS)),
        "CNN": (args.ml, read_labels(args.ml, "cnn_prediction", LABELS)),
        "Qwen": (args.llm, read_labels(args.llm, "llm_prediction", (*LABELS, "INVALID"))),
    }
    for method, (path, predictions) in methods.items():
        extra = predictions.keys() - truth.keys()
        missing = truth.keys() - predictions.keys()
        if extra or (method != "Human" and missing):
            raise ValueError(f"{path}: {len(extra)} unexpected and {len(missing)} missing test IDs")

    print("method,subset,n,accuracy,macro_f1")
    for method, (_, predictions) in methods.items():
        print_score(method, "human_subset", human.keys(), truth, predictions)
        print_score(method, "full_test", truth.keys(), truth, predictions)


    if args.diagnostics:
        classes = Counter(truth[i] for i in human)
        flights = Counter(i.split("_", 1)[0] for i in human)
        print("Human subset reference labels:", ", ".join(f"{k}={classes[k]}" for k in LABELS))
        print("Human subset flights:", ", ".join(f"{k}={n}" for k, n in sorted(flights.items())))
        print("flight,n,CNN_accuracy,Qwen_accuracy")
        groups = {}
        for image_id in truth:
            groups.setdefault(image_id.split("_", 1)[0], []).append(image_id)
        for flight, ids in sorted(groups.items()):
            cnn, qwen = [
                sum(methods[name][1][i] == truth[i] for i in ids) / len(ids)
                for name in ("CNN", "Qwen")
            ]
            print(f"{flight},{len(ids)},{cnn:.2%},{qwen:.2%}")
        steering_file = Path(__file__).parent / "evidence" / "test-steering.csv"
        with steering_file.open(newline="") as source:
            rows = list(csv.DictReader(source))
        steering = {row["image_id"]: float(row["scaled_angular_velocity"]) for row in rows}
        if len(rows) != len(steering) or steering.keys() != truth.keys():
            raise ValueError("Continuous steering IDs differ from the test reference")
        for image_id, value in steering.items():
            label = "Left" if value > .103 else "Right" if value < -.103 else "Straight"
            if not math.isfinite(value) or truth[image_id] != label:
                raise ValueError(f"Continuous steering disagrees with reference: {image_id}")
        near = sum(.083 <= abs(value) <= .123 for value in steering.values())
        print(f"Within 0.02 of either steering cutoff: {near}/{len(truth)} ({near/len(truth):.2%})")
        for cutoff in (.083, .123):
            changed = sum((abs(v) > cutoff) != (abs(v) > .103) for v in steering.values())
            print(f"Labels changed at cutoff {cutoff:.3f}: {changed}/{len(truth)}")
        print("flight,Left,Straight,Right")
        for flight, ids in sorted(groups.items()):
            counts = Counter(truth[i] for i in ids)
            print(f"{flight}," + ",".join(str(counts[label]) for label in LABELS))
        symbolic = methods["Symbolic"][1]
        swap = {"Left": "Right", "Right": "Left", "Straight": "Straight"}
        swapped = sum(swap[symbolic[i]] == answer for i, answer in truth.items())
        straight_ids = {i for i, answer in truth.items() if answer == "Straight"}
        turn_ids = truth.keys() - straight_ids
        false_turns = sum(symbolic[i] != "Straight" for i in straight_ids)
        print(f"Symbolic with Left/Right swapped: {swapped}/{len(truth)} ({swapped / len(truth):.2%})")
        print(f"Always Straight: {len(straight_ids)}/{len(truth)} ({len(straight_ids) / len(truth):.2%})")
        print(f"Symbolic predicted a turn on {false_turns}/{len(straight_ids)} Straight frames")
        for method in ("CNN", "Qwen"):
            count = sum(methods[method][1][i] == "Straight" for i in turn_ids)
            print(f"{method} predicted Straight on {count}/{len(turn_ids)} turn frames")
        qwen = methods["Qwen"][1]
        print(f"Invalid Qwen outputs (full test): {sum(v == 'INVALID' for v in qwen.values())}/{len(truth)}")
        print(f"Invalid Qwen outputs (human subset): {sum(qwen[i] == 'INVALID' for i in human)}/{len(human)}")


if __name__ == "__main__":
    main()

