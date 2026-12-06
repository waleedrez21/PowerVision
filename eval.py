"""Score PowerVision predictions against saved HDIN labels."""
import argparse
from collections import Counter
import csv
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
