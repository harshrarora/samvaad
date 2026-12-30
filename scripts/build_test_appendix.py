"""Export and independently check labeled confusion counts for the fixed test comparisons."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "results/tables"
DATA = ROOT / "handover/data/processed"
SCOPES = {"task9": "task9_test_table", "final": "test_final", "supplement": None}
TASKS = {"language": ("language_order", 12639), "grievance": ("department_order", 555)}
INDEX = "test_matrix_index.csv"
COUNTS = "test_confusion_counts.csv"


def metrics(cm):
    """Calculate hard-label scores from counts, including zero-prediction classes."""
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    correct = np.diag(cm)
    precision = correct / np.maximum(predicted, 1)
    recall = correct / np.maximum(support, 1)
    f1 = 2 * correct / np.maximum(support + predicted, 1)
    return dict(accuracy=correct.sum() / cm.sum(), macro_precision=precision.mean(),
                macro_recall=recall.mean(), macro_f1=f1.mean(),
                weighted_f1=np.average(f1, weights=support))


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def reference(task, scope):
    suffix = SCOPES[scope]
    if not suffix:
        return [{"model": "GaussianNB", "representation": "hybrid_svd (128d)"}]
    return read_csv(TABLES / f"{task}_{suffix}.csv")


def compare(row, original):
    if row["scope"] == "supplement":
        return "additional control"
    different = []
    for key in ("accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "roc_auc_ovr"):
        if "test_" + key in original:
            if abs(float(row[key]) - float(original["test_" + key])) > 0.000050001:
                different.append(key)
    return "drift: " + ", ".join(different) if different else "matches"


def check_matrix(cm, support):
    if (cm.shape != (len(support), len(support)) or not np.issubdtype(cm.dtype, np.integer)
            or np.any(cm < 0) or not np.array_equal(cm.sum(axis=1), support)):
        raise ValueError("Invalid counts or true-class support")


def read_labels(task):
    key, size = TASKS[task]
    labels = json.loads((DATA / "label_map.json").read_text(encoding="utf-8-sig"))[key]
    truth = np.load(DATA / "features" / task / "y_test.npy", allow_pickle=False)
    support = np.bincount(truth, minlength=len(labels))
    if len(truth) != size or len(labels) != len(support) or np.any(support == 0):
        raise ValueError("Unexpected frozen labels")
    return labels, support


def collect(rubric, final):
    index, cells = [], []
    for task in TASKS:
        labels, support = read_labels(task)
        for scope in SCOPES:
            folder = final if scope == "final" else rubric
            path = folder / f"{task}_{scope}_matrices.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            if (data["task"], data["scope"], data["labels"]) != (task, scope, labels):
                raise ValueError(f"Wrong labels or scope for {path.name}")
            expected = {row["model"]: row for row in reference(task, scope)}
            if sorted(expected) != sorted(r["model"] for r in data["records"]):
                raise ValueError(f"Missing, duplicated or unexpected models in {path.name}")
            for entry in data["records"]:
                cm = np.asarray(entry["counts"])
                check_matrix(cm, support)
                scores = metrics(cm)
                if any(not np.isclose(v, entry["scores"][k], atol=1e-12, rtol=0) for k, v in scores.items()):
                    raise ValueError(f"Inconsistent replay metrics for {entry['model']}")
                original = expected[entry["model"]]
                if entry["representation"] != original.get("representation"):
                    raise ValueError("Representation changed")
                # The two frozen DNN fit times in the traditional tables are historical.
                timing = "historical fit" if entry["model"].startswith("DNN - Best") else "replay"
                if entry["train_sec"] is None:
                    timing = "inference only" if entry["inf_sec"] is not None else "unavailable"
                row = dict(task=task, scope=scope, model=entry["model"], representation=entry["representation"],
                           n=int(cm.sum()), correct=int(cm.trace()),
                           **{k: f"{v:.10f}" for k, v in scores.items()},
                           roc_auc_ovr=f"{entry['scores']['roc_auc_ovr_macro']:.10f}",
                           train_sec=entry["train_sec"], inf_sec=entry["inf_sec"], timing=timing)
                for metric in (*scores, "roc_auc_ovr"):
                    row["original_" + metric] = original.get("test_" + metric, "")
                row["comparison"] = compare(row, original)
                index.append(row)
                for i, actual in enumerate(labels):
                    for j, predicted in enumerate(labels):
                        cells.append(dict(task=task, scope=scope, model=entry["model"],
                                          actual=actual, predicted=predicted, count=int(cm[i, j])))
    return index, cells


def verify(folder):
    """Read-only check. No test predictions or training are run here."""
    rows = read_csv(folder / INDEX)
    lookup = {}
    for cell in read_csv(folder / COUNTS):
        key = tuple(cell[k] for k in ("task", "scope", "model", "actual", "predicted"))
        if key in lookup:
            raise ValueError("Duplicate confusion cell")
        lookup[key] = int(cell["count"])
    expected = {(task, scope, r["model"]): r for task in TASKS for scope in SCOPES
                for r in reference(task, scope)}
    definitions = {task: read_labels(task) for task in TASKS}
    matrices = []
    for row in rows:
        key = row["task"], row["scope"], row["model"]
        original = expected.pop(key)
        labels, support = definitions[row["task"]]
        cm = np.array([[lookup.pop((*key, a, b)) for b in labels] for a in labels])
        check_matrix(cm, support)
        if (int(row["n"]) != cm.sum() or int(row["correct"]) != cm.trace()
                or row["representation"] != original.get("representation", "")
                or not 0 <= float(row["roc_auc_ovr"]) <= 1
                or any(not np.isclose(float(row[k]), v, atol=1e-9, rtol=0) for k, v in metrics(cm).items())
                or any(row["original_" + k] != original.get("test_" + k, "")
                       for k in (*metrics(cm), "roc_auc_ovr"))
                or compare(row, original) != row["comparison"]):
            raise ValueError(f"Score mismatch in {key}")
        matrices.append(dict(**row, labels=labels, counts=cm.tolist()))
    if expected or lookup:
        raise ValueError("Missing models or extra confusion cells")
    return matrices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rubric", type=Path)
    parser.add_argument("--final", type=Path)
    parser.add_argument("--output", type=Path, help="New appendix folder, separate from historical outputs")
    args = parser.parse_args()
    if any((args.rubric, args.final, args.output)):
        if not all((args.rubric, args.final, args.output)):
            parser.error("Supply all three paths to build or none to check")
        index, cells = collect(args.rubric, args.final)
        folder = args.output / "results/tables"
        folder.mkdir(parents=True, exist_ok=False)
        write_csv(folder / INDEX, index)
        write_csv(folder / COUNTS, cells)
    else:
        folder = TABLES
    matrices = verify(folder)
    if args.output:
        template = Path(__file__).with_name("matrix_viewer.html").read_text(encoding="utf-8")
        payload = json.dumps(matrices, allow_nan=False).replace("<", "\\u003c")
        appendix = args.output / "report/test_confusion_matrices.html"
        appendix.parent.mkdir(exist_ok=True)
        with appendix.open("x", encoding="utf-8") as stream:
            stream.write(template.replace("/*MATRICES*/[]", payload))
    print(f"Verified {len(matrices)} matrices and {sum(len(m['labels']) ** 2 for m in matrices)} cells.")
    for m in matrices:
        if m["comparison"].startswith("drift"):
            print(m["task"], m["scope"], m["model"], m["comparison"])


if __name__ == "__main__":
    main()
