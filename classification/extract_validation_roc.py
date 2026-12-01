"""Extract reproducible validation ROC data using the already-frozen DS483 classifier

Run from the ds483-arxiv project root with the existing virtual environment
This script never retrains, modifies protected results, or calls AWS
"""

import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve


def checksum(path):
    # Compute hashes without modifying source artifacts
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    # Raise a descriptive error before exporting any measurements
    if not condition:
        raise ValueError(message)


def main():
    root = Path.cwd().resolve()
    sys.path.insert(0, str(root))

    from classification.evaluate import load_validation_data

    model_dir = root / "classification" / "models" / "full_40000_seed42"
    model_path = model_dir / "classifier.joblib"
    validation_path = root / "classification" / "data" / "validation.jsonl"
    freeze_path = root / "classification" / "results" / "model_freeze.json"
    validation_results_path = model_dir / "validation_2024.json"
    data_manifest_path = root / "classification" / "ec2-data-manifest.json"

    for path in (model_path, validation_path, freeze_path, validation_results_path, data_manifest_path):
        require(path.is_file(), f"Required file is missing: {path}")

    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    manifest = json.loads(data_manifest_path.read_text(encoding="utf-8"))
    previous = json.loads(validation_results_path.read_text(encoding="utf-8"))

    model_sha = checksum(model_path)
    validation_sha = checksum(validation_path)
    require(model_sha == freeze["model_sha256"], "Frozen model checksum mismatch")
    require(validation_sha == manifest["datasets"]["validation.jsonl"]["sha256"],
            "2024 validation dataset checksum mismatch")
    print("Frozen model checksum: VERIFIED", flush=True)
    print("2024 validation checksum: VERIFIED", flush=True)

    # Reuse the project's original per-record validation checks
    texts, labels, ids = load_validation_data()
    require(len(texts) == len(ids) == 77187, "Validation record count mismatch")
    require(len(texts) == freeze["validation_records"], "Freeze record count mismatch")
    print(f"Validated records: {len(texts):,}", flush=True)

    # Load only the checksum-verified local model and make one scoring pass
    model = joblib.load(model_path)
    classes = [str(value) for value in model.classes_]
    expected_classes = ["cs.AI", "cs.CL", "cs.CR", "cs.CV",
                        "cs.DB", "cs.LG", "cs.NI", "cs.RO"]
    require(classes == expected_classes, "Unexpected frozen model classes or ordering")
    print("Computing validation probabilities with the frozen model...", flush=True)
    probabilities = np.asarray(model.predict_proba(texts), dtype=np.float64)
    require(probabilities.shape == (len(labels), len(classes)), "Unexpected score dimensions")
    require(np.isfinite(probabilities).all(), "Nonfinite probability values")
    require(np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5),
            "Predicted category probabilities do not sum to one")

    predicted = np.asarray(classes, dtype=object)[probabilities.argmax(axis=1)]
    y_true = np.asarray(labels, dtype=object)
    matrix = confusion_matrix(y_true, predicted, labels=classes).tolist()
    observed_accuracy = float(accuracy_score(y_true, predicted))
    observed_macro_f1 = float(f1_score(y_true, predicted, labels=classes, average="macro"))

    # Require agreement with the existing evaluation before accepting ROC values
    require(abs(observed_accuracy - float(freeze["validation_accuracy"])) < 1e-12,
            "Accuracy does not reproduce frozen validation result")
    require(abs(observed_macro_f1 - float(freeze["validation_macro_f1"])) < 1e-12,
            "Macro-F1 does not reproduce frozen validation result")
    if "confusion_matrix" in previous:
        require(matrix == previous["confusion_matrix"],
                "Confusion matrix differs from saved 2024 validation result")
    if "category_order" in previous:
        require(classes == list(previous["category_order"]), "Saved category order mismatch")
    print(f"Validation accuracy reproduced: {observed_accuracy:.6f}", flush=True)
    print(f"Validation macro-F1 reproduced: {observed_macro_f1:.6f}", flush=True)
    if "confusion_matrix" in previous:
        print("Saved validation confusion matrix: EXACT MATCH", flush=True)

    # Export compact, interpolated curve points while retaining exact AUC scores
    grid = np.linspace(0.0, 1.0, 501)
    curves = {}
    auc_values = []
    for column, label in enumerate(classes):
        binary_truth = (y_true == label).astype(int)
        fpr, tpr, _ = roc_curve(binary_truth, probabilities[:, column])
        auc_value = float(roc_auc_score(binary_truth, probabilities[:, column]))
        auc_values.append(auc_value)
        curves[label] = {
            "auc": auc_value,
            "positives": int(binary_truth.sum()),
            "fpr": grid.tolist(),
            "tpr": np.interp(grid, fpr, tpr).tolist(),
        }

    macro_auc = float(np.mean(auc_values))
    require(0.0 <= macro_auc <= 1.0, "Invalid macro AUC")
    payload = {
        "experiment": "post_hoc_2024_validation_ovr_roc",
        "dataset": "2024_validation",
        "purpose": "paper visualization only; no model fitting or selection",
        "frozen_model_sha256": model_sha,
        "validation_sha256": validation_sha,
        "records": len(labels),
        "category_order": classes,
        "validation_accuracy_reproduced": observed_accuracy,
        "validation_macro_f1_reproduced": observed_macro_f1,
        "macro_ovr_roc_auc": macro_auc,
        "roc_auc_type": "unweighted mean of eight binary one-vs-rest AUC values",
        "curves": curves,
        "note": "Curve points interpolated onto a 501-point FPR grid; AUC values calculated from all original scores",
    }
    destination = Path.home() / "Desktop" / "DS483_validation_roc_curves.json"
    require(not destination.exists(), f"Refusing to overwrite existing file: {destination}")
    destination.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Macro one-vs-rest ROC AUC: {macro_auc:.6f}", flush=True)
    print("Per-category AUC:", flush=True)
    for label in classes:
        print(f"  {label}: {curves[label]['auc']:.6f}", flush=True)
    print(f"Saved ROC evidence: {destination}", flush=True)
    print("No protected final-test files were accessed", flush=True)


if __name__ == "__main__":
    main()
