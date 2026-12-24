"""Evaluate AgriScan models on the held-out field test split.

Compares the lab-only model (v1) with the field-aware model (v3) on the same
images, so a result can never be credited to the wrong checkpoint.
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy.optimize import minimize_scalar
from sklearn.metrics import accuracy_score, classification_report, f1_score

IMG_SIZE = 224
BATCH_SIZE = 32
CLASSES = [
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___healthy",
]


def file_hash(path: Path) -> str:
    """Return a short SHA-256 fingerprint of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()[:16]


def load_split(path: Path, name: str) -> tuple[list[str], np.ndarray]:
    """Load one saved field split and check that every image is present."""
    record = json.loads(Path(path).read_text())
    files = record[f"field_{name}_fps"]
    labels = np.array(record[f"field_{name}_labels"], dtype=int)
    missing = [f for f in files if not Path(f).exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} of {len(files)} {name} images are missing, e.g. {missing[0]}"
        )
    return files, labels


def load_image(path: str) -> tf.Tensor:
    """Read an image the same way the training pipeline did."""
    image = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
    return tf.image.resize(image, [IMG_SIZE, IMG_SIZE]) / 255.0


def augmented_views(image: tf.Tensor) -> tf.Tensor:
    """Return the five test-time augmentation views used in the notebook."""
    crop = tf.image.resize(tf.image.central_crop(image, 0.9), [IMG_SIZE, IMG_SIZE])
    views = [
        image,
        tf.image.flip_left_right(image),
        tf.image.adjust_brightness(image, 0.1),
        tf.image.adjust_brightness(image, -0.1),
        crop,
    ]
    return tf.clip_by_value(tf.stack(views), 0.0, 1.0)


def predict(model, files: list[str], tta: bool = False) -> np.ndarray:
    """Return class probabilities, averaged over augmented views if tta is set."""
    views = 5 if tta else 1
    prepare = (lambda p: augmented_views(load_image(p))) if tta else (lambda p: load_image(p)[None])
    data = (
        tf.data.Dataset.from_tensor_slices(files)
        .map(prepare, num_parallel_calls=tf.data.AUTOTUNE)
        .unbatch()
        .batch(BATCH_SIZE)
        .prefetch(tf.data.AUTOTUNE)
    )
    probabilities = model.predict(data, verbose=0)
    return probabilities.reshape(len(files), views, -1).mean(axis=1)


def apply_temperature(probabilities: np.ndarray, temperature: float) -> np.ndarray:
    """Rescale probabilities with a softmax temperature."""
    logits = np.log(np.clip(probabilities, 1e-8, 1.0)) / temperature
    logits -= logits.max(axis=1, keepdims=True)
    scaled = np.exp(logits)
    return scaled / scaled.sum(axis=1, keepdims=True)


def fit_temperature(probabilities: np.ndarray, labels: np.ndarray) -> float:
    """Fit the temperature that minimises log loss on validation data."""
    rows = np.arange(len(labels))

    def loss(temperature: float) -> float:
        """Return the mean log loss at a temperature."""
        return -np.log(apply_temperature(probabilities, temperature)[rows, labels] + 1e-12).mean()

    return float(minimize_scalar(loss, bounds=(0.05, 20.0), method="bounded").x)


def calibration_error(probabilities: np.ndarray, labels: np.ndarray, bins: int = 10) -> float:
    """Return the expected calibration error."""
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == labels
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    return float(sum(
        abs(correct[index == b].mean() - confidence[index == b].mean()) * (index == b).mean()
        for b in range(bins) if (index == b).any()
    ))


def summarise(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    """Return accuracy, macro F1 and a per-class report."""
    predicted = probabilities.argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(labels, predicted)),
        "macro_f1": float(f1_score(labels, predicted, average="macro", zero_division=0)),
        "per_class": classification_report(
            labels, predicted, labels=range(len(CLASSES)), target_names=CLASSES,
            output_dict=True, zero_division=0,
        ),
    }


def evaluate(v1_path: Path, v3_path: Path, split_path: Path) -> dict:
    """Evaluate both checkpoints, then calibrate v3 on the validation split."""
    v1_hash, v3_hash = file_hash(v1_path), file_hash(v3_path)
    if v1_hash == v3_hash:
        raise ValueError("The v1 and v3 paths point to identical files.")
    test_files, test_labels = load_split(split_path, "test")
    val_files, val_labels = load_split(split_path, "val")

    v1 = tf.keras.models.load_model(v1_path, compile=False)
    v3 = tf.keras.models.load_model(v3_path, compile=False)
    v3_tta = predict(v3, test_files, tta=True)
    temperature = fit_temperature(predict(v3, val_files, tta=True), val_labels)

    return {
        "evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "test_images": len(test_files),
        "checkpoints": {
            "v1": {"file": Path(v1_path).name, "sha256": v1_hash},
            "v3": {"file": Path(v3_path).name, "sha256": v3_hash},
        },
        "v1": summarise(test_labels, predict(v1, test_files)),
        "v3": summarise(test_labels, predict(v3, test_files)),
        "v3_tta": summarise(test_labels, v3_tta),
        "calibration": {
            "temperature": temperature,
            "test_ece_before": calibration_error(v3_tta, test_labels),
            "test_ece_after": calibration_error(apply_temperature(v3_tta, temperature), test_labels),
        },
    }


def main() -> None:
    """Parse arguments, run the evaluation and save the results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, required=True)
    parser.add_argument("--v3", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("field_results.json"))
    args = parser.parse_args()

    results = evaluate(args.v1, args.v3, args.split)
    args.out.write_text(json.dumps(results, indent=2))
    for name in ("v1", "v3", "v3_tta"):
        print(f"{name:7} accuracy {results[name]['accuracy']:.4f}  macro F1 {results[name]['macro_f1']:.4f}")
    print("calibration", results["calibration"])
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
