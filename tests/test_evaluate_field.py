"""Tests for the field evaluation script, using tiny throwaway models."""

import json

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

import evaluate_field as ef


def build_model(favoured: int, path) -> None:
    """Save a model that always predicts one class."""
    bias = np.zeros(10, dtype="float32")
    bias[favoured] = 5.0
    model = tf.keras.Sequential([
        tf.keras.layers.Input((ef.IMG_SIZE, ef.IMG_SIZE, 3)),
        tf.keras.layers.GlobalAveragePooling2D(),
        tf.keras.layers.Dense(10, activation="softmax"),
    ])
    model.layers[-1].set_weights([np.zeros((3, 10), dtype="float32"), bias])
    model.save(path)


@pytest.fixture
def workspace(tmp_path):
    """Create images, a split file and two different checkpoints."""
    files = []
    for i in range(10):
        path = tmp_path / f"{i}.{'png' if i % 2 else 'jpg'}"
        Image.new("RGB", (40 + i, 30), (i * 20, 90, 60)).save(path)
        files.append(str(path))
    split = {
        "field_test_fps": files, "field_test_labels": [0] * 7 + [3] * 3,
        "field_val_fps": files, "field_val_labels": [0] * 7 + [3] * 3,
    }
    (tmp_path / "split.json").write_text(json.dumps(split))
    build_model(3, tmp_path / "v1.keras")
    build_model(0, tmp_path / "v3.keras")
    return tmp_path


def test_each_checkpoint_gets_its_own_score(workspace):
    result = ef.evaluate(workspace / "v1.keras", workspace / "v3.keras", workspace / "split.json")
    assert result["v1"]["accuracy"] == pytest.approx(0.3)
    assert result["v3"]["accuracy"] == pytest.approx(0.7)
    assert result["v3_tta"]["accuracy"] == pytest.approx(0.7)
    assert result["calibration"]["test_ece_after"] < result["calibration"]["test_ece_before"]


def test_same_checkpoint_twice_is_rejected(workspace):
    with pytest.raises(ValueError, match="identical"):
        ef.evaluate(workspace / "v3.keras", workspace / "v3.keras", workspace / "split.json")


def test_missing_images_are_reported(workspace):
    (workspace / "4.jpg").unlink()
    with pytest.raises(FileNotFoundError, match="1 of 10"):
        ef.load_split(workspace / "split.json", "test")
