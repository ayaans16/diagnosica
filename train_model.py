"""Train the brain tumor classifier and report cross-validated accuracy.

The dataset is far too small to train a CNN from scratch, so features come from
a frozen MobileNetV2 (pretrained on ImageNet) and only a logistic regression
layer is fitted on top.
"""
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "backend"))
from heatmap import FEATURE_LAYER, evidence  # noqa: E402
from preprocess import IMAGE_SIZE, load_scan, to_batch  # noqa: E402

DATA_DIR = ROOT / "dataset"
MODEL_DIR = ROOT / "backend" / "model"
CLASSES = ("no", "yes")  # index is the label: 1 = tumor

AUGMENTED_COPIES = 8
L2 = 0.1
FOLDS = 5
REPEATS = 3
DUPLICATE_SIMILARITY = 0.97

# NumPy on Apple silicon emits spurious warnings for valid matrix products.
np.seterr(divide="ignore", over="ignore", invalid="ignore")


def load_dataset():
    scans, labels = [], []
    for label, name in enumerate(CLASSES):
        for path in sorted((DATA_DIR / name).iterdir()):
            try:
                scans.append(load_scan(path))
            except OSError as error:
                print(f"Skipping unreadable file {path}: {error}")
                continue
            labels.append(label)
    return scans, np.array(labels)


def group_duplicates(scans):
    """Give copies of the same scan one group id, so they never straddle a split."""
    thumbs = np.stack([np.asarray(s.resize((32, 32)), dtype=float).ravel() for s in scans])
    thumbs -= thumbs.mean(axis=1, keepdims=True)
    thumbs /= np.linalg.norm(thumbs, axis=1, keepdims=True) + 1e-9
    groups = np.arange(len(scans))
    for i, j in zip(*np.where(np.triu(thumbs @ thumbs.T, 1) > DUPLICATE_SIMILARITY)):
        groups[groups == groups[j]] = groups[i]
    return groups


def assign_folds(labels, groups, seed):
    """Split into folds, balancing classes and keeping each group together."""
    rng = np.random.default_rng(seed)
    folds = np.zeros(len(labels), dtype=int)
    for label in range(len(CLASSES)):
        sizes = np.zeros(FOLDS)
        for group in rng.permutation(np.unique(groups[labels == label])):
            members = (groups == group) & (labels == label)
            fold = sizes.argmin()
            folds[members] = fold
            sizes[fold] += members.sum()
    return folds


def augment(scan, rng):
    """Random flip, rotation, zoom, shift and brightness."""
    if rng.random() < 0.5:
        scan = ImageOps.mirror(scan)
    zoom = rng.uniform(0.9, 1.1)
    angle = np.deg2rad(rng.uniform(-15, 15))
    cos, sin = np.cos(angle) / zoom, np.sin(angle) / zoom
    center = IMAGE_SIZE[0] / 2
    dx, dy = rng.uniform(-10, 10, 2)
    matrix = (cos, sin, center * (1 - cos - sin) + dx, -sin, cos, center * (1 + sin - cos) + dy)
    scan = scan.transform(IMAGE_SIZE, Image.AFFINE, matrix, Image.BILINEAR)
    pixels = np.asarray(scan, dtype="float32") * rng.uniform(0.85, 1.15)
    return Image.fromarray(np.clip(pixels, 0, 255).astype("uint8"))


def build_feature_extractor():
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet"
    )
    pooled = tf.keras.layers.GlobalAveragePooling2D()(base.get_layer(FEATURE_LAYER).output)
    return tf.keras.Model(base.input, pooled)


def fit_classifier(features, labels):
    """Class-balanced logistic regression. Returns weights and bias for raw features."""
    # features is (copies, scans, dims); every copy shares its scan's label.
    x = features.reshape(-1, features.shape[-1]).astype(float)
    y = np.tile(labels, len(features))
    mean, std = x.mean(axis=0), x.std(axis=0) + 1e-3
    x = (x - mean) / std
    sample_weight = 0.5 / np.bincount(y)[y]

    def loss(params):
        weights, bias = params[:-1], params[-1]
        logits = x @ weights + bias
        error = sample_weight * (sigmoid(logits) - y)
        value = (sample_weight * (np.logaddexp(0, logits) - y * logits)).sum()
        value += L2 / 2 * (weights**2).sum()
        return value, np.append(x.T @ error + L2 * weights, error.sum())

    params = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B").x
    weights = params[:-1] / std
    return weights, params[-1] - mean @ weights


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -50, 50)))


def evaluate(labels, scores):
    predicted = scores >= 0.5
    tumor, healthy = scores[labels == 1], scores[labels == 0]
    return {
        "accuracy": (predicted == labels).mean(),
        "sensitivity": predicted[labels == 1].mean(),
        "specificity": (~predicted[labels == 0]).mean(),
        "auc": (tumor[:, None] > healthy).mean(),
    }


def cross_validate(features, labels, groups):
    results = []
    for seed in range(REPEATS):
        folds = assign_folds(labels, groups, seed)
        scores = np.zeros(len(labels))
        for fold in range(FOLDS):
            test = folds == fold
            weights, bias = fit_classifier(features[:, ~test], labels[~test])
            scores[test] = sigmoid(features[0][test] @ weights + bias)  # originals only
        results.append(evaluate(labels, scores))
    return {key: round(float(np.mean([r[key] for r in results])), 3) for key in results[0]}


def typical_evidence(extractor, scans, labels, weights, bias):
    """Average evidence per grid cell, counting both classes equally."""
    grid = tf.keras.Model(extractor.input, extractor.get_layer(FEATURE_LAYER).output)
    cells = evidence(grid.predict(to_batch(scans), verbose=0), weights, bias)
    return np.mean([cells[labels == label].mean(axis=0) for label in (0, 1)], axis=0)


def main():
    scans, labels = load_dataset()
    groups = group_duplicates(scans)
    distinct = len(np.unique(groups))
    print(f"{len(scans)} scans, {distinct} distinct, {labels.sum()} with a tumor")

    extractor = build_feature_extractor()
    rng = np.random.default_rng(0)
    copies = [scans] + [[augment(s, rng) for s in scans] for _ in range(AUGMENTED_COPIES)]
    features = np.stack([extractor.predict(to_batch(c), verbose=0) for c in copies])

    metrics = cross_validate(features, labels, groups)
    print("Cross-validated:", metrics)

    # The shipped model is fitted on every scan; the metrics above estimate it.
    weights, bias = fit_classifier(features, labels)
    output = tf.keras.layers.Dense(1, activation="sigmoid")
    model = tf.keras.Model(extractor.input, output(extractor.output))
    output.set_weights([weights[:, None], np.array([bias])])

    MODEL_DIR.mkdir(exist_ok=True)
    model.save(MODEL_DIR / "brain_tumor_model.keras")
    typical = typical_evidence(extractor, scans, labels, weights, bias)
    np.save(MODEL_DIR / "typical_evidence.npy", typical.astype("float32"))
    report = {"scans": len(scans), "distinct_scans": distinct, "cross_validation": metrics}
    (MODEL_DIR / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved model and metrics to {MODEL_DIR}")


if __name__ == "__main__":
    main()
