from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from tensorflow import keras

from .config import Config
from .data import CLASS_NAMES, SpineSequence, load_roi
from .model import build_attention_model


def predict(model: keras.Model, sequence: SpineSequence) -> Tuple[np.ndarray, np.ndarray]:
    if sequence.shuffle:
        raise ValueError("Evaluation sequence must have shuffle=False")
    probabilities = model.predict(sequence, verbose=1)
    y_true = sequence.manifest["class_id"].to_numpy(dtype=np.int32)
    return y_true, probabilities


def metrics(y_true: np.ndarray, probabilities: np.ndarray) -> Dict[str, float]:
    y_pred = probabilities.argmax(axis=1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    one_hot = np.eye(len(CLASS_NAMES), dtype=np.float32)[y_true]
    try:
        macro_auc = roc_auc_score(
            one_hot, probabilities, average="macro", multi_class="ovr"
        )
    except ValueError:
        macro_auc = float("nan")

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
        "macro_ovr_auc": float(macro_auc),
    }


def study_cluster_bootstrap(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    study_ids: Sequence[str],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict:
    study_ids = np.asarray(study_ids).astype(str)
    unique_studies = np.unique(study_ids)
    by_study = {s: np.flatnonzero(study_ids == s) for s in unique_studies}
    rng = np.random.default_rng(seed)

    point = metrics(y_true, probabilities)
    samples = {k: [] for k in point}

    for _ in range(n_bootstrap):
        selected = rng.choice(unique_studies, size=len(unique_studies), replace=True)
        idx = np.concatenate([by_study[s] for s in selected])
        result = metrics(y_true[idx], probabilities[idx])
        for key, value in result.items():
            if np.isfinite(value):
                samples[key].append(value)

    out = {}
    for key, values in samples.items():
        values = np.asarray(values, dtype=float)
        out[key] = {
            "point": point[key],
            "lower_95": float(np.percentile(values, 2.5)) if len(values) else float("nan"),
            "upper_95": float(np.percentile(values, 97.5)) if len(values) else float("nan"),
        }
    return out


def save_classification_outputs(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    output_dir: Path,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    y_pred = probabilities.argmax(axis=1)

    report = classification_report(
        y_true,
        y_pred,
        labels=np.arange(len(CLASS_NAMES)),
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(output_dir / "classification_report.csv")

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(CLASS_NAMES)))
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm)
    fig.colorbar(im, ax=ax)
    ax.set_xticks(np.arange(len(CLASS_NAMES)), labels=CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(CLASS_NAMES)), labels=CLASS_NAMES)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    one_hot = np.eye(len(CLASS_NAMES), dtype=np.float32)[y_true]
    fig, ax = plt.subplots(figsize=(9, 8))
    for i, name in enumerate(CLASS_NAMES):
        fpr, tpr, _ = roc_curve(one_hot[:, i], probabilities[:, i])
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "roc_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def gradcam(model: keras.Model, image: np.ndarray, class_id: Optional[int] = None) -> np.ndarray:
    target = model.get_layer("soft_attention_2")
    feature_tensor = target.output[0]
    grad_model = keras.Model(model.input, [feature_tensor, model.output])

    x = tf.convert_to_tensor(image[None, ...], dtype=tf.float32)
    with tf.GradientTape() as tape:
        features, pred = grad_model(x, training=False)
        if class_id is None:
            class_id = int(tf.argmax(pred[0]))
        score = pred[:, class_id]

    grads = tape.gradient(score, features)
    weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
    cam = tf.reduce_sum(weights * features, axis=-1)[0]
    cam = tf.nn.relu(cam)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    cam = tf.image.resize(cam[..., None], image.shape[:2])[..., 0]
    return cam.numpy()


def save_explainability_examples(
    model: keras.Model,
    manifest: pd.DataFrame,
    cfg: Config,
    output_dir: Path,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    attention_model = build_attention_model(model)

    for class_name in CLASS_NAMES:
        subset = manifest[manifest["class_name"] == class_name].head(1)
        for _, row in subset.iterrows():
            image = load_roi(row, cfg)
            alpha1, alpha2 = attention_model.predict(image[None, ...], verbose=0)

            a1 = alpha1[0].mean(axis=0)
            a2 = alpha2[0].mean(axis=0)
            a1 = tf.image.resize(a1[..., None], image.shape[:2])[..., 0].numpy()
            a2 = tf.image.resize(a2[..., None], image.shape[:2])[..., 0].numpy()
            cam = gradcam(model, image)

            fig, axes = plt.subplots(1, 4, figsize=(14, 4))
            axes[0].imshow(image[..., 0], cmap="gray")
            axes[0].set_title("Input")
            axes[1].imshow(image[..., 0], cmap="gray")
            axes[1].imshow(a1, alpha=0.5)
            axes[1].set_title("A1")
            axes[2].imshow(image[..., 0], cmap="gray")
            axes[2].imshow(a2, alpha=0.5)
            axes[2].set_title("A2")
            axes[3].imshow(image[..., 0], cmap="gray")
            axes[3].imshow(cam, alpha=0.5)
            axes[3].set_title("Grad-CAM")
            for ax in axes:
                ax.axis("off")
            fig.tight_layout()
            safe = class_name.lower().replace(" ", "_")
            fig.savefig(output_dir / f"{safe}.png", dpi=200, bbox_inches="tight")
            plt.close(fig)


def latency(model: keras.Model, cfg: Config, warmup: int = 20, runs: int = 100) -> Dict:
    sample = tf.random.uniform([1, cfg.image_size, cfg.image_size, 3])
    fn = tf.function(lambda z: model(z, training=False))

    for _ in range(warmup):
        fn(sample)

    times = []
    for _ in range(runs):
        start = time.perf_counter()
        out = fn(sample)
        out.numpy()
        times.append((time.perf_counter() - start) * 1000.0)

    mean_ms = float(np.mean(times))
    return {
        "mean_ms": mean_ms,
        "median_ms": float(np.median(times)),
        "p95_ms": float(np.percentile(times, 95)),
        "fps_from_mean": float(1000.0 / mean_ms),
    }
