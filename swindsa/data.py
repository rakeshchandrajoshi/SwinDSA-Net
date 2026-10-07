from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import pydicom
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from tensorflow import keras
from tensorflow.keras import layers

from .config import Config

CLASS_NAMES = [
    "No Finding",
    "Disc space narrowing",
    "Surgical implant",
    "Other Lesions",
    "Vertebral collapse",
    "Spondylolisthesis",
    "Foraminal stenosis",
    "Osteophytes",
]
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}

RARE_TO_OTHER = {
    "ankylosis",
    "enthesophytes",
    "fracture",
    "sclerotic lesion",
    "subchondral sclerosis",
    "foreign body",
    "other lesion",
    "other lesions",
}


def normalize_lesion_name(value: str) -> str:
    text = " ".join(str(value).strip().replace("_", " ").split())
    low = text.lower()

    mapping = {
        "no finding": "No Finding",
        "no findings": "No Finding",
        "normal": "No Finding",
        "disc space narrowing": "Disc space narrowing",
        "surgical implant": "Surgical implant",
        "vertebral collapse": "Vertebral collapse",
        "spondylolysthesis": "Spondylolisthesis",
        "spondylolisthesis": "Spondylolisthesis",
        "foraminal stenosis": "Foraminal stenosis",
        "osteophytes": "Osteophytes",
    }
    if low in mapping:
        return mapping[low]
    if low in RARE_TO_OTHER:
        return "Other Lesions"
    return "Other Lesions"


def _resolve_columns(df: pd.DataFrame) -> pd.DataFrame:
    aliases = {
        "image_id": ["image_id", "imageid"],
        "study_id": ["study_id", "studyid"],
        "lesion_type": ["lesion_type", "class_name", "label"],
        "xmin": ["xmin", "x_min"],
        "ymin": ["ymin", "y_min"],
        "xmax": ["xmax", "x_max"],
        "ymax": ["ymax", "y_max"],
    }
    rename = {}
    for canonical, options in aliases.items():
        if canonical in df.columns:
            continue
        for item in options:
            if item in df.columns:
                rename[item] = canonical
                break
    out = df.rename(columns=rename)

    required = set(aliases)
    missing = required.difference(out.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return out


def _resolve_image_path(image_dir: Path, image_id: str) -> Path:
    candidates = [
        image_dir / f"{image_id}.dicom",
        image_dir / f"{image_id}.dcm",
        image_dir / str(image_id),
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"Image not found for image_id={image_id} under {image_dir}")


def build_manifest(csv_path: Path, image_dir: Path, split_name: str) -> pd.DataFrame:
    df = _resolve_columns(pd.read_csv(csv_path))
    df = df.copy()
    df["class_name"] = df["lesion_type"].map(normalize_lesion_name)
    df["class_id"] = df["class_name"].map(CLASS_TO_INDEX).astype(int)
    df["split"] = split_name
    df["image_path"] = [
        str(_resolve_image_path(image_dir, str(x))) for x in df["image_id"].astype(str)
    ]
    return df.reset_index(drop=True)


def balance_manifest(df: pd.DataFrame, target_per_class: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    parts = []
    for class_name in CLASS_NAMES:
        part = df[df["class_name"] == class_name]
        if part.empty:
            raise ValueError(f"No samples found for class: {class_name}")

        replace = len(part) < target_per_class
        selected = rng.choice(
            part.index.to_numpy(),
            size=target_per_class,
            replace=replace,
        )
        parts.append(df.loc[selected].copy())

    out = pd.concat(parts, ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def split_manifest(
    train_manifest: pd.DataFrame,
    validation_fraction: float,
    seed: int,
    protocol: str,
    target_per_class: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if protocol == "random_stratified":
        balanced = balance_manifest(train_manifest, target_per_class, seed)
        train_df, val_df = train_test_split(
            balanced,
            test_size=validation_fraction,
            random_state=seed,
            stratify=balanced["class_id"],
            shuffle=True,
        )
        return train_df.reset_index(drop=True), val_df.reset_index(drop=True)

    if protocol == "study_safe":
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=validation_fraction,
            random_state=seed,
        )
        train_idx, val_idx = next(
            splitter.split(train_manifest, groups=train_manifest["study_id"].astype(str))
        )
        train_raw = train_manifest.iloc[train_idx].copy()
        val_df = train_manifest.iloc[val_idx].copy()

        overlap = set(train_raw["study_id"].astype(str)) & set(val_df["study_id"].astype(str))
        if overlap:
            raise RuntimeError("Study overlap detected between training and validation")

        train_df = balance_manifest(train_raw, target_per_class, seed)
        return train_df.reset_index(drop=True), val_df.reset_index(drop=True)

    raise ValueError("protocol must be 'random_stratified' or 'study_safe'")


def read_dicom_normalized(path: str) -> np.ndarray:
    ds = pydicom.dcmread(path)
    image = ds.pixel_array.astype(np.float32)

    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    image = image * slope + intercept

    if str(getattr(ds, "PhotometricInterpretation", "")).upper() == "MONOCHROME1":
        image = image.max() - image

    lo, hi = np.percentile(image, [0.5, 99.5])
    if hi <= lo:
        lo, hi = float(image.min()), float(image.max())
    image = np.clip(image, lo, hi)
    image = (image - lo) / max(hi - lo, 1e-8)
    return image.astype(np.float32)


def crop_roi(image: np.ndarray, row: pd.Series, no_finding_policy: str) -> np.ndarray:
    h, w = image.shape[:2]
    coords = [row["xmin"], row["ymin"], row["xmax"], row["ymax"]]
    valid_box = all(pd.notna(v) for v in coords)

    if row["class_name"] == "No Finding" and not valid_box:
        if no_finding_policy == "full_image":
            return image
        if no_finding_policy == "center_square":
            side = min(h, w)
            y0 = (h - side) // 2
            x0 = (w - side) // 2
            return image[y0:y0 + side, x0:x0 + side]
        raise ValueError(f"Unsupported no_finding_policy: {no_finding_policy}")

    if not valid_box:
        raise ValueError(f"Missing bounding box for abnormal image_id={row['image_id']}")

    xmin, ymin, xmax, ymax = map(float, coords)
    x0 = max(0, min(w - 1, int(math.floor(xmin))))
    y0 = max(0, min(h - 1, int(math.floor(ymin))))
    x1 = max(x0 + 1, min(w, int(math.ceil(xmax))))
    y1 = max(y0 + 1, min(h, int(math.ceil(ymax))))
    return image[y0:y1, x0:x1]


def load_roi(row: pd.Series, cfg: Config) -> np.ndarray:
    image = read_dicom_normalized(str(row["image_path"]))
    crop = crop_roi(image, row, cfg.no_finding_policy)
    crop = tf.image.resize(crop[..., None], (cfg.image_size, cfg.image_size), method="bilinear")
    crop = tf.repeat(crop, repeats=3, axis=-1)
    return tf.clip_by_value(tf.cast(crop, tf.float32), 0.0, 1.0).numpy()


class SpineSequence(keras.utils.Sequence):
    def __init__(self, manifest: pd.DataFrame, cfg: Config, training: bool, shuffle: bool, **kwargs):
        super().__init__(**kwargs)
        self.manifest = manifest.reset_index(drop=True)
        self.cfg = cfg
        self.training = training
        self.shuffle = shuffle
        self.indices = np.arange(len(self.manifest))
        self.epoch_index = 0
        self.augmenter = keras.Sequential(
            [
                layers.RandomRotation(cfg.rotation_degrees / 360.0, fill_mode="reflect"),
                layers.RandomContrast(cfg.contrast_factor),
            ],
            name="training_augmentation",
        )
        self.on_epoch_end()

    def __len__(self):
        return math.ceil(len(self.indices) / self.cfg.batch_size)

    def __getitem__(self, batch_index):
        start = batch_index * self.cfg.batch_size
        stop = min(start + self.cfg.batch_size, len(self.indices))
        ids = self.indices[start:stop]

        x = np.stack([load_roi(self.manifest.iloc[i], self.cfg) for i in ids], axis=0)
        y_id = self.manifest.iloc[ids]["class_id"].to_numpy(dtype=np.int32)
        y = tf.one_hot(y_id, depth=self.cfg.num_classes, dtype=tf.float32)

        x = tf.convert_to_tensor(x, dtype=tf.float32)
        if self.training:
            x = self.augmenter(x, training=True)
        return x, y

    def on_epoch_end(self):
        if self.shuffle:
            np.random.default_rng(self.cfg.seed + self.epoch_index).shuffle(self.indices)
        self.epoch_index += 1


def manifest_summary(df: pd.DataFrame) -> Dict:
    return {
        "rows": int(len(df)),
        "studies": int(df["study_id"].nunique()),
        "classes": {
            name: int((df["class_name"] == name).sum()) for name in CLASS_NAMES
        },
    }
