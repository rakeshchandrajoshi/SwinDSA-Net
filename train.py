import argparse
import json
from dataclasses import asdict
from pathlib import Path

import tensorflow as tf

from swindsa.config import Config
from swindsa.data import build_manifest, split_manifest, SpineSequence, manifest_summary
from swindsa.model import build_swindsa_net, compile_model
from swindsa.complexity import verify_complexity


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-csv", type=Path, required=True)
    p.add_argument("--train-images", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("outputs/train"))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--protocol", choices=["random_stratified", "study_safe"], default="random_stratified")
    p.add_argument("--backbone-weights", type=str, default=None)
    args = p.parse_args()

    cfg = Config(epochs=args.epochs, batch_size=args.batch_size)
    tf.keras.utils.set_random_seed(cfg.seed)
    args.output.mkdir(parents=True, exist_ok=True)

    full = build_manifest(args.train_csv, args.train_images, "train")
    train_df, val_df = split_manifest(
        full, cfg.validation_fraction, cfg.seed, args.protocol, cfg.target_per_class
    )
    train_df.to_csv(args.output / "train_manifest.csv", index=False)
    val_df.to_csv(args.output / "validation_manifest.csv", index=False)

    (args.output / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    (args.output / "dataset_summary.json").write_text(
        json.dumps(
            {"train": manifest_summary(train_df), "validation": manifest_summary(val_df)},
            indent=2,
        )
    )

    train_seq = SpineSequence(train_df, cfg, training=True, shuffle=True)
    val_seq = SpineSequence(val_df, cfg, training=False, shuffle=False)

    model = build_swindsa_net(cfg, backbone_weights=args.backbone_weights)
    compile_model(model, cfg)

    complexity = verify_complexity(model, cfg)
    (args.output / "complexity.json").write_text(json.dumps(complexity, indent=2))

    with open(args.output / "model_summary.txt", "w", encoding="utf-8") as f:
        model.summary(print_fn=lambda line: f.write(line + "\n"), expand_nested=True)

    model.fit(
        train_seq,
        validation_data=val_seq,
        epochs=cfg.epochs,
        callbacks=[
            tf.keras.callbacks.ModelCheckpoint(
                args.output / "best_model.keras",
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
                verbose=1,
            ),
            tf.keras.callbacks.CSVLogger(args.output / "training_history.csv"),
            tf.keras.callbacks.TerminateOnNaN(),
        ],
    )


if __name__ == "__main__":
    main()
