import argparse
from pathlib import Path

from swindsa.config import Config
from swindsa.data import build_manifest, split_manifest, SpineSequence
from swindsa.model import build_pretraining_model, compile_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train-csv", type=Path, required=True)
    p.add_argument("--train-images", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("outputs/pretrain"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--protocol", choices=["random_stratified", "study_safe"], default="random_stratified")
    args = p.parse_args()

    cfg = Config(epochs=args.epochs)
    args.output.mkdir(parents=True, exist_ok=True)

    full = build_manifest(args.train_csv, args.train_images, "train")
    train_df, val_df = split_manifest(
        full, cfg.validation_fraction, cfg.seed, args.protocol, cfg.target_per_class
    )

    train_seq = SpineSequence(train_df, cfg, training=True, shuffle=True)
    val_seq = SpineSequence(val_df, cfg, training=False, shuffle=False)

    model = build_pretraining_model(cfg)
    compile_model(model, cfg)

    model.fit(
        train_seq,
        validation_data=val_seq,
        epochs=cfg.epochs,
        callbacks=[
            __import__("tensorflow").keras.callbacks.ModelCheckpoint(
                args.output / "best_pretrain.keras",
                monitor="val_accuracy",
                mode="max",
                save_best_only=True,
            )
        ],
    )

    model.feature_backbone.save_weights(args.output / "backbone.weights.h5")


if __name__ == "__main__":
    main()
