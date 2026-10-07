import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from swindsa.config import Config
from swindsa.data import build_manifest, SpineSequence
from swindsa.evaluation import (
    predict,
    metrics,
    study_cluster_bootstrap,
    save_classification_outputs,
    save_explainability_examples,
    latency,
)
from swindsa.complexity import verify_complexity


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--test-csv", type=Path, required=True)
    p.add_argument("--test-images", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("outputs/evaluation"))
    p.add_argument("--bootstrap", type=int, default=1000)
    args = p.parse_args()

    cfg = Config()
    args.output.mkdir(parents=True, exist_ok=True)

    model = tf.keras.models.load_model(args.model)
    test_df = build_manifest(args.test_csv, args.test_images, "test")
    test_seq = SpineSequence(test_df, cfg, training=False, shuffle=False)

    y_true, probabilities = predict(model, test_seq)
    result = metrics(y_true, probabilities)
    ci = study_cluster_bootstrap(
        y_true,
        probabilities,
        test_df["study_id"].astype(str).to_numpy(),
        n_bootstrap=args.bootstrap,
        seed=cfg.seed,
    )
    complexity = verify_complexity(model, cfg)
    speed = latency(model, cfg)

    np.save(args.output / "test_probabilities.npy", probabilities)
    np.save(args.output / "test_true_labels.npy", y_true)
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2))
    (args.output / "bootstrap_ci.json").write_text(json.dumps(ci, indent=2))
    (args.output / "complexity.json").write_text(json.dumps(complexity, indent=2))
    (args.output / "latency.json").write_text(json.dumps(speed, indent=2))

    save_classification_outputs(y_true, probabilities, args.output)
    save_explainability_examples(model, test_df, cfg, args.output / "explainability")


if __name__ == "__main__":
    main()
