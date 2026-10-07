# Example commands

## Verify
python verify_model.py

## Train
python train.py \
  --train-csv /path/to/train.csv \
  --train-images /path/to/train_images \
  --output-dir outputs/run1 \
  --protocol study_safe

## Evaluate
python evaluate.py \
  --test-csv /path/to/test.csv \
  --test-images /path/to/test_images \
  --model outputs/run1/best_model.keras \
  --output-dir outputs/run1/test
