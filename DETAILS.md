# Implementation details

## Model configuration

| Item | Value |
|---|---:|
| Input | 112 × 112 × 3 |
| Patch size | 7 × 7 |
| Patch grid | 16 × 16 |
| Embedding dimension | 256 |
| Swin blocks | 2 |
| Window size | 2 × 2 |
| Self-attention heads | 8 |
| Shift size | 1 |
| MLP hidden dimension | 1024 |
| Dropout | 0.3 |
| Patch merge | 16×16×256 → 8×8×512 |
| Soft-attention stages | 2 |
| Soft-attention heads | 16 |
| Fusion vector | 512 + 512 + 512 = 1536 |
| Classifier | 1536 → 2048 → 1024 → 8 |
| Optimizer | SGD |
| Learning rate | 1e-4 |
| Momentum | 0.9 |
| Batch size | 16 |
| Epochs | 100 |

## Complexity

For the default configuration:

- Total parameters: **8,676,536**
- Trainable parameters: **8,670,392**
- Non-trainable parameters: **6,144**
- FP32 parameter storage: **33.10 MiB**
- Core multiply-accumulate operations: **528,687,104 MACs**
- Complexity: **0.528687 GMAC**
- Complexity using 1 MAC = 2 FLOPs: **1.057374 GFLOPs**

The analytical MAC calculation includes the patch projection, Q/K/V projections,
window attention matrix products, attention-value products, transformer MLPs,
patch merging, soft-attention convolutions/projections and dense classifier.
Element-wise activations, normalization, softmax, additions and indexing are not
included in the analytical MAC total. `verify_model.py` also attempts TensorFlow
graph FLOP profiling when supported by the installed TensorFlow version.

## Data layout

Expected annotation fields:

`image_id, study_id, lesion_type, xmin, ymin, xmax, ymax`

Expected DICOM files:

`<image_directory>/<image_id>.dicom`

## Entry points

- `verify_model.py` — model summary, parameter verification and complexity
- `train.py` — train the final model
- `pretrain.py` — optional feature-backbone pretraining
- `evaluate.py` — test metrics, plots, explainability and latency

Use `python <script>.py --help` for arguments.
