from dataclasses import dataclass

@dataclass
class Config:
    image_size: int = 112
    patch_size: int = 7
    embed_dim: int = 256
    num_heads: int = 8
    window_size: int = 2
    shift_size: int = 1
    mlp_dim: int = 1024
    dropout: float = 0.30

    merged_dim: int = 512
    soft_attention_heads: int = 16
    num_classes: int = 8

    batch_size: int = 16
    epochs: int = 100
    learning_rate: float = 1e-4
    momentum: float = 0.9
    validation_fraction: float = 0.20
    target_per_class: int = 1000
    rotation_degrees: float = 15.0
    contrast_factor: float = 0.20
    seed: int = 42

    no_finding_policy: str = "full_image"
