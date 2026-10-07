from __future__ import annotations

import json
from typing import Dict
import numpy as np
import tensorflow as tf

from .config import Config


EXPECTED_TOTAL_PARAMS = 8_676_536
EXPECTED_TRAINABLE_PARAMS = 8_670_392
EXPECTED_NONTRAINABLE_PARAMS = 6_144

EXPECTED_MACS = 528_687_104
EXPECTED_GMACS = EXPECTED_MACS / 1e9
EXPECTED_GFLOPS_2_PER_MAC = 2 * EXPECTED_MACS / 1e9


def analytical_parameter_breakdown(cfg: Config) -> Dict[str, int]:
    grid = cfg.image_size // cfg.patch_size

    patch_embedding = (
        cfg.patch_size * cfg.patch_size * 3 * cfg.embed_dim
        + cfg.embed_dim
        + grid * grid * cfg.embed_dim
        + 2 * cfg.embed_dim
    )

    rel_bias = (2 * cfg.window_size - 1) ** 2 * cfg.num_heads
    attention = (
        cfg.embed_dim * (3 * cfg.embed_dim)
        + 3 * cfg.embed_dim
        + cfg.embed_dim * cfg.embed_dim
        + cfg.embed_dim
        + rel_bias
    )
    mlp = (
        cfg.embed_dim * cfg.mlp_dim
        + cfg.mlp_dim
        + cfg.mlp_dim * cfg.embed_dim
        + cfg.embed_dim
    )
    swin_block = 2 * cfg.embed_dim + attention + 2 * cfg.embed_dim + mlp

    merge_input_dim = 4 * cfg.embed_dim
    patch_merging = 2 * merge_input_dim + merge_input_dim * cfg.merged_dim

    soft_attention = (
        3 * 3 * cfg.merged_dim * cfg.soft_attention_heads
        + cfg.soft_attention_heads
        + (2 * cfg.merged_dim) * cfg.merged_dim
        + cfg.merged_dim
    )

    fusion_dim = 3 * cfg.merged_dim
    fusion_norm = 2 * fusion_dim
    dense_2048 = fusion_dim * 2048 + 2048
    bn_2048 = 4 * 2048
    dense_1024 = 2048 * 1024 + 1024
    bn_1024 = 4 * 1024
    classifier = 1024 * cfg.num_classes + cfg.num_classes

    return {
        "patch_embedding": patch_embedding,
        "swin_block_1": swin_block,
        "swin_block_2": swin_block,
        "patch_merging": patch_merging,
        "soft_attention_1": soft_attention,
        "soft_attention_2": soft_attention,
        "fusion_layer_norm": fusion_norm,
        "dense_2048": dense_2048,
        "batch_norm_2048": bn_2048,
        "dense_1024": dense_1024,
        "batch_norm_1024": bn_1024,
        "classifier": classifier,
    }


def analytical_mac_breakdown(cfg: Config) -> Dict[str, int]:
    grid = cfg.image_size // cfg.patch_size
    n_tokens = grid * grid
    ws_tokens = cfg.window_size * cfg.window_size
    n_windows = n_tokens // ws_tokens
    head_dim = cfg.embed_dim // cfg.num_heads
    merged_grid = grid // 2
    merged_tokens = merged_grid * merged_grid

    patch_embedding = (
        grid * grid * cfg.embed_dim * cfg.patch_size * cfg.patch_size * 3
    )

    qkv = n_tokens * cfg.embed_dim * (3 * cfg.embed_dim)
    proj = n_tokens * cfg.embed_dim * cfg.embed_dim
    qk = n_windows * cfg.num_heads * ws_tokens * ws_tokens * head_dim
    av = qk
    mlp = (
        n_tokens * cfg.embed_dim * cfg.mlp_dim
        + n_tokens * cfg.mlp_dim * cfg.embed_dim
    )
    swin_block = qkv + proj + qk + av + mlp

    patch_merging = merged_tokens * (4 * cfg.embed_dim) * cfg.merged_dim

    soft_attention = (
        merged_tokens * cfg.soft_attention_heads * 3 * 3 * cfg.merged_dim
        + merged_tokens * (2 * cfg.merged_dim) * cfg.merged_dim
    )

    dense_head = (
        (3 * cfg.merged_dim) * 2048
        + 2048 * 1024
        + 1024 * cfg.num_classes
    )

    return {
        "patch_embedding": patch_embedding,
        "swin_block_1": swin_block,
        "swin_block_2": swin_block,
        "patch_merging": patch_merging,
        "soft_attention_1": soft_attention,
        "soft_attention_2": soft_attention,
        "dense_head": dense_head,
    }


def parameter_counts_from_model(model) -> Dict[str, int]:
    trainable = int(sum(np.prod(v.shape) for v in model.trainable_weights))
    nontrainable = int(sum(np.prod(v.shape) for v in model.non_trainable_weights))
    return {
        "total": int(model.count_params()),
        "trainable": trainable,
        "non_trainable": nontrainable,
    }


def tensorflow_graph_flops(model, cfg: Config):
    from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

    @tf.function(
        input_signature=[
            tf.TensorSpec([1, cfg.image_size, cfg.image_size, 3], tf.float32)
        ]
    )
    def forward(x):
        return model(x, training=False)

    concrete = forward.get_concrete_function()
    frozen = convert_variables_to_constants_v2(concrete)

    with tf.Graph().as_default() as graph:
        tf.graph_util.import_graph_def(frozen.graph.as_graph_def(), name="")
        options = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
        profile = tf.compat.v1.profiler.profile(graph=graph, options=options)

    return int(profile.total_float_ops) if profile is not None else None


def verify_complexity(model, cfg: Config) -> Dict:
    p_breakdown = analytical_parameter_breakdown(cfg)
    m_breakdown = analytical_mac_breakdown(cfg)

    analytical_params = sum(p_breakdown.values())
    analytical_macs = sum(m_breakdown.values())
    model_counts = parameter_counts_from_model(model)

    if analytical_params != EXPECTED_TOTAL_PARAMS:
        raise AssertionError(
            f"Analytical parameter count changed: {analytical_params:,}"
        )
    if analytical_macs != EXPECTED_MACS:
        raise AssertionError(
            f"Analytical MAC count changed: {analytical_macs:,}"
        )
    if model_counts["total"] != analytical_params:
        raise AssertionError(
            f"Keras count {model_counts['total']:,} != analytical count {analytical_params:,}"
        )

    try:
        graph_flops = tensorflow_graph_flops(model, cfg)
    except Exception:
        graph_flops = None

    return {
        "parameters": model_counts,
        "parameter_breakdown": p_breakdown,
        "mac_breakdown": m_breakdown,
        "macs": analytical_macs,
        "gmacs": analytical_macs / 1e9,
        "gflops_2_flops_per_mac": 2 * analytical_macs / 1e9,
        "fp32_weight_size_mib": model_counts["total"] * 4 / (1024 ** 2),
        "tensorflow_graph_flops_batch1": graph_flops,
        "tensorflow_graph_gflops_batch1": (
            graph_flops / 1e9 if graph_flops is not None else None
        ),
    }
