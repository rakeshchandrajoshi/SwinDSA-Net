from __future__ import annotations

from typing import Optional
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from .config import Config


@keras.utils.register_keras_serializable(package="SwinDSA")
class PatchEmbedding(layers.Layer):
    def __init__(self, image_size: int, patch_size: int, embed_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.grid_size = image_size // patch_size
        self.projection = layers.Conv2D(
            embed_dim,
            kernel_size=patch_size,
            strides=patch_size,
            padding="valid",
            use_bias=True,
            name="linear_patch_projection",
        )
        self.norm = layers.LayerNormalization(epsilon=1e-5, name="patch_norm")

    def build(self, input_shape):
        self.position_embedding = self.add_weight(
            name="position_embedding",
            shape=(1, self.grid_size, self.grid_size, self.embed_dim),
            initializer=keras.initializers.TruncatedNormal(stddev=0.02),
            trainable=True,
        )
        super().build(input_shape)

    def call(self, x):
        x = self.projection(x)
        x = x + self.position_embedding
        return self.norm(x)

    def get_config(self):
        return {
            **super().get_config(),
            "image_size": self.image_size,
            "patch_size": self.patch_size,
            "embed_dim": self.embed_dim,
        }


def window_partition(x: tf.Tensor, window_size: int) -> tf.Tensor:
    b = tf.shape(x)[0]
    h = tf.shape(x)[1]
    w = tf.shape(x)[2]
    c = tf.shape(x)[3]
    x = tf.reshape(
        x,
        [b, h // window_size, window_size, w // window_size, window_size, c],
    )
    x = tf.transpose(x, [0, 1, 3, 2, 4, 5])
    return tf.reshape(x, [-1, window_size * window_size, c])


def window_reverse(windows: tf.Tensor, window_size: int, height: int, width: int) -> tf.Tensor:
    c = tf.shape(windows)[-1]
    windows_per_image = (height // window_size) * (width // window_size)
    b = tf.shape(windows)[0] // windows_per_image
    x = tf.reshape(
        windows,
        [b, height // window_size, width // window_size, window_size, window_size, c],
    )
    x = tf.transpose(x, [0, 1, 3, 2, 4, 5])
    return tf.reshape(x, [b, height, width, c])


@keras.utils.register_keras_serializable(package="SwinDSA")
class WindowAttention(layers.Layer):
    def __init__(self, dim: int, num_heads: int, window_size: int, dropout: float, **kwargs):
        super().__init__(**kwargs)
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.dropout_rate = dropout
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = layers.Dense(3 * dim, use_bias=True, name="qkv")
        self.attn_dropout = layers.Dropout(dropout)
        self.proj = layers.Dense(dim, use_bias=True, name="output_projection")
        self.proj_dropout = layers.Dropout(dropout)

    def build(self, input_shape):
        ws = self.window_size
        table_size = (2 * ws - 1) * (2 * ws - 1)
        self.relative_position_bias_table = self.add_weight(
            name="relative_position_bias_table",
            shape=(table_size, self.num_heads),
            initializer=keras.initializers.TruncatedNormal(stddev=0.02),
            trainable=True,
        )

        coords = np.stack(np.meshgrid(np.arange(ws), np.arange(ws), indexing="ij"))
        coords_flat = coords.reshape(2, -1)
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]
        rel = np.transpose(rel, (1, 2, 0))
        rel[:, :, 0] += ws - 1
        rel[:, :, 1] += ws - 1
        rel[:, :, 0] *= 2 * ws - 1
        self.relative_position_index = tf.constant(rel.sum(-1).astype(np.int32))
        super().build(input_shape)

    def call(self, x, mask=None, training=None):
        bw = tf.shape(x)[0]
        n = tf.shape(x)[1]

        qkv = self.qkv(x)
        qkv = tf.reshape(qkv, [bw, n, 3, self.num_heads, self.head_dim])
        qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale
        attn = tf.matmul(q, k, transpose_b=True)

        bias = tf.gather(
            self.relative_position_bias_table,
            tf.reshape(self.relative_position_index, [-1]),
        )
        tokens = self.window_size * self.window_size
        bias = tf.reshape(bias, [tokens, tokens, self.num_heads])
        bias = tf.transpose(bias, [2, 0, 1])
        attn = attn + bias[None, ...]

        if mask is not None:
            nw = tf.shape(mask)[0]
            attn = tf.reshape(attn, [-1, nw, self.num_heads, n, n])
            attn = attn + mask[None, :, None, :, :]
            attn = tf.reshape(attn, [-1, self.num_heads, n, n])

        attn = tf.nn.softmax(attn, axis=-1)
        attn = self.attn_dropout(attn, training=training)

        out = tf.matmul(attn, v)
        out = tf.transpose(out, [0, 2, 1, 3])
        out = tf.reshape(out, [bw, n, self.dim])
        out = self.proj(out)
        return self.proj_dropout(out, training=training)

    def get_config(self):
        return {
            **super().get_config(),
            "dim": self.dim,
            "num_heads": self.num_heads,
            "window_size": self.window_size,
            "dropout": self.dropout_rate,
        }


@keras.utils.register_keras_serializable(package="SwinDSA")
class SwinBlock(layers.Layer):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int,
        shift_size: int,
        mlp_dim: int,
        dropout: float,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.dim = dim
        self.num_heads = num_heads
        self.window_size = window_size
        self.shift_size = shift_size
        self.mlp_dim = mlp_dim
        self.dropout_rate = dropout

        self.norm1 = layers.LayerNormalization(epsilon=1e-5, name="norm1")
        self.attn = WindowAttention(dim, num_heads, window_size, dropout, name="window_attention")
        self.residual_dropout = layers.Dropout(dropout)
        self.norm2 = layers.LayerNormalization(epsilon=1e-5, name="norm2")
        self.mlp = keras.Sequential(
            [
                layers.Dense(mlp_dim, activation=tf.nn.gelu, name="dense_expand"),
                layers.Dropout(dropout),
                layers.Dense(dim, name="dense_project"),
                layers.Dropout(dropout),
            ],
            name="mlp",
        )

    def _mask(self, height: int, width: int):
        if self.shift_size == 0:
            return None

        ws = self.window_size
        ss = self.shift_size
        mask = np.zeros((1, height, width, 1), dtype=np.float32)
        h_slices = (slice(0, -ws), slice(-ws, -ss), slice(-ss, None))
        w_slices = (slice(0, -ws), slice(-ws, -ss), slice(-ss, None))

        counter = 0
        for hs in h_slices:
            for wslice in w_slices:
                mask[:, hs, wslice, :] = counter
                counter += 1

        pieces = []
        for y in range(0, height, ws):
            for x in range(0, width, ws):
                pieces.append(mask[:, y:y + ws, x:x + ws, :])
        pieces = np.concatenate(pieces, axis=0).reshape(-1, ws * ws)

        attn_mask = pieces[:, None, :] - pieces[:, :, None]
        attn_mask = np.where(attn_mask != 0, -100.0, 0.0).astype(np.float32)
        return tf.constant(attn_mask)

    def call(self, x, training=None):
        height, width = x.shape[1], x.shape[2]
        if height is None or width is None:
            raise ValueError("Static spatial dimensions are required")

        shortcut = x
        x = self.norm1(x)

        if self.shift_size:
            x = tf.roll(x, shift=[-self.shift_size, -self.shift_size], axis=[1, 2])

        windows = window_partition(x, self.window_size)
        windows = self.attn(windows, mask=self._mask(height, width), training=training)
        x = window_reverse(windows, self.window_size, height, width)

        if self.shift_size:
            x = tf.roll(x, shift=[self.shift_size, self.shift_size], axis=[1, 2])

        x = shortcut + self.residual_dropout(x, training=training)
        x = x + self.mlp(self.norm2(x), training=training)
        return x

    def get_config(self):
        return {
            **super().get_config(),
            "dim": self.dim,
            "num_heads": self.num_heads,
            "window_size": self.window_size,
            "shift_size": self.shift_size,
            "mlp_dim": self.mlp_dim,
            "dropout": self.dropout_rate,
        }


@keras.utils.register_keras_serializable(package="SwinDSA")
class PatchMerging(layers.Layer):
    def __init__(self, out_dim: int, **kwargs):
        super().__init__(**kwargs)
        self.out_dim = out_dim
        self.norm = layers.LayerNormalization(epsilon=1e-5, name="merge_norm")
        self.reduction = layers.Dense(out_dim, use_bias=False, name="merge_projection")

    def call(self, x):
        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = tf.concat([x0, x1, x2, x3], axis=-1)
        x = self.norm(x)
        return self.reduction(x)

    def get_config(self):
        return {**super().get_config(), "out_dim": self.out_dim}


@keras.utils.register_keras_serializable(package="SwinDSA")
class SoftSpatialAttention(layers.Layer):
    def __init__(self, channels: int, num_heads: int, **kwargs):
        super().__init__(**kwargs)
        self.channels = channels
        self.num_heads = num_heads

        self.attention_logits = layers.Conv2D(
            num_heads,
            kernel_size=3,
            padding="same",
            use_bias=True,
            activation="relu",
            name="attention_conv",
        )
        self.channel_projection = layers.Conv2D(
            channels,
            kernel_size=1,
            padding="same",
            use_bias=True,
            name="channel_projection",
        )

    def call(self, x):
        logits = self.attention_logits(x)
        shape = tf.shape(logits)
        b, h, w = shape[0], shape[1], shape[2]

        alpha = tf.reshape(logits, [b, h * w, self.num_heads])
        alpha = tf.transpose(alpha, [0, 2, 1])
        alpha = tf.nn.softmax(alpha, axis=-1)
        alpha_maps = tf.reshape(alpha, [b, self.num_heads, h, w])

        gate = tf.reduce_sum(alpha_maps, axis=1)[..., None]
        attended = x * gate
        fused = tf.concat([attended, x], axis=-1)
        refined = self.channel_projection(fused)
        return refined, alpha_maps

    def get_config(self):
        return {
            **super().get_config(),
            "channels": self.channels,
            "num_heads": self.num_heads,
        }


def build_backbone(cfg: Config) -> keras.Model:
    inputs = keras.Input((cfg.image_size, cfg.image_size, 3), name="input_image")
    x = PatchEmbedding(cfg.image_size, cfg.patch_size, cfg.embed_dim, name="patch_embedding")(inputs)

    x = SwinBlock(
        cfg.embed_dim, cfg.num_heads, cfg.window_size, 0,
        cfg.mlp_dim, cfg.dropout, name="swin_block_1_wmsa"
    )(x)

    x = SwinBlock(
        cfg.embed_dim, cfg.num_heads, cfg.window_size, cfg.shift_size,
        cfg.mlp_dim, cfg.dropout, name="swin_block_2_swmsa"
    )(x)

    x = PatchMerging(cfg.merged_dim, name="patch_merging")(x)
    return keras.Model(inputs, x, name="swin_feature_backbone")


def build_pretraining_model(cfg: Config) -> keras.Model:
    backbone = build_backbone(cfg)
    x = layers.GlobalAveragePooling2D(name="pretrain_gap")(backbone.output)
    x = layers.Dense(1024, activation="relu", name="pretrain_dense_1024")(x)
    x = layers.Dropout(cfg.dropout)(x)
    x = layers.Dense(256, activation="relu", name="pretrain_dense_256")(x)
    x = layers.Dropout(cfg.dropout)(x)
    output = layers.Dense(cfg.num_classes, activation="softmax", name="pretrain_classifier")(x)
    model = keras.Model(backbone.input, output, name="Swin_Backbone_Pretraining")
    model.feature_backbone = backbone
    return model


def build_swindsa_net(cfg: Config, backbone_weights: Optional[str] = None) -> keras.Model:
    backbone = build_backbone(cfg)
    if backbone_weights:
        backbone.load_weights(backbone_weights)

    f_swin = backbone.output
    a1, _ = SoftSpatialAttention(
        cfg.merged_dim, cfg.soft_attention_heads, name="soft_attention_1"
    )(f_swin)
    a2, _ = SoftSpatialAttention(
        cfg.merged_dim, cfg.soft_attention_heads, name="soft_attention_2"
    )(a1)

    v_swin = layers.GlobalAveragePooling2D(name="gap_swin")(f_swin)
    v_a1 = layers.GlobalAveragePooling2D(name="gap_attention_1")(a1)
    v_a2 = layers.GlobalAveragePooling2D(name="gap_attention_2")(a2)

    x = layers.Concatenate(name="feature_fusion")([v_swin, v_a1, v_a2])
    x = layers.LayerNormalization(epsilon=1e-5, name="fusion_norm")(x)
    x = layers.Dense(2048, activation="relu", name="dense_2048")(x)
    x = layers.BatchNormalization(name="batch_norm_2048")(x)
    x = layers.Dense(1024, activation="relu", name="dense_1024")(x)
    x = layers.BatchNormalization(name="batch_norm_1024")(x)
    output = layers.Dense(cfg.num_classes, activation="softmax", name="classifier")(x)

    return keras.Model(backbone.input, output, name="SwinDSA_Net")


def build_attention_model(model: keras.Model) -> keras.Model:
    a1_layer = model.get_layer("soft_attention_1")
    a2_layer = model.get_layer("soft_attention_2")
    return keras.Model(model.input, [a1_layer.output[1], a2_layer.output[1]], name="attention_maps")


def compile_model(model: keras.Model, cfg: Config):
    model.compile(
        optimizer=keras.optimizers.SGD(
            learning_rate=cfg.learning_rate,
            momentum=cfg.momentum,
        ),
        loss="categorical_crossentropy",
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy")],
    )
