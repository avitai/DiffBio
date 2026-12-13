"""Shared classification helpers for benchmark suites."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from calibrax.metrics.functional.classification import accuracy, f1_score
from flax import nnx

from diffbio.operators.foundation_models import LinearEmbeddingProbe
from datarax.core.element_batch import Element


def stratified_label_split(
    labels: np.ndarray,
    *,
    train_fraction: float,
    seed: int,
    minimum_count_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a deterministic stratified train/test split."""
    if labels.ndim != 1:
        raise ValueError("Classification labels must be a rank-1 array.")
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be strictly between 0 and 1.")

    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    test_indices: list[int] = []

    for label in np.unique(labels):
        label_indices = np.flatnonzero(labels == label)
        if label_indices.size < 2:
            raise ValueError(
                f"Each class must contain at least two {minimum_count_name} for "
                f"stratified splitting; label {label} has {label_indices.size}."
            )

        shuffled = np.array(label_indices, copy=True)
        rng.shuffle(shuffled)
        n_train = int(np.floor(shuffled.size * train_fraction))
        n_train = min(shuffled.size - 1, max(1, n_train))

        train_indices.extend(int(index) for index in shuffled[:n_train])
        test_indices.extend(int(index) for index in shuffled[n_train:])

    train = np.asarray(sorted(train_indices), dtype=np.int32)
    test = np.asarray(sorted(test_indices), dtype=np.int32)
    return train, test


def compute_multiclass_classification_metrics(
    true_labels: np.ndarray,
    predicted_labels: np.ndarray,
) -> dict[str, float]:
    """Accuracy and macro-F1 through calibrax.

    Macro-F1 is the mean of the per-class F1 over every class either array names, as
    scikit-learn defines it with ``labels`` set to that union; a class predicted but absent
    from the truth counts with an F1 of 0.

    Raises:
        ValueError: If the two label arrays differ in shape.
    """
    if true_labels.shape != predicted_labels.shape:
        raise ValueError("True and predicted label arrays must have identical shapes.")
    num_classes = int(max(np.max(true_labels), np.max(predicted_labels))) + 1
    truth, predicted = jnp.asarray(true_labels), jnp.asarray(predicted_labels)
    return {
        "accuracy": float(accuracy(predicted, truth)),
        "macro_f1": float(f1_score(predicted, truth, average="macro", num_classes=num_classes)),
    }


def create_embedding_probe_train_step() -> Any:
    """Create a JIT-compiled training step for the shared embedding probe."""

    @nnx.jit
    def train_step(
        probe: LinearEmbeddingProbe,
        opt: nnx.Optimizer,
        embeddings: jax.Array,
        labels: jax.Array,
    ) -> jax.Array:
        def loss_fn(model_inner: LinearEmbeddingProbe) -> jax.Array:
            result = model_inner.apply(Element({"embeddings": embeddings})).data
            log_probs = jax.nn.log_softmax(result["logits"], axis=-1)
            return -jnp.mean(log_probs[jnp.arange(labels.shape[0]), labels])

        loss, grads = nnx.value_and_grad(loss_fn, argnums=nnx.DiffState(0, nnx.Param))(probe)
        opt.update(probe, grads)
        return loss

    return train_step
