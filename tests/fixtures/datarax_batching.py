"""The regression check for datarax's own batching path, which the conformance checks do not run.

datarax batches an operator by mapping a closure over the module with a plain ``jax.vmap`` or
``jax.lax.scan`` (``datarax.core.operator.OperatorModule.apply_batch``) and hands each record its
own key. An operator that held an RNG stream of its own raised ``TraceContextError: Cannot mutate
RngCount from a different trace level`` there, under either strategy (avitai/DiffBio#53). The
module-level properties (dropout follows the key, eval ignores it, the transforms agree) are
``substrax.testing.nnx_conformance``'s, run in ``tests/nnx_conformance``.
"""

from collections.abc import Callable, Mapping
from typing import Any

import jax
import jax.numpy as jnp
from datarax.core.element_batch import Batch
from flax import nnx


def assert_batched_training_differentiates(
    build: Callable[[str], nnx.Module], batch_data: Mapping[str, Any], output: str
) -> None:
    """Assert a batch trains under ``nnx.value_and_grad`` with both datarax batch strategies.

    Args:
        build: Builds the operator for a ``batch_strategy`` ("vmap" or "scan").
        batch_data: A batch's data, every leaf with a leading batch axis.
        output: The output field the loss reads.
    """
    for strategy in ("vmap", "scan"):
        op = build(strategy)

        def loss(module: nnx.Module) -> jax.Array:
            batch = Batch.from_parts(data=dict(batch_data), states={})
            return jnp.sum(module(batch).get_data()[output] ** 2)

        value, _ = nnx.value_and_grad(loss)(op)
        assert bool(jnp.isfinite(value)), strategy
