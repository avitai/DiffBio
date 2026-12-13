"""Optimal transport layers for differentiable assignment and matching.

Delegates log-domain Sinkhorn-Knopp optimal transport and implicit
differentiation directly to :func:`calibrax.metrics.functional.sinkhorn_plan`.

Components:

- **SinkhornLayer**: Flax NNX module wrapper computing the entropy-regularized
  optimal transport plan between two discrete distributions given a cost matrix.
"""

from calibrax.metrics.functional import sinkhorn_plan
from flax import nnx
from jaxtyping import Array, Float

__all__ = [
    "SinkhornLayer",
]


class SinkhornLayer(nnx.Module):
    """Sinkhorn optimal transport layer backed by :func:`calibrax.metrics.functional.sinkhorn_plan`.

    Computes the entropy-regularised optimal transport plan between two
    discrete marginal distributions ``a`` and ``b`` given a cost matrix ``C``,
    with log-domain Sinkhorn-Knopp iterations and implicit differentiation
    (``O(n * m)`` backward memory independent of ``num_iters``).

    Args:
        epsilon: Entropy regularisation strength (larger = smoother plan).
        num_iters: Maximum number of Sinkhorn iterations.
        threshold: Optional mass-relative L1 marginal error stopping tolerance
            forwarded to :func:`calibrax.metrics.functional.sinkhorn_plan`.
        rngs: Optional Flax NNX random number generators (unused, kept for API consistency).
    """

    def __init__(
        self,
        epsilon: float,
        num_iters: int = 1000,
        *,
        relative_regularization: bool = False,
        threshold: float | None = None,
        rngs: nnx.Rngs | None = None,
    ) -> None:
        """Initialize the Sinkhorn layer.

        Args:
            epsilon: Regularisation strength.
            num_iters: Maximum number of Sinkhorn iterations.
            relative_regularization: If ``True``, scale ``epsilon`` by
                ``stop_gradient(std(cost))`` as in Waddington-OT / OTT-JAX.
            threshold: Optional mass-relative marginal error stopping tolerance.
            rngs: Optional random number generators (unused).
        """
        super().__init__()
        del rngs
        self.epsilon = nnx.static(epsilon)
        self.num_iters = nnx.static(num_iters)
        self.relative_regularization = nnx.static(relative_regularization)
        self.threshold = nnx.static(threshold)

    def __call__(
        self,
        cost: Float[Array, "n m"],
        a: Float[Array, " n"],
        b: Float[Array, " m"],
    ) -> Float[Array, "n m"]:
        """Compute the optimal transport plan.

        Args:
            cost: Cost matrix of shape ``(n, m)``.
            a: Source marginal distribution of shape ``(n,)``.
            b: Target marginal distribution of shape ``(m,)``.

        Returns:
            Transport plan of shape ``(n, m)`` satisfying
            ``P @ 1 = a`` and ``P^T @ 1 = b``.
        """
        return sinkhorn_plan(
            cost,
            a,
            b,
            regularization=self.epsilon,
            relative_regularization=self.relative_regularization,
            max_iter=self.num_iters,
            threshold=self.threshold,
        ).plan
