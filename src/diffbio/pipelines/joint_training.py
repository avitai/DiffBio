"""Joint optimization of the single-cell preprocessing-to-annotation pipeline.

:func:`fit_jointly` unfreezes the whole :class:`JointPreprocessingPipeline` and
co-optimizes the preprocessing parameters (normalization pseudocount and depth,
the highly-variable-gene weights) together with the annotation probe against the
label loss -- the joint-optimization moat. The optimizer is built by substrax from
``JointTrainingConfig.optimizer`` and the classification loss is balanced against a gene-weight
sparsity penalty with an opifex ``GradNormBalancer`` (via the DiffBio loss-
balancing seam), so the two objectives are weighted by their training rates rather
than a hand-tuned coefficient.

The DiffBio ``LossBalancingMixin`` seam is a *stateless* combiner -- it builds a
fresh balancer per call and never updates its weights -- so it cannot express the
cross-step adaptive GradNorm this training loop needs. This function therefore
composes ``GradNormBalancer`` directly in the persistent training-loop pattern
(``update_weights`` across steps); it does not reinvent the balancer, only uses it
statefully. The step needs the per-loss gradients for the GradNorm norms anyway, so
the combined update gradient is formed as the weighted sum of those per-loss
gradients (gradients are linear), avoiding a redundant third backward pass.

The frozen mode from the pipeline itself is untouched: joint training is opt-in
through this function and leaves the pipeline's ``apply`` behavior unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax.typing import ArrayLike
from opifex.core.physics.gradnorm import GradNormBalancer, GradNormConfig
from substrax.optim import OptimizerConfig, create_optimizer

from diffbio.losses.singlecell_losses import gene_weight_sparsity_loss
from diffbio.pipelines.joint_preprocessing import JointPreprocessingPipeline
from calibrax.metrics.functional import softmax_cross_entropy
from datarax.core.element_batch import Element

_NUM_LOSSES = 2


def default_joint_optimizer() -> OptimizerConfig:
    """The joint optimizer: Adam at 1e-2 with a unit global-norm clip."""
    return OptimizerConfig(optimizer_type="adam", learning_rate=1.0e-2, gradient_clip_norm=1.0)


@dataclass(frozen=True, kw_only=True, slots=True)
class JointTrainingConfig:
    """Configuration for :func:`fit_jointly`.

    Attributes:
        n_steps: Number of full-batch joint-optimization steps.
        optimizer: The pipeline optimizer, a ``substrax.optim.OptimizerConfig`` (Adam at
            1e-2 with a unit global-norm clip by default); substrax refuses invalid values.
        gradnorm_alpha: GradNorm asymmetry parameter balancing the two losses.
        seed: Seed for the GradNorm balancer initialization.
    """

    n_steps: int = 200
    optimizer: OptimizerConfig = field(default_factory=default_joint_optimizer)
    gradnorm_alpha: float = 1.5
    seed: int = 0

    def __post_init__(self) -> None:
        """Validate the configuration, failing fast on a non-positive step count.

        Raises:
            ValueError: If ``n_steps`` is not positive.
        """
        if self.n_steps <= 0:
            raise ValueError(f"n_steps must be positive, got {self.n_steps}")


@dataclass(frozen=True, slots=True)
class JointTrainingResult:
    """Outcome of a :func:`fit_jointly` run.

    Attributes:
        loss_history: Classification loss after each step.
        final_loss_weights: Final GradNorm weights for (classification, sparsity).
    """

    loss_history: tuple[float, ...]
    final_loss_weights: tuple[float, ...]


def _classification_loss(
    pipeline: JointPreprocessingPipeline,
    counts: jnp.ndarray,
    labels: jnp.ndarray,
    n_classes: int,
) -> jnp.ndarray:
    """Cross-entropy of the pipeline's predicted logits against the labels."""
    output = pipeline.apply(Element({"counts": counts})).data
    return softmax_cross_entropy(output["logits"], labels)


def _global_norm(grads: nnx.State) -> jnp.ndarray:
    """Euclidean norm of all gradient leaves in a state tree."""
    return jnp.sqrt(sum(jnp.sum(leaf**2) for leaf in jax.tree.leaves(grads)))


def fit_jointly(
    pipeline: JointPreprocessingPipeline,
    counts: ArrayLike,
    labels: ArrayLike,
    *,
    config: JointTrainingConfig | None = None,
) -> JointTrainingResult:
    """Jointly optimize the preprocessing pipeline and probe against the label loss.

    Unfreezes every learnable parameter of ``pipeline`` (normalization pseudocount
    and depth, SoftHVG gene weights, probe head) and trains them as one
    differentiable graph. The classification loss is balanced against a gene-weight
    sparsity penalty by an opifex ``GradNormBalancer``, and updates are applied with
    the optimizer ``config.optimizer`` describes, built by substrax. The pipeline is
    trained in place.

    Args:
        pipeline: The pipeline to optimize (mutated in place).
        counts: Raw ``(n_cells, n_genes)`` count matrix.
        labels: ``(n_cells,)`` integer cell-type labels.
        config: Joint-training configuration; defaults are used when ``None``.

    Returns:
        A :class:`JointTrainingResult` with the per-step classification loss and the
        final GradNorm loss weights.
    """
    config = config or JointTrainingConfig()
    counts = jnp.asarray(counts)
    labels = jnp.asarray(labels)
    n_classes = int(pipeline.config.n_classes)

    optimizer = create_optimizer(pipeline, config.optimizer)
    balancer = GradNormBalancer(
        num_losses=_NUM_LOSSES,
        config=GradNormConfig(alpha=config.gradnorm_alpha),
        rngs=nnx.Rngs(config.seed),
    )

    def classification(model: JointPreprocessingPipeline) -> jnp.ndarray:
        return _classification_loss(model, counts, labels, n_classes)

    def sparsity(model: JointPreprocessingPipeline) -> jnp.ndarray:
        return gene_weight_sparsity_loss(model.soft_hvg.gene_weights[...])

    initial_losses = jnp.stack([classification(pipeline), sparsity(pipeline)])

    @nnx.jit
    def train_step(
        model: JointPreprocessingPipeline,
        opt: nnx.Optimizer,
        gradnorm: GradNormBalancer,
    ) -> jnp.ndarray:
        classification_loss, classification_grad = nnx.value_and_grad(classification)(model)
        sparsity_loss, sparsity_grad = nnx.value_and_grad(sparsity)(model)
        current = jnp.stack([classification_loss, sparsity_loss])
        grad_norms = jnp.stack([_global_norm(classification_grad), _global_norm(sparsity_grad)])
        gradnorm.update_weights(grad_norms, current, initial_losses)

        weights = gradnorm.weights
        combined_grad = jax.tree.map(
            lambda cls_g, sparse_g: weights[0] * cls_g + weights[1] * sparse_g,
            classification_grad,
            sparsity_grad,
        )
        opt.update(model, combined_grad)
        return classification_loss

    loss_history: list[float] = []
    for _ in range(config.n_steps):
        loss_history.append(float(train_step(pipeline, optimizer, balancer)))

    return JointTrainingResult(
        loss_history=tuple(loss_history),
        final_loss_weights=tuple(np.asarray(balancer.weights).tolist()),
    )
