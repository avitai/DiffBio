"""Checks a case is known to fail, each with its defect, run as strict expected failures.

A check listed here must fail with a ``ConformanceError``, not crash, and the change that repairs
the defect deletes its entries.
"""

KNOWN_FAILURES: dict[tuple[str, str], str] = {
    (
        "diffbio.operators.variant.cnn_classifier.CNNVariantClassifier",
        "state_holds_arrays",
    ): (
        "avitai-artifex 0.1.19 artifex.generative_models.core.base.CNN stores Python config "
        "values (dropout_rate, groups, hidden_dims, use_batch_norm, use_depthwise_separable, "
        "use_transpose) in nnx.Variable/nnx.Cache"
    ),
}
