"""Checks a case is known to fail, each with its defect, run as strict expected failures.

A check listed here must fail with a ``ConformanceError``, not crash, and the change that repairs
the defect deletes its entries.
"""

_DATARAX_STATISTICS = (
    "datarax 0.1.17 OperatorModule keeps nnx.Variable(None) as _statistics "
    "(datarax/core/operator.py:236); datarax main e0d7414 builds it at its real shape at "
    "construction, unreleased: delete at the datarax re-pin"
)

KNOWN_FAILURES: dict[tuple[str, str], str] = {
    (
        "diffbio.operators.assembly.gnn_assembly.GNNAssemblyNavigator",
        "state_holds_arrays",
    ): _DATARAX_STATISTICS,
    (
        "diffbio.operators.singlecell.communication.DifferentiableCellCommunication",
        "state_holds_arrays",
    ): _DATARAX_STATISTICS,
    (
        "diffbio.operators.drug_discovery.attentive_fp.AttentiveFP",
        "state_holds_arrays",
    ): _DATARAX_STATISTICS,
    (
        "diffbio.operators.mapping.neural_mapper.NeuralReadMapper",
        "state_holds_arrays",
    ): _DATARAX_STATISTICS,
    (
        "diffbio.operators.variant.cnn_classifier.CNNVariantClassifier",
        "state_holds_arrays",
    ): _DATARAX_STATISTICS,
}
