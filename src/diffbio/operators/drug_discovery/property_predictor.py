"""Molecular property prediction operator.

This module implements a ChemProp-style molecular property predictor
using message passing neural networks.
"""

import logging
from dataclasses import dataclass
from typing import Any, Literal

import jax
from artifex.generative_models.core.base import MLP
from datarax.core.config import OperatorConfig
from datarax.core.operator import OperatorModule, require_key
from flax import nnx

from diffbio.configs import require_stochastic_for_dropout
from diffbio.operators.drug_discovery._graph_utils import (
    build_optional_dropout,
    graph_readout,
    initialize_graph_encoder_from_config,
)
from diffbio.operators.drug_discovery.primitives import DEFAULT_ATOM_FEATURES, DEFAULT_BOND_FEATURES
from diffbio.utils.nn_utils import ARTIFEX_RELU_MLP_KWARGS


logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class MolecularPropertyConfig(OperatorConfig):
    """Configuration for molecular property predictor.

    Attributes:
        hidden_dim: Hidden dimension for message passing layers.
        num_message_passing_steps: Number of message passing iterations.
        num_output_tasks: Number of prediction tasks (multi-task learning).
        dropout_rate: Readout and feed-forward dropout rate; 0 (off) by default. A positive
            rate needs ``stochastic=True`` and a ``stream_name``, and each record's dropout is
            drawn from that record's key.
        in_features: Number of input node features (default: `DEFAULT_ATOM_FEATURES`, the
            graph builder's width).
        num_edge_features: Number of edge/bond features (default: `DEFAULT_BOND_FEATURES`).
        aggregation: Graph readout pooling. `"mean"` for a property that does not depend on the
            number of atoms, `"sum"` for one that does; see `graph_readout`.
    """

    hidden_dim: int = 300
    num_message_passing_steps: int = 3
    num_output_tasks: int = 1
    dropout_rate: float = 0.0
    in_features: int = DEFAULT_ATOM_FEATURES
    num_edge_features: int = DEFAULT_BOND_FEATURES
    aggregation: Literal["sum", "mean"] = "mean"

    def __post_init__(self) -> None:
        """Validate the configuration."""
        super().__post_init__()
        require_stochastic_for_dropout(self, self.dropout_rate)


class MolecularPropertyPredictor(OperatorModule):
    """ChemProp-style molecular property predictor.

    Implements a directed message passing neural network (D-MPNN) for
    predicting molecular properties from graph representations.

    The architecture consists of:
    1. Message passing layers to compute atom representations
    2. Graph-level readout via sum pooling
    3. Feed-forward network for property prediction

    Example:
        ```python
        config = MolecularPropertyConfig(hidden_dim=64, num_output_tasks=3)
        predictor = MolecularPropertyPredictor(config, rngs=nnx.Rngs(42))
        data = {
            "node_features": node_features,
            "adjacency": adjacency,
            "node_mask": mask,
        }
        result, state, meta = predictor.apply(data, {}, None)
        predictions = result["predictions"]  # shape: (3,)
        ```
    """

    def __init__(self, config: MolecularPropertyConfig, *, rngs: nnx.Rngs):
        """Initialize molecular property predictor.

        Args:
            config: Predictor configuration.
            rngs: Flax NNX random number generators.
        """
        super().__init__(config, rngs=rngs)

        rngs = initialize_graph_encoder_from_config(self, config, rngs=rngs)

        self.ffn_backbone = MLP(
            hidden_dims=[config.hidden_dim],
            in_features=config.hidden_dim,
            dropout_rate=config.dropout_rate,
            rngs=rngs,
            **ARTIFEX_RELU_MLP_KWARGS,
        )
        self.output_layer = nnx.Linear(config.hidden_dim, config.num_output_tasks, rngs=rngs)

        self.dropout = build_optional_dropout(config.dropout_rate)

    def apply(
        self,
        data: dict[str, Any],
        state: dict[str, Any],
        metadata: dict[str, Any] | None,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
        """Predict molecular properties from graph representation.

        Args:
            data: Input data containing:
                - node_features: (num_nodes, num_features) atom features
                - adjacency: (num_nodes, num_nodes) adjacency matrix
                - edge_features: Optional (num_nodes, num_nodes, num_edge_features)
                - node_mask: (num_nodes,) mask for valid nodes
            state: Per-element state (passed through).
            metadata: Optional metadata.
            key: This record's PRNG key. A stochastic config draws dropout from it; in eval mode
                dropout is off.
            stats: Optional statistics dictionary.

        Returns:
            Tuple of:
                - data with added "predictions" key
                - unchanged state
                - unchanged metadata
        """
        rngs = nnx.Rngs(dropout=require_key(key, self)) if self.stochastic else None
        graph_repr = graph_readout(
            data,
            self.encoder,
            aggregation=self.config.aggregation,
            dropout=self.dropout,
            rngs=rngs,
        )

        # Feed-forward prediction
        ffn_output = self.ffn_backbone(graph_repr)
        if isinstance(ffn_output, tuple):
            raise TypeError("MolecularPropertyPredictor FFN must return a single tensor output.")
        predictions = self.output_layer(ffn_output)

        result = {
            **data,
            "predictions": predictions,
            "graph_representation": graph_repr,
        }

        return result, state, metadata


def create_property_predictor(
    hidden_dim: int = 300,
    num_layers: int = 3,
    num_tasks: int = 1,
    dropout_rate: float = 0.0,
    stream_name: str | None = None,
    seed: int = 42,
) -> MolecularPropertyPredictor:
    """Create a molecular property predictor.

    Args:
        hidden_dim: Hidden dimension for message passing.
        num_layers: Number of message passing steps.
        num_tasks: Number of prediction tasks.
        dropout_rate: Dropout rate; a positive rate needs ``stream_name``.
        stream_name: The RNG stream dropout draws from (for example ``"dropout"``); setting it
            makes the operator stochastic.
        seed: Random seed.

    Returns:
        Configured MolecularPropertyPredictor.
    """
    config = MolecularPropertyConfig(
        hidden_dim=hidden_dim,
        num_message_passing_steps=num_layers,
        num_output_tasks=num_tasks,
        dropout_rate=dropout_rate,
        stochastic=stream_name is not None,
        stream_name=stream_name,
    )
    return MolecularPropertyPredictor(config, rngs=nnx.Rngs(seed))
