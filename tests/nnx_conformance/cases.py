"""How to build and call each DiffBio ``nnx.Module`` the conformance checks cover.

A case is a ``substrax.testing.nnx_conformance.Case``. Modules with dropout take their keys at
call time (``rng_streams=("dropout",)``); an operator is called the way datarax batches it, a
plain ``jax.vmap`` of ``apply`` over the records with one key per record, so the checks run on
the path a pipeline takes.
"""

from collections.abc import Callable

import jax
import jax.numpy as jnp
from flax import nnx
from substrax.testing.nnx_conformance import Case

from diffbio.core.gnn_components import (
    GATv2Block,
    GATv2Layer,
    GraphAttentionBlock,
    GraphAttentionLayer,
)
from diffbio.operators.assembly.gnn_assembly import (
    GNNAssemblyNavigator,
    GNNAssemblyNavigatorConfig,
)
from diffbio.operators.drug_discovery.attentive_fp import AttentiveFP, AttentiveFPConfig
from diffbio.operators.singlecell.communication import (
    CellCommunicationConfig,
    DifferentiableCellCommunication,
    SpatialAttentionGNN,
)

_DROPOUT = {"has_dropout": True, "rng_streams": ("dropout",)}


def _graph(n_nodes: int, n_edges: int, node_dim: int, edge_dim: int) -> Callable:
    """Inputs of one graph: node features, an edge index and edge features."""

    def inputs(key: jax.Array) -> tuple[jax.Array, ...]:
        k_nodes, k_edges, k_features = jax.random.split(key, 3)
        edge_index = jax.random.randint(k_edges, (2, n_edges), 0, n_nodes)
        return (
            jax.random.normal(k_nodes, (n_nodes, node_dim)),
            edge_index,
            jax.random.normal(k_features, (n_edges, edge_dim)),
        )

    return inputs


def _records(fields: tuple[str, ...], output: str) -> Callable[..., jax.Array]:
    """Call an operator on a batch as datarax does: a plain vmap of apply, one key per record."""

    def call(op: nnx.Module, *arrays: jax.Array, rngs: nnx.Rngs) -> jax.Array:
        data = dict(zip(fields, arrays, strict=True))
        keys = jax.random.split(rngs.dropout(), arrays[0].shape[0])
        return jax.vmap(lambda record, key: op.apply(record, {}, None, key)[0][output])(data, keys)

    return call


def _assembly_records(key: jax.Array) -> tuple[jax.Array, ...]:
    """Two assembly graphs, every array with a leading record axis."""
    graphs = [_graph(10, 20, 32, 8)(k) for k in jax.random.split(key, 2)]
    return tuple(jnp.stack(parts) for parts in zip(*graphs, strict=True))


def _communication_records(key: jax.Array) -> tuple[jax.Array, ...]:
    """Two cell-communication records: counts, a spatial graph and ligand-receptor pairs."""
    records = []
    for k in jax.random.split(key, 2):
        k_counts, k_edges = jax.random.split(k)
        counts = jax.random.uniform(k_counts, (15, 50), minval=0.1, maxval=5.0)
        spatial_graph = jax.random.randint(k_edges, (2, 30), 0, 15)
        lr_pairs = jnp.array([[0, 1], [2, 3], [4, 5]])
        records.append((counts, spatial_graph, lr_pairs))
    return tuple(jnp.stack(parts) for parts in zip(*records, strict=True))


def _molecule_records(key: jax.Array) -> tuple[jax.Array, ...]:
    """Two molecular graphs: atom features, a chain adjacency, bond features and an atom mask."""
    n_atoms = 6
    chain = jnp.eye(n_atoms, k=1) + jnp.eye(n_atoms, k=-1)
    records = []
    for k in jax.random.split(key, 2):
        k_atoms, k_bonds = jax.random.split(k)
        records.append(
            (
                jax.random.uniform(k_atoms, (n_atoms, 4)),
                chain,
                jax.random.uniform(k_bonds, (n_atoms, n_atoms, 4)),
                jnp.ones(n_atoms),
            )
        )
    return tuple(jnp.stack(parts) for parts in zip(*records, strict=True))


def all_cases() -> dict[str, Case]:
    """Every case, keyed by the module's qualified class name."""
    return {
        "diffbio.core.gnn_components.GraphAttentionLayer": Case(
            build=lambda r: GraphAttentionLayer(16, 16, 4, 4, 0.5, rngs=r),
            inputs=_graph(5, 8, 16, 4),
            is_rowwise=False,
            **_DROPOUT,
        ),
        "diffbio.core.gnn_components.GATv2Layer": Case(
            build=lambda r: GATv2Layer(16, 16, 4, 4, 0.5, rngs=r),
            inputs=_graph(5, 8, 16, 4),
            is_rowwise=False,
            **_DROPOUT,
        ),
        "diffbio.core.gnn_components.GraphAttentionBlock": Case(
            build=lambda r: GraphAttentionBlock(16, 4, 4, 0.5, rngs=r),
            inputs=_graph(5, 8, 16, 4),
            is_rowwise=False,
            **_DROPOUT,
        ),
        "diffbio.core.gnn_components.GATv2Block": Case(
            build=lambda r: GATv2Block(16, 4, 4, 0.5, rngs=r),
            inputs=_graph(5, 8, 16, 4),
            is_rowwise=False,
            **_DROPOUT,
        ),
        "diffbio.operators.singlecell.communication.SpatialAttentionGNN": Case(
            build=lambda r: SpatialAttentionGNN(16, 16, 2, 6, 2, 0.5, rngs=r),
            inputs=_graph(15, 30, 16, 6),
            is_rowwise=False,
            **_DROPOUT,
        ),
        "diffbio.operators.assembly.gnn_assembly.GNNAssemblyNavigator": Case(
            build=lambda r: GNNAssemblyNavigator(
                GNNAssemblyNavigatorConfig(
                    node_features=32,
                    hidden_dim=32,
                    num_layers=2,
                    num_heads=2,
                    edge_features=8,
                    dropout_rate=0.5,
                    stochastic=True,
                    stream_name="dropout",
                ),
                rngs=r,
            ),
            inputs=_assembly_records,
            call=_records(("node_features", "edge_index", "edge_features"), "edge_scores"),
            **_DROPOUT,
        ),
        "diffbio.operators.singlecell.communication.DifferentiableCellCommunication": Case(
            build=lambda r: DifferentiableCellCommunication(
                CellCommunicationConfig(
                    n_genes=50,
                    n_lr_pairs=3,
                    hidden_dim=16,
                    num_heads=2,
                    edge_features_dim=6,
                    num_gnn_layers=1,
                    n_pathways=5,
                    dropout_rate=0.5,
                    stochastic=True,
                    stream_name="dropout",
                ),
                rngs=r,
            ),
            inputs=_communication_records,
            call=_records(("counts", "spatial_graph", "lr_pairs"), "communication_scores"),
            **_DROPOUT,
        ),
        "diffbio.operators.drug_discovery.attentive_fp.AttentiveFP": Case(
            build=lambda r: AttentiveFP(
                AttentiveFPConfig(
                    hidden_dim=16,
                    out_dim=8,
                    in_features=4,
                    edge_dim=4,
                    dropout_rate=0.5,
                    stochastic=True,
                    stream_name="dropout",
                ),
                rngs=r,
            ),
            inputs=_molecule_records,
            call=_records(
                ("node_features", "adjacency", "edge_features", "node_mask"), "fingerprint"
            ),
            **_DROPOUT,
        ),
    }
