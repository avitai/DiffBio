# Core Base Classes

DiffBio operators inherit from Datarax's base classes, providing a consistent interface for composable, differentiable data processing.

## OperatorModule

All DiffBio operators inherit from `datarax.core.operator.OperatorModule`, which provides:

- Consistent `apply()` interface for data transformation
- `apply_batch()` for batch processing
- Integration with Flax NNX for learnable parameters

### Interface

```python
from typing import Any

import jax
from datarax.core.element_batch import Element


class OperatorModule:
    def apply(
        self,
        element: Element,
        key: jax.Array | None = None,
        stats: dict[str, Any] | None = None,
    ) -> Element:
        """Transform an element through the operator.

        Args:
            element: Input element holding data (typically dict of arrays) and state
            key: The record's PRNG key; a stochastic operator draws from it
            stats: Optional statistics dictionary

        Returns:
            Transformed Element
        """
```

### Usage Pattern

```python
from diffbio.operators.alignment import SmoothSmithWaterman, SmithWatermanConfig
from diffbio.operators.alignment import create_dna_scoring_matrix
from datarax.core.element_batch import Element

# Create operator
config = SmithWatermanConfig(temperature=1.0)
scoring = create_dna_scoring_matrix(match=2.0, mismatch=-1.0)
operator = SmoothSmithWaterman(config, scoring_matrix=scoring)

# Prepare data
data = {"seq1": seq1_tensor, "seq2": seq2_tensor}

# Apply operator
result_data = operator.apply(Element(data)).data
```

## OperatorConfig

Configuration base class for operators from `datarax.core.config.OperatorConfig`:

```python
from dataclasses import dataclass
from datarax.core.config import OperatorConfig

@dataclass(frozen=True)
class MyOperatorConfig(OperatorConfig):
    """Configuration for MyOperator.

    Attributes:
        my_param: Description of parameter.
    """
    my_param: float = 1.0
```

## DiffBio Operator Hierarchy

```mermaid
graph TB
    A["datarax.core.operator.OperatorModule"] --> T["TemperatureOperator"]
    T --> C["SmoothSmithWaterman"]
    T --> D["DifferentiablePileup"]
    T --> Q["DifferentiableQualityFilter"]
    A --> E["VariantClassifier"]
    A --> F["VariantCallingPipeline"]

    S["diffbio.core.soft_ops"] -.->|"used by"| T

    style A fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    style T fill:#fef3c7,stroke:#d97706,color:#92400e
    style S fill:#d1fae5,stroke:#059669,color:#065f46
    style C fill:#e0e7ff,stroke:#4338ca,color:#312e81
    style D fill:#e0e7ff,stroke:#4338ca,color:#312e81
    style Q fill:#e0e7ff,stroke:#4338ca,color:#312e81
    style E fill:#e0e7ff,stroke:#4338ca,color:#312e81
    style F fill:#e0e7ff,stroke:#4338ca,color:#312e81
```

The `soft_ops` module provides the differentiable primitives (sorting, comparisons, selection) used by `TemperatureOperator` and its subclasses. See the [Soft Operations API reference](soft-ops.md) for the full list.

## Learnable Parameters

DiffBio uses Flax NNX's `nnx.Param` for learnable parameters:

```python
from flax import nnx

class MyOperator(OperatorModule):
    def __init__(self, config, rngs):
        super().__init__(config, rngs=rngs)

        # Learnable parameters
        self.temperature = nnx.Param(jnp.array(1.0))
        self.threshold = nnx.Param(jnp.array(20.0))
```

### Accessing Parameters

```python
# Get all parameters
params = nnx.state(operator, nnx.Param)

# Access specific parameter value
value = operator.temperature[...]

# Update parameter
operator.temperature[...] = new_value
```

### Gradient Computation

```python
import jax
from datarax.core.element_batch import Element

def loss_fn(operator, data):
    result = operator.apply(Element(data)).data
    return result["score"]

# Compute gradients w.r.t. parameters
grads = jax.grad(loss_fn)(operator, data)
```

## Graph Utilities

### compute_pairwise_distances

::: diffbio.core.graph_utils.compute_pairwise_distances
    options:
      show_root_heading: true
      show_source: false

### compute_knn_graph

::: diffbio.core.graph_utils.compute_knn_graph
    options:
      show_root_heading: true
      show_source: false

### compute_fuzzy_membership

::: diffbio.core.graph_utils.compute_fuzzy_membership
    options:
      show_root_heading: true
      show_source: false

### symmetrize_graph

::: diffbio.core.graph_utils.symmetrize_graph
    options:
      show_root_heading: true
      show_source: false

## GNN Components

### GraphAttentionLayer

::: diffbio.core.gnn_components.GraphAttentionLayer
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - __call__

### GraphAttentionBlock

::: diffbio.core.gnn_components.GraphAttentionBlock
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - __call__

### GATv2Layer

::: diffbio.core.gnn_components.GATv2Layer
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - __call__

### GATv2Block

::: diffbio.core.gnn_components.GATv2Block
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - __call__

## Optimal Transport

### SinkhornLayer

::: diffbio.core.optimal_transport.SinkhornLayer
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - __call__

## Type Annotations

DiffBio uses jaxtyping for array type annotations:

```python
from jaxtyping import Array, Float, Int, PyTree

# Float array with shape annotations
def align(
    self,
    seq1: Float[Array, "len1 alphabet"],
    seq2: Float[Array, "len2 alphabet"],
) -> Float[Array, ""]:
    ...
```

Common type patterns:

| Annotation | Description |
|------------|-------------|
| `Float[Array, ""]` | Scalar float |
| `Float[Array, "n"]` | 1D float array |
| `Float[Array, "n m"]` | 2D float array |
| `Int[Array, "n"]` | 1D integer array |
| `PyTree` | JAX pytree (dict, tuple, etc.) |
