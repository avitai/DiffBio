# Drug Discovery Operators API

Differentiable operators for molecular property prediction, fingerprint computation, and similarity scoring.

## MolecularPropertyPredictor

::: diffbio.operators.drug_discovery.property_predictor.MolecularPropertyPredictor
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - apply

## MolecularPropertyConfig

::: diffbio.operators.drug_discovery.property_predictor.MolecularPropertyConfig
    options:
      show_root_heading: true
      members: []

## ADMETPredictor

::: diffbio.operators.drug_discovery.admet_predictor.ADMETPredictor
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - apply

## ADMETConfig

::: diffbio.operators.drug_discovery.admet_predictor.ADMETConfig
    options:
      show_root_heading: true
      members: []

## MACCSKeysOperator

::: diffbio.operators.drug_discovery.maccs_keys.MACCSKeysOperator
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - apply

## MACCSKeysConfig

::: diffbio.operators.drug_discovery.maccs_keys.MACCSKeysConfig
    options:
      show_root_heading: true
      members: []

## AttentiveFP

::: diffbio.operators.drug_discovery.attentive_fp.AttentiveFP
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - apply

## AttentiveFPConfig

::: diffbio.operators.drug_discovery.attentive_fp.AttentiveFPConfig
    options:
      show_root_heading: true
      members: []

## DifferentiableMolecularFingerprint

::: diffbio.operators.drug_discovery.fingerprint.DifferentiableMolecularFingerprint
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - apply

## MolecularFingerprintConfig

::: diffbio.operators.drug_discovery.fingerprint.MolecularFingerprintConfig
    options:
      show_root_heading: true
      members: []

## CircularFingerprintOperator

::: diffbio.operators.drug_discovery.fingerprint.CircularFingerprintOperator
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - apply

## CircularFingerprintConfig

::: diffbio.operators.drug_discovery.fingerprint.CircularFingerprintConfig
    options:
      show_root_heading: true
      members: []

## MolecularSimilarityOperator

::: diffbio.operators.drug_discovery.similarity.MolecularSimilarityOperator
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - apply

## MolecularSimilarityConfig

::: diffbio.operators.drug_discovery.similarity.MolecularSimilarityConfig
    options:
      show_root_heading: true
      members: []

## Message Passing Layers

### MessagePassingLayer

::: diffbio.operators.drug_discovery.message_passing.MessagePassingLayer
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - __call__

### StackedMessagePassing

::: diffbio.operators.drug_discovery.message_passing.StackedMessagePassing
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - __call__

## Factory Functions

### create_property_predictor

::: diffbio.operators.drug_discovery.property_predictor.create_property_predictor
    options:
      show_root_heading: true

### create_fingerprint_operator

::: diffbio.operators.drug_discovery.fingerprint.create_fingerprint_operator
    options:
      show_root_heading: true

### create_ecfp4_operator

::: diffbio.operators.drug_discovery.fingerprint.create_ecfp4_operator
    options:
      show_root_heading: true

### create_ecfp6_operator

::: diffbio.operators.drug_discovery.fingerprint.create_ecfp6_operator
    options:
      show_root_heading: true

### create_fcfp4_operator

::: diffbio.operators.drug_discovery.fingerprint.create_fcfp4_operator
    options:
      show_root_heading: true

### create_similarity_operator

::: diffbio.operators.drug_discovery.similarity.create_similarity_operator
    options:
      show_root_heading: true

### create_admet_predictor

::: diffbio.operators.drug_discovery.admet_predictor.create_admet_predictor
    options:
      show_root_heading: true

### create_maccs_operator

::: diffbio.operators.drug_discovery.maccs_keys.create_maccs_operator
    options:
      show_root_heading: true

### create_attentive_fp

::: diffbio.operators.drug_discovery.attentive_fp.create_attentive_fp
    options:
      show_root_heading: true

## Similarity Functions

### tanimoto_similarity

::: diffbio.operators.drug_discovery.similarity.tanimoto_similarity
    options:
      show_root_heading: true

### cosine_similarity

::: diffbio.operators.drug_discovery.similarity.cosine_similarity
    options:
      show_root_heading: true

### dice_similarity

::: diffbio.operators.drug_discovery.similarity.dice_similarity
    options:
      show_root_heading: true

## Graph Conversion Utilities

### smiles_to_graph

::: diffbio.operators.drug_discovery.primitives.smiles_to_graph
    options:
      show_root_heading: true

### batch_smiles_to_graphs

::: diffbio.operators.drug_discovery.primitives.batch_smiles_to_graphs
    options:
      show_root_heading: true

### get_atom_features

::: diffbio.operators.drug_discovery.primitives.get_atom_features
    options:
      show_root_heading: true

### get_bond_features

::: diffbio.operators.drug_discovery.primitives.get_bond_features
    options:
      show_root_heading: true

## Constants

### DEFAULT_ATOM_FEATURES

::: diffbio.operators.drug_discovery.primitives.DEFAULT_ATOM_FEATURES
    options:
      show_root_heading: true

### DEFAULT_BOND_FEATURES

::: diffbio.operators.drug_discovery.primitives.DEFAULT_BOND_FEATURES
    options:
      show_root_heading: true

## Usage Examples

### Property Prediction

```python
from diffbio.operators.drug_discovery import (
    MolecularPropertyPredictor,
    MolecularPropertyConfig,
    smiles_to_graph,
    DEFAULT_ATOM_FEATURES,
)
from flax import nnx
from datarax.core.element_batch import Element

# Create predictor
config = MolecularPropertyConfig(
    hidden_dim=64,
    num_message_passing_steps=3,
    num_output_tasks=1,
    in_features=DEFAULT_ATOM_FEATURES,
)
predictor = MolecularPropertyPredictor(config, rngs=nnx.Rngs(42))

# Convert SMILES to graph
node_features, adjacency, edge_features = smiles_to_graph("CCO")

# Predict properties
data = {
    "node_features": node_features,
    "adjacency": adjacency,
    "edge_features": edge_features,
}
result = predictor.apply(Element(data)).data
predictions = result["predictions"]  # (1,)
```

### Fingerprint Computation

```python
from diffbio.operators.drug_discovery import (
    DifferentiableMolecularFingerprint,
    MolecularFingerprintConfig,
    smiles_to_graph,
    DEFAULT_ATOM_FEATURES,
)
from flax import nnx
from datarax.core.element_batch import Element

# Create fingerprint operator
config = MolecularFingerprintConfig(
    fingerprint_dim=256,
    hidden_dim=128,
    num_layers=3,
    in_features=DEFAULT_ATOM_FEATURES,
    normalize=True,
)
fp_op = DifferentiableMolecularFingerprint(config, rngs=nnx.Rngs(42))

# Compute fingerprint
node_features, adjacency, _ = smiles_to_graph("c1ccccc1")
data = {"node_features": node_features, "adjacency": adjacency}
result = fp_op.apply(Element(data)).data
fingerprint = result["fingerprint"]  # (256,)
```

### Circular Fingerprint (ECFP/Morgan)

```python
from diffbio.operators.drug_discovery import (
    CircularFingerprintOperator,
    CircularFingerprintConfig,
    create_ecfp4_operator,
    create_ecfp6_operator,
    create_fcfp4_operator,
    smiles_to_graph,
    DEFAULT_ATOM_FEATURES,
)
from flax import nnx
from datarax.core.element_batch import Element

# Using factory function for ECFP4-like fingerprints
ecfp4_op = create_ecfp4_operator(n_bits=2048, rngs=nnx.Rngs(0))

# Or with full configuration
config = CircularFingerprintConfig(
    radius=2,              # ECFP4 (2 * radius = 4)
    n_bits=2048,           # Fingerprint dimension
    use_chirality=False,   # Include stereochemistry
    use_features=False,    # Use FCFP instead of ECFP
    differentiable=True,   # Use learned hash functions
    hash_hidden_dim=128,   # Hidden dim for hash network
    temperature=1.0,       # Softmax temperature
    in_features=DEFAULT_ATOM_FEATURES,
)
fp_op = CircularFingerprintOperator(config, rngs=nnx.Rngs(42))

# Compute fingerprint from molecular graph
node_features, adjacency, _ = smiles_to_graph("c1ccccc1")
data = {
    "node_features": node_features,
    "adjacency": adjacency,
}
result = fp_op.apply(Element(data)).data
fingerprint = result["fingerprint"]  # (2048,)

# Or compute directly from SMILES (RDKit mode)
config_rdkit = CircularFingerprintConfig(
    radius=2,
    n_bits=2048,
    differentiable=False,  # Use RDKit exact fingerprint
)
fp_op_rdkit = CircularFingerprintOperator(config_rdkit, rngs=nnx.Rngs(0))
data = {"smiles": "c1ccccc1"}
result = fp_op_rdkit.apply(Element(data)).data
```

### Similarity Computation

```python
from diffbio.operators.drug_discovery import (
    MolecularSimilarityOperator,
    MolecularSimilarityConfig,
    tanimoto_similarity,
)
from flax import nnx
import jax.numpy as jnp
from datarax.core.element_batch import Element

# Using operator
config = MolecularSimilarityConfig(similarity_type="tanimoto")
sim_op = MolecularSimilarityOperator(config, rngs=nnx.Rngs(42))

fp1 = jnp.array([1.0, 0.5, 0.0, 0.8])
fp2 = jnp.array([0.9, 0.6, 0.1, 0.7])

data = {"fingerprint_a": fp1, "fingerprint_b": fp2}
result = sim_op.apply(Element(data)).data
similarity = result["similarity"]

# Using standalone function
sim = tanimoto_similarity(fp1, fp2)
```

### Batch Processing

```python
from diffbio.operators.drug_discovery import batch_smiles_to_graphs

smiles_list = ["CCO", "CC(=O)O", "c1ccccc1"]
node_features, adjacency, edge_features, masks = batch_smiles_to_graphs(
    smiles_list,
    max_atoms=20,
)
# node_features: (3, 20, 39)
# adjacency: (3, 20, 20)
# edge_features: (3, 20, 20, 10)
# masks: (3, 20)
```

### Gradient Computation

```python
import jax
from flax import nnx
from diffbio.operators.drug_discovery import (
    create_property_predictor,
    smiles_to_graph,
    DEFAULT_ATOM_FEATURES,
)
from datarax.core.element_batch import Element

predictor = create_property_predictor(
    hidden_dim=32,
    num_layers=2,
    num_tasks=1,
)

node_features, adjacency, edge_features = smiles_to_graph("CCO")
data = {
    "node_features": node_features,
    "adjacency": adjacency,
    "edge_features": edge_features,
}

def loss_fn(model, data):
    result = model.apply(Element(data)).data
    return result["predictions"].sum()

# Compute gradients with nnx.grad
grads = nnx.grad(loss_fn)(predictor, data)
```

## Input Specifications

### MolecularPropertyPredictor

| Key | Shape | Type | Description |
|-----|-------|------|-------------|
| `node_features` | (n, in_features) | float32 | Atom feature vectors |
| `adjacency` | (n, n) | float32 | Adjacency matrix |
| `edge_features` | (n, n, num_edge_features) | float32 | Optional bond features |
| `node_mask` | (n,) | float32 | Optional mask for valid atoms |

### DifferentiableMolecularFingerprint

| Key | Shape | Type | Description |
|-----|-------|------|-------------|
| `node_features` | (n, in_features) | float32 | Atom feature vectors |
| `adjacency` | (n, n) | float32 | Adjacency matrix |
| `edge_features` | (n, n, num_edge_features) | float32 | Optional bond features |
| `node_mask` | (n,) | float32 | Optional mask for valid atoms |

### CircularFingerprintOperator

**Differentiable mode** (`differentiable=True`):

| Key | Shape | Type | Description |
|-----|-------|------|-------------|
| `node_features` | (n, in_features) | float32 | Atom feature vectors |
| `adjacency` | (n, n) | float32 | Adjacency matrix |
| `node_mask` | (n,) | float32 | Optional mask for valid atoms |

**RDKit mode** (`differentiable=False`):

| Key | Type | Description |
|-----|------|-------------|
| `smiles` | str | SMILES string |

### MolecularSimilarityOperator

| Key | Shape | Type | Description |
|-----|-------|------|-------------|
| `fingerprint_a` | (dim,) | float32 | First fingerprint vector |
| `fingerprint_b` | (dim,) | float32 | Second fingerprint vector |

## Output Specifications

### MolecularPropertyPredictor

| Key | Shape | Type | Description |
|-----|-------|------|-------------|
| `predictions` | (num_tasks,) | float32 | Property predictions |
| `graph_representation` | (hidden_dim,) | float32 | Graph-level embedding |

### DifferentiableMolecularFingerprint

| Key | Shape | Type | Description |
|-----|-------|------|-------------|
| `fingerprint` | (fingerprint_dim,) | float32 | Molecular fingerprint |

### CircularFingerprintOperator

| Key | Shape | Type | Description |
|-----|-------|------|-------------|
| `fingerprint` | (n_bits,) | float32 | Circular fingerprint (soft probabilities in differentiable mode, binary in RDKit mode) |

### MolecularSimilarityOperator

| Key | Shape | Type | Description |
|-----|-------|------|-------------|
| `similarity` | () | float32 | Similarity score |

## Atom Feature Dimensions

The AttentiveFP featurization (Xiong et al. 2019), as DGL-LifeSci's `AttentiveFPAtomFeaturizer`
defines it.

| Feature | Dimensions | Description |
|---------|------------|-------------|
| Element | 16 | B, C, N, O, F, Si, P, S, Cl, As, Se, Br, Te, I, At, unknown |
| Degree | 6 | 0-5 neighbors (all zero above 5) |
| Formal charge | 1 | Signed count |
| Radical electrons | 1 | Count |
| Hybridization | 6 | SP, SP2, SP3, SP3D, SP3D2, unknown |
| Aromaticity | 1 | Binary |
| Hydrogens | 5 | 0-4 total hydrogens (all zero above 4) |
| Chiral centre | 1 | Binary |
| CIP label | 2 | R, S (all zero when unassigned) |
| **Total** | **39** | `DEFAULT_ATOM_FEATURES` |

## Bond Feature Dimensions

DGL-LifeSci's `AttentiveFPBondFeaturizer`.

| Feature | Dimensions | Description |
|---------|------------|-------------|
| Bond type | 4 | Single, double, triple, aromatic |
| Conjugated | 1 | Binary |
| In ring | 1 | Binary |
| Stereo | 4 | None, any, Z, E |
| **Total** | **10** | `DEFAULT_BOND_FEATURES` |
