# DiffBio

<p align="center">
  <a href="https://www.python.org/downloads/"><img src="https://img.shields.io/badge/python-3.12%20%7C%203.13-blue.svg" alt="Python 3.12 | 3.13"></a>
  <a href="https://jax.readthedocs.io/"><img src="https://img.shields.io/badge/JAX-0.11.1+-green.svg" alt="JAX"></a>
  <a href="https://flax.readthedocs.io/"><img src="https://img.shields.io/badge/Flax-0.12.9+-orange.svg" alt="Flax"></a>
  <a href="https://github.com/avitai/DiffBio/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License"></a>
</p>

<p align="center">
  <strong>End-to-End Differentiable Bioinformatics Pipelines</strong>
</p>

<p align="center">
  Built on <a href="https://github.com/avitai/datarax">Datarax</a>, <a href="https://github.com/avitai/artifex">Artifex</a>, <a href="https://github.com/avitai/opifex">Opifex</a>, <a href="https://github.com/avitai/calibrax">Calibrax</a>, and <a href="https://github.com/avitai/substrax">Substrax</a> | Powered by <a href="https://jax.readthedocs.io/">JAX</a> & <a href="https://flax.readthedocs.io/">Flax NNX</a>
</p>

---

> **Research preview.** DiffBio is under rapid iteration and the API will change while we iterate
> toward v1.0. What that means concretely:
>
> | Area | Status | Impact |
> |------|--------|--------|
> | **API** | 🔄 Unstable | Breaking changes are expected. Public interfaces may change without deprecation warnings. Pin to specific commits if stability is required. |
> | **Tests** | 🔄 In Flux | Test suite is being expanded. Some tests may fail or be skipped. Coverage metrics are improving but not yet full. |
> | **Documentation** | 🔄 Evolving | Docs may not reflect current implementation. Code examples might be outdated. Refer to source code and tests for accurate usage. |
>
> Pin a version if you need stability, and do not put it in production yet. For research and
> experimentation it is ready to use today, with the understanding that APIs will evolve.
>
> This is public this early on purpose. Issues, questions and pull requests genuinely steer
> what gets built next, and a star tells us which layer to push on.

---

## Overview

DiffBio is a framework for building **end-to-end differentiable bioinformatics
pipelines**. By replacing discrete operations with differentiable relaxations,
DiffBio enables gradient-based optimization through entire analysis workflows.

DiffBio is the biology-specific differentiable operator layer of a wider
JAX/NNX scientific ML ecosystem. It uses:

- **Datarax** for operator and dataflow contracts
- **Artifex** for reusable model-building and transformer components
- **Opifex** for scientific ML and advanced optimization primitives
- **Calibrax** for metrics, benchmarking, comparison, and regression control
- **Substrax** for shared JAX runtime settings, device meshes, optimizers, checkpoints, and safe math

Traditional bioinformatics pipelines use discrete operations (hard thresholds, argmax decisions) that block gradient flow. DiffBio addresses this by:

- **Soft quality filtering** using sigmoid-based weights instead of hard cutoffs
- **Differentiable pileup** with soft position assignments via temperature-controlled softmax
- **Soft alignment scoring** replacing discrete Smith-Waterman with continuous relaxations
- **End-to-end training** of complete pipelines using gradient descent

This enables learning optimal pipeline parameters directly from data, rather than manual tuning.

## Features

- **90 Differentiable Operators** covering alignment, assembly, CRISPR, drug discovery, epigenomics, foundation-model adapters, mapping, metabolomics, molecular dynamics, multi-omics, normalization, population genetics, preprocessing, protein and RNA structure, RNA-seq, single-cell analysis, statistical modeling, and variant calling
- **7 End-to-End Pipelines** for variant calling, enhanced variant calling, single-cell analysis, differential expression, perturbation, preprocessing, and joint preprocessing
- **GPU-Accelerated** computation via JAX's XLA compilation
- **Composable Architecture** built on the Datarax, Artifex, Opifex, Calibrax, and Substrax stack
- **Training Utilities** with gradient clipping, custom loss functions, and synthetic data generation

For complete operator and pipeline listings, see the [Operators Overview](https://diffbio.readthedocs.io/en/latest/user-guide/operators/overview/) and [Pipelines Overview](https://diffbio.readthedocs.io/en/latest/user-guide/pipelines/overview/) in the documentation.

## Installation

```bash
# From PyPI
uv add diffbio          # or: pip install diffbio

# From source
git clone https://github.com/avitai/DiffBio.git
cd DiffBio
./setup.sh              # detects the backend and syncs the extras
```

Optional domain extras install domain-specific dependencies on demand:

- `diffbio[md]`: [molecular dynamics operators](https://github.com/avitai/DiffBio/blob/main/docs/user-guide/operators/molecular-dynamics.md)
- `diffbio[chem]`: molecular-graph and fingerprint operators (`rdkit`)
- `diffbio[genomics]`: indexed BAM and FASTA I/O (`pysam`, `pyfaidx`)
- `diffbio[soft-ops-advanced]`: implicit-differentiation soft operators
- `diffbio[soft-ops-ot]`: optimal-transport soft operators (includes `soft-ops-advanced`)
- `diffbio[torch-io]`: PyTorch checkpoint and dataset I/O

## Quick Start

### Using Individual Operators

```python
import jax
import jax.numpy as jnp
from flax import nnx

from diffbio.operators import DifferentiableQualityFilter, QualityFilterConfig
from datarax.core.element_batch import Element

# Quality filtering with learnable threshold (default initial_threshold=20.0)
quality_filter = DifferentiableQualityFilter(
    QualityFilterConfig(initial_threshold=20.0),
    rngs=nnx.Rngs(0),
)

# Apply to a one-hot encoded sequence with per-position quality scores
quality_scores = jnp.array([35.0, 15.0, 28.0, 10.0])
sequence = jax.nn.one_hot(jnp.array([0, 1, 2, 3]), 4)  # (length, alphabet=4)
data = {"sequence": sequence, "quality_scores": quality_scores}

filtered_data = quality_filter.apply(Element(data)).data
# filtered_data["sequence"]        - sequence with low-quality positions softly suppressed
# filtered_data["quality_scores"]  - pass-through quality values
```

### Using the Variant Calling Pipeline

```python
from diffbio.pipelines import (
    VariantCallingPipeline,
    VariantCallingPipelineConfig,
    create_variant_calling_pipeline,
)
from datarax.core.element_batch import Element

# Create pipeline with default configuration
pipeline = create_variant_calling_pipeline(
    reference_length=100,
    num_classes=3,  # ref, SNP, indel
    hidden_dim=32,
    seed=42,
)

# Process reads
batch_data = {
    "reads": reads,           # (num_reads, read_length, 4)
    "positions": positions,   # (num_reads,)
    "quality": quality,       # (num_reads, read_length)
}

result = pipeline.apply(Element(batch_data)).data
# result["logits"] contains per-position variant predictions
# result["probabilities"] contains class probabilities
```

### Training a Pipeline

```python
from calibrax.metrics.functional import softmax_cross_entropy
from substrax.optim import OptimizerConfig
from diffbio.utils import (
    Trainer,
    TrainingConfig,
    create_synthetic_training_data,
    data_iterator,
)

# Generate synthetic training data
inputs, targets = create_synthetic_training_data(
    num_samples=100,
    num_reads=10,
    read_length=50,
    reference_length=100,
    variant_rate=0.1,
)

# Configure training
config = TrainingConfig(
    optimizer=OptimizerConfig(
        optimizer_type="adam", learning_rate=1e-3, gradient_clip_norm=1.0
    ),
    num_epochs=50,
    log_every=10,
)

# Create trainer
trainer = Trainer(pipeline, config)

# Define loss function
def loss_fn(predictions, targets):
    return softmax_cross_entropy(
        predictions["logits"],
        targets["labels"],
    )

# Train
trainer.train(
    data_iterator_fn=lambda: data_iterator(inputs, targets),
    loss_fn=loss_fn,
)

# Access trained pipeline
trained_pipeline = trainer.pipeline
```

## Architecture

DiffBio sits on a layered ecosystem rather than standing alone:

| Layer | Library | Role In DiffBio |
|---|---|---|
| Execution contracts | [Datarax](https://github.com/avitai/datarax) | Operator, data-source, and pipeline contracts |
| Modeling substrate | [Artifex](https://github.com/avitai/artifex) | Reusable transformer and generative-model components |
| Scientific ML substrate | [Opifex](https://github.com/avitai/opifex) | Scientific optimization, operator learning, and advanced training methods |
| Evaluation substrate | [Calibrax](https://github.com/avitai/calibrax) | Metrics, benchmarking, comparison, profiling, and regression checks |
| Runtime substrate | [Substrax](https://github.com/avitai/substrax) | Shared JAX runtime settings, device meshes, optimizers, checkpoints, and safe math |

DiffBio itself sits on top of these as the biology-specific layer: differentiable
biological operators and end-to-end pipeline compositions (alignment, variant
calling, single-cell analysis, drug discovery, structural biology, multi-omics).

Each DiffBio operator inherits from Datarax's `OperatorModule` and implements:

```
apply(element: Element, key=None, stats=None) -> Element
```

This enables:
- **Composition**: Chain operators into pipelines
- **Batch processing**: Automatic vectorization via `apply_batch()`
- **Gradient flow**: End-to-end differentiability through the pipeline

### Operator Composition

`apply()` runs an operator on a single `Element` (no batch dimension). Operators
are chained by threading the `Element` returned by `apply()` into the next operator:

```python
from datarax.core.element_batch import Element

elem = quality_filter.apply(Element(element_data))
elem = pileup.apply(elem)
elem = classifier.apply(elem)

# `elem.data` is a dict of JAX arrays - read out the per-position predictions
predictions = elem.data["logits"]
```

For batched data wrapped in a Datarax `Batch`, call the operator directly
(or use `apply_batch()`); both delegate to the same code path:

```python
from datarax.core import batch_ops

batch = batch_ops.from_arrays(...)    # construct a Batch from stacked arrays
batch = quality_filter(batch)         # equivalent to quality_filter.apply_batch(batch)
batch = pileup(batch)
batch = classifier(batch)
```

## Testing

```bash
# Run all tests
uv run pytest -vv

# Run with coverage
uv run pytest -vv --cov=src/ --cov-report=term-missing

# Run specific test modules
uv run pytest tests/operators/ -vv
uv run pytest tests/pipelines/ -vv
uv run pytest tests/integration/ -vv
```

## Project Structure

```
DiffBio/
├── src/diffbio/
│   ├── core/                # Base operators, graph utils, soft ops, neural components
│   ├── operators/           # 90 differentiable operators across 19 domain subpackages
│   │   ├── alignment/       # Smith-Waterman, profile HMM, soft MSA
│   │   ├── assembly/        # GNN assembly, metagenomic binning
│   │   ├── crispr/          # Guide RNA scoring
│   │   ├── drug_discovery/  # Fingerprints, ADMET, AttentiveFP, MACCS keys
│   │   ├── epigenomics/     # Peak calling, chromatin state, contextual epigenomics
│   │   ├── foundation_models/ # Geneformer/scGPT adapters, transformer encoders
│   │   ├── mapping/         # Neural read mapping
│   │   ├── metabolomics/    # Spectral similarity
│   │   ├── molecular_dynamics/ # Force fields, MD integrators
│   │   ├── multiomics/      # Hi-C, spatial deconvolution, multi-omics VAE
│   │   ├── normalization/   # VAE normalizer, UMAP, PHATE, embeddings
│   │   ├── population/      # Ancestry estimation
│   │   ├── preprocessing/   # Adapter removal, duplicate weighting, error correction
│   │   ├── protein/         # Secondary structure
│   │   ├── rna_structure/   # RNA folding
│   │   ├── rnaseq/          # Splicing PSI, motif discovery
│   │   ├── singlecell/      # Clustering, trajectory, velocity, GRN, batch correction, ...
│   │   ├── statistical/     # HMM, NB GLM, EM quantification
│   │   └── variant/         # Pileup, classifiers, CNV segmentation
│   ├── pipelines/           # 7 end-to-end pipelines (including joint preprocessing)
│   ├── reductions/          # Frozen reductions (PCA, TF-IDF) paired with learnable projections
│   ├── losses/              # Alignment, biological-regularization, single-cell, statistical, metric
│   ├── sources/             # Data loaders (FASTA, BAM, AnnData, MoleculeNet, indexed views)
│   ├── splitters/           # Random, stratified, scaffold, Tanimoto, sequence-identity
│   ├── samplers/            # Perturbation samplers
│   ├── sequences/           # DNA / RNA encoding utilities
│   ├── evaluation/          # Evaluation runner and graders
│   └── utils/               # Training utilities, dependency-runtime checks
├── tests/                   # Unit, integration, and benchmark tests
├── benchmarks/              # Domain benchmarks with training + baselines
├── examples/                # Runnable example scripts paired with notebooks
└── docs/                    # MkDocs documentation
```

## Requirements

- Python 3.12 or 3.13 (`>=3.12,<3.14`)
- JAX 0.11.1+
- Flax 0.12.9+
- Optax 0.2.8+
- jaxtyping 0.2.20+
- Datarax, Artifex, Opifex, Calibrax, and Substrax (installed automatically from PyPI)

## License

MIT License. See [LICENSE](https://github.com/avitai/DiffBio/blob/main/LICENSE) for details.

## Acknowledgments

DiffBio builds on ideas from:
- [Datarax](https://github.com/avitai/datarax): Composable data processing framework
- [Artifex](https://github.com/avitai/artifex): Generative-model and transformer substrate
- [Opifex](https://github.com/avitai/opifex): Scientific ML and advanced optimization substrate
- [Calibrax](https://github.com/avitai/calibrax): Benchmarking, comparison, and regression substrate
- [Substrax](https://github.com/avitai/substrax): Shared JAX runtime, optimizer, checkpoint, and safe-math substrate
- [Flax NNX](https://flax.readthedocs.io/): Neural network library for JAX
