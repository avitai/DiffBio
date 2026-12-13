# Variant Operators API

Differentiable operators for variant calling and analysis.

## DeepVariantStylePileup

::: diffbio.operators.variant.deepvariant_pileup.DeepVariantStylePileup
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - apply
        - compute_pileup_image
        - num_channels

## DeepVariantPileupConfig

::: diffbio.operators.variant.deepvariant_pileup.DeepVariantPileupConfig
    options:
      show_root_heading: true
      members: []

## CNNVariantClassifier

::: diffbio.operators.variant.cnn_classifier.CNNVariantClassifier
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - apply

## CNNVariantClassifierConfig

::: diffbio.operators.variant.cnn_classifier.CNNVariantClassifierConfig
    options:
      show_root_heading: true
      members: []

## DifferentiableCNVSegmentation

::: diffbio.operators.variant.cnv_segmentation.DifferentiableCNVSegmentation
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - apply

## CNVSegmentationConfig

::: diffbio.operators.variant.cnv_segmentation.CNVSegmentationConfig
    options:
      show_root_heading: true
      members: []

## SoftVariantQualityFilter

::: diffbio.operators.variant.quality_recalibration.SoftVariantQualityFilter
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - apply

## VariantQualityFilterConfig

::: diffbio.operators.variant.quality_recalibration.VariantQualityFilterConfig
    options:
      show_root_heading: true
      members: []

## CellTypeAwareVariantClassifier

::: diffbio.operators.variant.classifier.CellTypeAwareVariantClassifier
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - apply

## CellTypeAwareVariantClassifierConfig

::: diffbio.operators.variant.classifier.CellTypeAwareVariantClassifierConfig
    options:
      show_root_heading: true
      members: []

## EnhancedCNVSegmentation

::: diffbio.operators.variant.cnv_segmentation.EnhancedCNVSegmentation
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - apply

## EnhancedCNVSegmentationConfig

::: diffbio.operators.variant.cnv_segmentation.EnhancedCNVSegmentationConfig
    options:
      show_root_heading: true
      members: []

## Usage Examples

### CNN Variant Classification

```python
from flax import nnx
from diffbio.operators.variant import CNNVariantClassifier, CNNVariantClassifierConfig
from datarax.core.element_batch import Element

config = CNNVariantClassifierConfig(
    num_classes=3,
    input_height=100,
    input_width=221,
    num_channels=6,
)
classifier = CNNVariantClassifier(config, rngs=nnx.Rngs(42))

data = {"pileup_tensor": pileup}  # (n_positions, window_size, num_channels)
result = classifier.apply(Element(data)).data
predictions = result["predictions"]
```

### CNV Segmentation

```python
from diffbio.operators.variant import DifferentiableCNVSegmentation, CNVSegmentationConfig
from datarax.core.element_batch import Element

config = CNVSegmentationConfig(max_segments=100, hidden_dim=64)
cnv_seg = DifferentiableCNVSegmentation(config, rngs=nnx.Rngs(42))

data = {"log_ratios": log_ratios, "positions": positions}
result = cnv_seg.apply(Element(data)).data
copy_numbers = result["copy_numbers"]
```

### DeepVariant-style Pileup Images

```python
import jax.numpy as jnp
from diffbio.operators.variant import DeepVariantStylePileup, DeepVariantPileupConfig
from datarax.core.element_batch import Element

config = DeepVariantPileupConfig(
    window_size=101,
    max_reads=50,
    channels=(
        "base",
        "base_quality",
        "mapping_quality",
        "strand",
        "supports_variant",
        "differs_from_ref",
    ),
)
pileup = DeepVariantStylePileup(config)

# Prepare data
data = {
    "reads": reads,  # (num_reads, read_length, 4)
    "reference": reference,  # (window_size, 4)
    "base_qualities": qualities,  # (num_reads, read_length)
    "mapping_qualities": mapq,  # (num_reads,)
    "strands": strands,  # (num_reads,)
    "positions": positions,  # (num_reads,)
}

result = pileup.apply(Element(data)).data
pileup_image = result["pileup_image"]  # (50, 101, 9)
```

### Variant Quality Filtering

```python
from diffbio.operators.variant import SoftVariantQualityFilter, VariantQualityFilterConfig
from datarax.core.element_batch import Element

config = VariantQualityFilterConfig(
    n_components=3,
    n_features=4,
    threshold=0.5,
    temperature=1.0,
)
qf = SoftVariantQualityFilter(config, rngs=nnx.Rngs(42))

data = {"quality_scores": quality, "context_features": features}
result = qf.apply(Element(data)).data
filtered = result["filtered_quality"]
```
