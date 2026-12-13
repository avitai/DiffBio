# RNA-seq Operators API

Differentiable operators for RNA-seq analysis including splicing PSI and motif discovery.

## SplicingPSI

::: diffbio.operators.rnaseq.splicing_psi.SplicingPSI
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - apply

## SplicingPSIConfig

::: diffbio.operators.rnaseq.splicing_psi.SplicingPSIConfig
    options:
      show_root_heading: true
      members: []

## DifferentiableMotifDiscovery

::: diffbio.operators.rnaseq.motif_discovery.DifferentiableMotifDiscovery
    options:
      show_root_heading: true
      show_source: false
      members:
        - __init__
        - apply

## MotifDiscoveryConfig

::: diffbio.operators.rnaseq.motif_discovery.MotifDiscoveryConfig
    options:
      show_root_heading: true
      members: []

## Usage Examples

### Splicing PSI Calculation

```python
from flax import nnx
from diffbio.operators.rnaseq import SplicingPSI, SplicingPSIConfig
from datarax.core.element_batch import Element

config = SplicingPSIConfig(temperature=1.0, pseudocount=1.0)
psi_calc = SplicingPSI(config, rngs=nnx.Rngs(42))

data = {
    "inclusion_counts": inclusion,
    "exclusion_counts": exclusion,
}
result = psi_calc.apply(Element(data)).data
psi_values = result["psi"]
```

### Motif Discovery

```python
from diffbio.operators.rnaseq import DifferentiableMotifDiscovery, MotifDiscoveryConfig
from datarax.core.element_batch import Element

config = MotifDiscoveryConfig(num_motifs=10, motif_width=8)
motif_finder = DifferentiableMotifDiscovery(config, rngs=nnx.Rngs(42))

data = {"sequences": sequences}  # (n_seqs, seq_len, alphabet_size)
result = motif_finder.apply(Element(data)).data
pwms = result["pwms"]
```
