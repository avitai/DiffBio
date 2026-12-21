# Changelog

All notable changes to DiffBio will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- CI: fix 9 `--no-sync` pre-commit hooks, parallelize `unit_tests` with `quality`, move `already_tested`/`coverage`/`security-audit` to venv-free `ubuntu-slim` with `uv 0.13.4` and `audit-lock@c085aa3ba397`, enforce Bandit `-ll`, and track `uv.lock` in `docs.yml`.

## [0.1.14] - 2026-12-14

### Changed

- Align exact sibling dependency pins to `calibrax==0.1.31`, `datarax==0.1.19`,
  `avitai-artifex==0.1.20`, and `opifex==0.2.22`.

## [0.1.13] - 2026-12-12

### Changed

- **Breaking.** Align exact sibling dependency pins to `substrax==0.1.45`, `calibrax==0.1.30`,
  `datarax==0.1.18`, `avitai-artifex==0.1.19`, and `opifex==0.2.21`.
- **Breaking.** Migrate all `OperatorModule.apply` implementations, pipelines, `OperatorOutput`,
  data sources, splitters, tests, examples, and docs to the `datarax 0.1.18` `Element` / `Batch`
  contract (`apply(self, element: Element, key=None, stats=None) -> Element`,
  `DataSourceModule.record_identity -> RecordIdentity.INDEXED`, `batch_ops.from_arrays`, and
  `CompositeOperatorModule(config, operators=...)`).
- **Breaking.** Adopt `avitai-artifex 0.1.19` call-time dropout across MLP and transformer
  operators (`MolecularPropertyPredictor`, `ADMETPredictor`, `VariantClassifier`,
  `DifferentiableAncestryEstimator`, `DifferentiableCRISPRScorer`,
  `DifferentiableSpectralSimilarity`, `DifferentiableMetagenomicBinner`,
  `ContextualEpigenomicsOperator`, `TransformerSequenceEncoder`, `SingleCellFoundationModel`,
  and `DifferentiableTransformerDenoiser`). `AncestryEstimatorConfig.dropout_rate`,
  `CRISPRScorerConfig.dropout_rate`, and `SpectralSimilarityConfig.dropout_rate` default to
  `0.0` and require `stochastic=True` with a `stream_name` when positive; their factories accept
  `stream_name`.
- Delegate `diffbio.core.soft_ops.autograd_safe` primitives (`safe_sqrt`, `safe_arcsin`,
  `safe_arccos`, `safe_divide`, `safe_norm`) to `substrax.math` and `SinkhornLayer` to
  `calibrax.metrics.functional.sinkhorn_plan` with implicit differentiation and optional
  `relative_regularization`.
- **Breaking.** The graph-attention layers (`GraphAttentionLayer`, `GraphAttentionBlock`,
  `GATv2Layer`, `GATv2Block`) hold no dropout key and take `rngs` at call time in place of
  `deterministic`; `.eval()` turns their dropout off. `GNNAssemblyNavigator` and
  `DifferentiableCellCommunication` draw that dropout from the record's key datarax passes to
  `apply`, so a batch trains under `jax.vmap` and `jax.lax.scan` where it raised
  `TraceContextError` before (#53). Their `dropout_rate` defaults to 0.0, and a positive rate
  needs `stochastic=True` and a `stream_name`: a config with a positive rate and
  `stochastic=False` is refused at construction. `DifferentiableCellCommunication`'s rate now
  applies in training; it was passed `deterministic=True` and never dropped out.
- **Breaking.** `MolecularPropertyPredictor`, `ADMETPredictor` and `AttentiveFP` draw their own
  dropout from the record's key datarax passes to `apply`: `build_optional_dropout(rate)` takes
  no `rngs` and builds a dropout that holds no key, and `graph_readout` takes `rngs` at call
  time. `AttentiveFP` with dropout now trains under `jax.vmap` and `jax.lax.scan` where it
  raised `TraceContextError` before (#53). A positive `dropout_rate` needs `stochastic=True` and
  a `stream_name`, refused at construction otherwise; `create_property_predictor`,
  `create_admet_predictor` and `create_attentive_fp` take `stream_name` for it.
- **Breaking.** `NeuralReadMapper` and `CNNVariantClassifier` draw their dropout from the record's
  key datarax passes to `apply`, so they train under `jax.vmap` and `jax.lax.scan` where they
  raised `TraceContextError` before. The mapper's `CrossAttentionLayer`, `TransformerBlock` and
  `compute_alignment_scores` take `rngs` in place of `deterministic`, and the classifier's
  `classify` takes `rngs`; `.eval()` turns dropout off. Dropout is off by default:
  `NeuralReadMapperConfig.dropout_rate`, `diffbio.constants.DEFAULT_DROPOUT_RATE` (read by
  `CNNVariantClassifierConfig` and `VariantClassifierConfig`) and
  `EnhancedVariantCallingPipelineConfig.cnn_dropout_rate` move from 0.1 to 0.0. A positive rate on
  `CNNVariantClassifierConfig` needs `stochastic=True` and a `stream_name`, refused at construction
  where it set them silently before; the enhanced pipeline sets them for its CNN.

## [0.1.12] - 2026-12-11

### Security

- The lock audit records temporary exceptions for three `orjson` advisories (PYSEC-2026-4403,
  PYSEC-2026-4405 and PYSEC-2026-4406). `orjson` is transitive through JAX-MD and has no
  fixed release. The lockfile and runtime are unchanged.
- `uv.lock` takes filelock 4.3.3 in place of 4.2.4. PyPI lists 30 advisories against 4.2.4, the
  first CVE-2026-144333 and the last CVE-2026-144405, all fixed by 4.3.0, and none against
  4.3.3. No other locked package changes.

### Fixed

- Lennard-Jones energy supports finite gradients for `sigma` and `epsilon` at nondegenerate
  configurations, with the same energies and position gradients.

### Changed

- **Breaking:** Molecular dynamics requires `diffbio[md]` and an explicit import from
  `diffbio.operators.molecular_dynamics`. The base installation omits JAX-MD.
- **Breaking:** Replace `cutoff` in molecular dynamics with `r_onset` and `r_cutoff`
  for both force fields and integrators. Lennard-Jones radii are in sigma units and Morse
  radii are in position units. Use `r_cutoff=None` for untruncated interactions or for the
  intrinsically compact soft sphere. Pass configuration and factory arguments following
  `epsilon` by keyword in the force-field API. Correcting the Lennard-Jones
  cutoff changes energies, forces, and trajectories when the former double
  scaling or default switch affected the calculation.
- The development setup installs the MD extra for local test collection.
  Morse integrators expose the same `alpha` parameter as force fields, and the
  Lennard-Jones paths preserve float64 configuration values when constructed
  in an x64 context.
- The sibling dependencies are pinned exactly, where each was a floor: `avitai-artifex==0.1.15`,
  `calibrax==0.1.24` (floor 0.1.17), `datarax==0.1.17`, `opifex==0.2.14` (floor 0.2.10) and
  `substrax==0.1.40` (floor 0.1.25). The lock moves flax 0.12.9 to 0.12.12 and scikit-learn
  1.8.0 to 1.9.1 with them.
- `.python-version` pins 3.12, the oldest Python the package supports, so `./setup.sh` and
  any uv command without `--python` build on it rather than on the newest interpreter
  installed (a free-threaded 3.14 on one development machine).
- No push to `main` builds the package on macOS any more. `macos.yml` builds it on `macos-15`
  nightly when `main` has moved since the last green night, and on demand, and the release
  checklist runs it on the release commit before the tag. The macOS runners queue for hours, so a
  push no longer waits on them.

## [0.1.11] - 2026-11-24

### Security

- `uv.lock` takes tornado 6.6.1, which carries the fix for CVE-2026-126347: an open redirect in
  `tornado.web.RedirectHandler`, reachable through three or more leading slashes where a URL
  template lets attacker-controlled input shape the destination. Affected versions are below
  6.6.1; the advisory was published 2026-11-12 with a CVSS 3.1 base score of 3.1, low. tornado is
  not a declared dependency -- it arrives transitively through the Jupyter stack in the `dev`
  extra -- so nothing here constructs a `RedirectHandler` and the lock was stale rather than the
  package exposed. The `Security` workflow's scheduled runs show that: the lock last audited
  clean on 2026-11-09, the advisory published on the 12th, and the first failure was the
  scheduled run of the 16th against an unchanged lock. Only tornado's version moved; the other
  349 resolved packages are unchanged.

### Added

- `soft_ops.max` and `soft_ops.argmax` take `where`, a boolean mask of the entries to reduce
  over. An excluded entry takes no part in the standardization and gets zero weight and zero
  gradient, as in `jax.nn.standardize(where=)` and `jax.nn.softmax(where=)`, so a padded axis
  gives the unpadded result. Supported for `mode="hard"` and for `method="softsort"` in smooth
  mode; the other methods and modes refuse it, since none has a masked form.
  `standardize_and_squash` and `proj_simplex` take the same mask.

### Changed

- **Breaking.** The graph readout pools node states by `mean` rather than `sum`, and the pooling
  is now a choice. `graph_sum_readout` becomes `graph_readout` with an `aggregation` argument,
  and `MolecularPropertyConfig`, `ADMETConfig` and `MolecularFingerprintConfig` each gain an
  `aggregation` field defaulting to `"mean"`, so every operator built with its defaults returns
  different numbers than before. Pass `aggregation="sum"` for the old behaviour; there is no shim
  and no deprecation period. The readout is the only route by which molecule size reaches a
  graph-level output -- the atom features carry no atom count and message passing is local, so on
  a constant node state a sum readout returns exactly the atom count -- which makes a sum readout
  extensive in molecule size and a mean readout intensive. The default follows chemprop's
  documented rule, mean for a property that does not depend on the number of atoms and sum for
  one that does, and Schweidtmann et al., *Computers and Chemical Engineering* 172 (2023) 108202,
  which reaches the same conclusion from the physics and adds that for a size-independent
  property the poolings should be compared rather than assumed. A downstream user measured a
  large size coupling in a predictor built on these defaults, which is what prompted the change;
  only the property-predictor path has a measurement behind it, and the other two operators take
  the documented default rather than a measured one. A graph with no unmasked atoms reads out as
  zeros rather than NaN, because the divisor is clamped as in chemprop's
  `sums / counts.clamp(min=1)` and jraph's `maximum(count, 1)`: `jnp.mean(..., where=)` divides
  by the mask's own sum but has no guard for an empty mask. `"max"` is not offered -- chemprop's
  registry has no max aggregation for graph readout, and this package's `scatter_aggregate`
  `"max"` is message aggregation, a different operation -- and neither are chemprop's `norm` or
  attentive readouts, which leave the output extensive or add parameters.
- Molecular graphs carry the AttentiveFP featurization (Xiong et al. 2019) as DGL-LifeSci's
  `AttentiveFPAtomFeaturizer` and `AttentiveFPBondFeaturizer` define it: 39 atom features and 10
  bond features, against 34 and 4 before. The new features are chirality and the CIP label,
  radical electrons, the elements As, Se, Te and At, SP3D2 hybridization, bond conjugation, ring
  membership and bond stereo. Formal charge is a signed count rather than a one-hot clipped to
  -2..2, and a degree above 5 or more than 4 hydrogens leaves its block all zero, as in the
  reference. Stereoisomers now get distinct graphs: on BBBP as MolNet supplies it, 12 molecules
  in 6 groups shared one graph, 2 of the groups with conflicting labels, and none do now.
  `DEFAULT_ATOM_FEATURES` and `DEFAULT_BOND_FEATURES` follow, so every operator built with its
  defaults takes the new graphs. `AtomFeatureConfig`, `DEFAULT_ATOM_CONFIG` and `ATOM_TYPES` are
  removed, and `get_atom_features` takes no configuration.
- `smiles_to_graph` and `batch_smiles_to_graphs` assemble each graph on the host with NumPy and
  convert it to JAX once per array. They built it with eager JAX operations, one array per atom
  and four scatter updates per bond, each copying the whole adjacency or edge-feature array. The
  arrays are unchanged: identical over all 1,640 BBBP molecules. The MolNet quick benchmark's
  fixture took 13.0 s and 13.4 s against 59.3 s and 60.8 s before, on one CPU.
- The test suite runs `gc.collect()` after GPU-marked tests only. The root conftest collected
  after every test, which walked a heap the JIT caches kept growing, and teardown was most of
  the core-and-misc shard's time; that shard took 7.4 minutes in its first run against a
  15.0-minute median. Peak memory rose by at most 0.06 GB in the directories measured.

### Fixed

- Every drug-discovery operator built with its defaults accepts `smiles_to_graph` output. The
  input widths defaulted to 4 atom and 4 bond features while the graph builder produces
  `DEFAULT_ATOM_FEATURES` and `DEFAULT_BOND_FEATURES`, so a default `MolecularPropertyConfig`,
  `ADMETConfig`, `MACCSKeysConfig`, `CircularFingerprintConfig`, `MolecularFingerprintConfig` or
  message-passing layer raised a shape error on a real molecule, and `AttentiveFPConfig`
  defaulted to the AttentiveFP paper's 39 and 10. Each default is now the featurizer's symbol,
  as chemprop derives its model width from its featurizer. `DEFAULT_BOND_FEATURES` is exported
  beside `DEFAULT_ATOM_FEATURES`.
- `batch_smiles_to_graphs` returns float32 arrays under JAX's x64 mode, as `smiles_to_graph`
  already did; it returned float64. An empty batch and a SMILES string with no atoms raise a
  `ValueError` that names the cause, instead of one from `max()` or `jnp.stack`.
- The MolNet BBBP benchmark's test set is the one `RandomSplitter` chooses. The splitter names
  molecules by source position, but the fingerprint rows skip molecules with a NaN label or a
  SMILES RDKit cannot parse, so after the first skipped molecule a position named another row:
  in quick mode 17 of the 25 test rows were other molecules. Train and test stayed disjoint.
  Quick mode also featurizes only the 200 molecules it keeps. The reported ROC-AUC values
  change.
- A padded molecule's differentiable circular and MACCS fingerprints equal its unpadded ones.
  Both zeroed the padding atoms' hidden states and then passed them through biased layers, so
  each padding atom entered the soft max over atoms with nonzero bits: ethanol and benzene padded
  to 13 atoms read up to 0.135 (circular) and 0.058 (MACCS) away from their unpadded
  fingerprints, and a DTI batch's encodings depended on its largest molecule. The readout now
  reduces over the real atoms only, through `soft_ops.max(..., where=node_mask)`.

## [0.1.10] - 2026-11-07

### Added

- `diffbio.losses.nb_log_prob`, the elementwise negative binomial log-probability
  `log NB(x | mu, theta)` that `NegativeBinomialLoss`, `DifferentiableNBGLM` and the nonzero
  counts of `zinb_negative_log_likelihood` are built on, with its closed-form partials in `mu`,
  `theta` and the counts. `NegativeBinomialLoss` is its negative mean.

### Fixed

- `NegativeBinomialLoss`, `DifferentiableNBGLM` and the nonzero counts of
  `zinb_negative_log_likelihood` keep float32 accuracy in their value and gradients (#36). They
  computed `gammaln(x + theta) - gammaln(theta) - gammaln(x + 1)` and differenced logarithms,
  terms of size ~7e7 at 5e6 counts where float32 resolves 4: 5.6 nats wrong at `(x, mu, theta) =
  (5e6, 5500001, 4)`, and a gradient in `mu` with no correct digit. The log-probability now
  follows Loader's saddle-point method ("Fast and Accurate Computation of Binomial
  Probabilities", 2002) through the identity `NB(x; theta, mu) = theta / (x + theta) * b(theta;
  x + theta, theta / (theta + mu))`, in `diffbio.losses._negative_binomial`: `n P` and `n Q` are
  each one product as R's `dnbinom_mu` forms them, the deviance is Welinder's `-x log1pmx((m -
  x) / x)` (R bug PR#15628), the Stirling remainder takes exact values at 1 and 2, and a zero
  count is `theta log(theta / (theta + mu))` through `log1p` of the small ratio. Its partials in
  `mu`, `theta` and the counts are closed forms in a `jax.custom_jvp`, each without a cancelling
  difference (derived in the module's docstring; at small integer counts and `theta` the
  `theta` partial is DLMF 5.5.2's harmonic sum), so a gradient evaluates none of the value's
  branches. Over nine sample sets of 868 points (counts 0 to 1e7 and non-integer counts, `mu`
  from 1e-6 to 1e9, `theta` from 1e-4 to 1e8; inputs whose condition number exceeds 2**12 left
  out), against mpmath, the worst float32 errors on CPU go from 1.9e8 to within 14.5 ULP in the
  value, 5.7e7 to 2.5 in `d/d mu`, 1.4e14 to 797.5 in `d/d theta` and 2.8e8 to 267 in `d/d x`,
  the last two limited by jax 0.11.1's float32 digamma. The bounds per sample set and platform
  are recorded in `tests/losses/test_count_likelihood_precision.py`, which measures them as jax's
  numerics tests do. `mpmath` joins the `test` extra for those references.
- `zinb_negative_log_likelihood` gives a zero count its zero-inflated likelihood
  `log(pi + (1 - pi) NB(0))`. Since `d2ce8643` the branch was chosen by
  `soft_ops.less(counts, eps, softness=0.01)`, a sigmoid centred on `eps` that weighs a count of
  exactly 0 at 0.50000024, so every zero count took the mean of the zero-inflated and the plain
  negative binomial terms. The counts are data, so the branch is now chosen exactly, as
  scvi-tools' `log_zinb_positive` does. The zero branch is computed as `log(1 - y)` with `y = (1 -
  pi)(1 - NB(0))` through Machler's `log1mexp` (`jax.nn.log1mexp`) twice, where `softplus(-pi +
  log NB(0)) - softplus(-pi)` cancelled once `NB(0)` neared one. Over 437 zero-count samples the
  worst float32 errors on CPU are 11.5 ULP in the value, 68.5 in `d/d log_rate` and 80.5 in
  `d/d log_theta`, with inputs whose `NB(0)` is subnormal in float32 left out.

### Changed

- Requires `calibrax>=0.1.17` and `substrax>=0.1.25`, the latest releases; calibrax 0.1.17
  requires that substrax, and the lock moves the two from 0.1.9 and 0.1.11. Four kinds of
  value DiffBio reports change with calibrax's fixes since 0.1.9:
  - `ExactAUROC` counts a tied positive-negative pair as half, the Mann-Whitney midrank
    convention (calibrax 0.1.17). For scores `0.5, 0.5, 0.2, 0.8` it read 1.0 or 0.75
    depending on the order of the tied records, and 1.0 when every score is tied; it reads
    0.875 and 0.5.
  - The clustering evaluation's `silhouette_score` and `calinski_harabasz_score` read labels as
    names (0.1.10): a clustering labelled with gaps, such as `{0, 2}`, no longer counts one
    cluster twice, and both match scikit-learn.
  - The batch-correction evaluation's `mmd` is Gretton et al.'s (2012) `MMD_b` (0.1.10), not
    the root of the clamped unbiased `MMD^2` estimate, so its value changes for every input.
  - `masked_value_loss`, `MaskedValueLoss` and `compute_chromatin_guidance_loss` pass a mask to
    `mse` or `mae`, which ignore a non-finite value at a masked-out position (0.1.15); they
    returned `NaN`, or for `mae` a wrong finite value.

  The softmax cross-entropy, `entropy` and the unmasked `mse` call sites are unchanged.
- The macOS jobs that pushes to `main` add to the package build run on `macos-15`.
  GitHub retires the `macos-14` image on 2026-11-02 (actions/runner-images#13518), and its
  scheduled brownouts already cancel jobs that ask for it.
- Requires `datarax>=0.1.17`, `avitai-artifex>=0.1.15` and `opifex>=0.2.10`, the latest
  releases; the lock moves those three from 0.1.13, 0.1.10 and 0.2.7, and BlackJAX, which
  artifex and opifex bring, from 1.5 to 1.7.1.
  - datarax 0.1.16 pads no batch and drops the `valid_mask` leaf, so an `OperatorModule` no
    longer carries one through, and an indexed source defines `get_records(indices)` in place
    of `get_batch_at`. DiffBio's sources define neither and read no `valid_mask`; the
    `eager_get_batch`, `eager_iter` and `eager_reset` helpers the AnnData source calls are
    unchanged. datarax 0.1.17 takes the checkpoint protocol from substrax.
  - artifex 0.1.11 to 0.1.15 change its trainer, data pipeline, checkpointing and sampling
    diagnostics, and opifex 0.2.8 to 0.2.10 its trainer, checkpoints, loaders, benchmarking,
    solvers and `lsmr`. The `MLP`, `CNN`, layers, losses, protein extension, physics, GradNorm,
    `randomized_svd` and neural-operator modules DiffBio imports are unchanged.
- Requires `datarax<0.1.18`. datarax's next release removes `eager_get_batch`, `eager_iter` and
  `eager_reset`, which `diffbio.sources` imports, so without the cap a fresh install would
  resolve it and fail at import. The lock already holds 0.1.17; the cap rises when DiffBio's
  sources move to datarax's new source contract.
- The Security job audits the lockfile through substrax's `audit-lock` action, pinned by commit.
  The previous step, `uv run --with pip-audit pip-audit --local`, audited the environment
  pip-audit ran in rather than DiffBio's lock. The action exports every extra the lock resolves
  and audits each export with a pinned pip-audit and a fresh advisory cache; bandit runs in its
  own step, after a failed audit too, and either failure fails the job.
- The lock moves mkdocs-material from 9.7.6 to 9.7.7 (PYSEC-2026-3864) and pymdown-extensions
  from 10.21.2 to 12.1 (PYSEC-2026-2999, PYSEC-2026-3609, PYSEC-2026-3654), both in the `docs`
  extra. The strict documentation build renders the same pages as before.

## [0.1.9] - 2026-09-18

### Changed

- Requires `substrax>=0.1.11`; the lock moves it from 0.1.10 and nothing else. 0.1.11 caps jax
  below 0.11.2, whose renamed `jax.experimental.hijax.HiPrimitive` flax 0.12.9 imports at
  module load; a resolver given `substrax>=0.1.10` keeps jax 0.11.2 and picks 0.1.10 instead,
  so a fresh install of DiffBio failed on `import diffbio` until the floor moved.
- CI: the build-verification, documentation and security workflows cancel the run a newer
  push supersedes, as the test workflow already did; a contract test holds every
  push-triggered workflow to it.
- Requires `datarax>=0.1.13`; the lock moves it from 0.1.11. DiffBio builds no datarax
  pipeline of its own; its `MemorySource` subclasses inherit datarax's per-epoch order
  cache, and a pipeline a caller builds over a DiffBio source now serves batches with a
  `valid_mask` leaf and settles the epoch's final batch through `drop_last`.
- Requires `substrax>=0.1.10`; the lock moves it from 0.1.9. DiffBio uses substrax's
  optimizer, RNG, runtime and device modules, which 0.1.10 leaves as they were; it does not
  checkpoint through substrax's store, whose format 0.1.10 rewrote.

## [0.1.8] - 2026-09-17

### Changed

- Requires `avitai-artifex>=0.1.10`, which removed its `reduce_loss` helper: the multi-omics VAE
  takes the batch mean of its per-sample reconstruction error directly, and the two batch-correction
  operators' reconstruction losses are calibrax's `mse`.

## [0.1.7] - 2026-09-17

### Changed

- The classification loss is calibrax's `softmax_cross_entropy(logits, labels)`; the joint and
  minibatch training pipelines, the single-cell compute-cost benchmark and the docs call it
  directly, and `diffbio.utils.training.cross_entropy_loss` is gone. The class count is the
  logits' last axis, and the calibrax loss takes `mask`, `weights` and `reduction`.
- Benchmark classification metrics come from calibrax: `accuracy` and per-class macro
  `f1_score` with `num_classes` set to one past the largest label seen, which keeps the
  previous macro-F1 semantics (a class absent from both label sets contributes an F1 of 0).
- The Lennard-Jones and single-cell compute-cost benchmarks time their steps through
  `calibrax.profiling.time_calls`, one synchronised sample per step: the compute-cost benchmark
  reports the median step time and the molecular-dynamics benchmark divides the timed step
  count by the sum of its samples.
- `masked_value_loss` and the chromatin-guidance loss reduce through calibrax's masked `mse` and
  `mae` (an all-zero mask gives `0`); `masked_value_loss` no longer takes `epsilon`.
- Requires calibrax 0.1.8.

### Fixed

- Five documentation examples had a `from substrax.optim import OptimizerConfig` line inserted
  inside the `from diffbio.utils.training import (...)` block; the blocks are valid Python again.

## [0.1.6] - 2026-09-17

### Changed

- No library code seeds its own randomness. The fifty-odd constructors and factories that
  built an `nnx.Rngs(0)` (or a `params=0, sample=1, dropout=2` set) when handed no `rngs`
  now require it, as do the fingerprint, similarity, sequence-encoder and RNA-fold factories;
  every parameter key drawn by hand comes through `substrax.rng.key_from`, which reads the
  named stream, then NNX's `default`, and raises `MissingRngStreamError` naming the operator
  when the `nnx.Rngs` holds neither. The transformer and contextual-epigenomics operators no
  longer fabricate a `dropout` stream from a fixed key when the caller's `Rngs` lacks one.
  `tests/test_no_literal_seeds.py` reads every module and fails on a seed literal, so the
  class cannot return.
- A random or stratified split, a k-fold split and a shuffled `IndexedViewSource` draw from
  `config.seed` when it is set and otherwise from the module's `split` or `shuffle` stream; a
  splitter or view with neither raises instead of permuting from seed 0.
- Randomness that belongs to the record follows the record's key. The Solo doublet scorer
  drew its pair-sampling and reparameterisation noise from the operator's stream and the cell
  annotator ignored the key it was handed; both now split the record's key and leave the
  stream untouched, and a stochastic operator's `apply` handed no key raises. The Langevin
  integrator is declared stochastic (stream `langevin`) and draws the thermostat's random
  forces from the record's key instead of a fixed seed.
- `VAENormalizer.batch_elbo_loss(counts, library_sizes, key=None)` computes the mean ELBO
  over a batch of cells with one epsilon key per cell, split outside `jax.vmap` from `key`
  or one draw of the `sample` stream, so a batched ELBO composes with `nnx.jit` and
  `nnx.grad`; `compute_elbo_loss` keeps its single-cell contract and takes an optional key.
- `combine_scalar_losses(losses, *, balancer)` takes the `GradNormBalancer` to combine
  through, or `None` to sum, and `LossBalancingMixin.compute_balanced_loss` builds the
  balancer from the operator's own `rngs` when `config.use_gradnorm` is set, instead of a
  fresh balancer from seed 0 on every call.
- `DifferentiableSecondaryStructure` builds its artifex bond-length and bond-angle
  constraint extensions once, in `__init__` from its own `rngs`, instead of rebuilding them
  from seed 0 inside every `apply`.
- `TrainingConfig` and `JointTrainingConfig` carry their optimizer as `optimizer`, a
  `substrax.optim.OptimizerConfig` (`default_training_optimizer()`: Adam at 1e-3 with a unit
  global-norm clip; the joint default is Adam at 1e-2), and `Trainer` and `fit_jointly` build
  through `substrax.optim.create_optimizer`; the `learning_rate` and `grad_clip_norm` fields
  and `create_optax_optimizer` are gone, and substrax refuses invalid values.
- `MiniBatchConfig` carries its optimizer as `optimizer`, a `substrax.optim.OptimizerConfig`
  (default: AdamW at 1e-2 with a unit global-norm clip), and `train_minibatch` builds it with
  `substrax.optim.create_optimizer`; the `learning_rate`, `weight_decay` and `grad_clip_norm`
  fields are gone, and substrax refuses their invalid values. The benchmark helper
  `create_benchmark_optimizer` takes the model first and builds through `substrax.optim`
  instead of opifex's removed factory.
- The test session merges its XLA flag into `XLA_FLAGS` by flag name through
  `substrax.runtime.merge_xla_flags`: a flag the caller exported, such as an emulated
  device count, survives, and a different value for the same flag raises instead of being
  replaced. It used to overwrite the variable.
- Requires `substrax>=0.1.9`, `datarax>=0.1.11`, `avitai-artifex>=0.1.9`, `opifex>=0.2.7`
  and `calibrax>=0.1.6`, the latest release of each; the lock holds them.

### Removed

- `diffbio.utils.nn_utils.ensure_rngs` and `get_rng_key`; operators require `rngs`, and keys
  come from `substrax.rng.key_from`.
- `diffbio.utils.training.create_optax_optimizer`; the trainer builds through
  `substrax.optim.create_optimizer` from `TrainingConfig.optimizer`.

## [0.1.5] - 2026-09-16

### Changed

- Requires `datarax>=0.1.10`; the lock moves datarax from 0.1.7 to 0.1.10 and, through it,
  substrax from 0.1.5 to 0.1.7. datarax hands `apply` the record's PRNG key as its fourth
  argument and no longer calls `generate_random_params`, so every operator names that
  argument `key`, the four `generate_random_params` methods are gone (the simulator splits
  its six keys inside `apply`; the doublet scorers and masked-gene operators use the key
  directly), and the operators that drew from a stored `Rngs` inside `apply` draw from the
  key instead: `EncoderDecoderOperator.reparameterize` takes the key (the VAE normalizer,
  ambient removal, multi-omics VAE and metagenomic binner pass the record's; `compute_elbo_loss`
  keeps the operator's `sample` stream), `ReadDownsampler` rounds from the key, and
  `StochasticGateSelector` draws its gate noise from it. A stochastic operator handed no key
  raises instead of drawing from a fixed seed; masking genes with `mask_ratio > 0` needs a
  key. `wrap_probabilistic` takes `rngs`, which the wrapper it builds requires.
- The `_unique_id` workaround in the drug-discovery operators is gone with the attribute it
  wrapped, as are the `cacheable` config fields nothing read and the cache argument of
  `eager_reset` on the AnnData source.

## [0.1.4] - 2026-09-16

### Added

- Public `diffbio.core.soft_ops.temperature_softmax` for small masked mixtures,
  with jointly evaluated temperature/score derivative coefficients, axis support,
  empty-mask semantics, and JAX/Flax NNX transformation regressions.
- Explicit numerical range and quadratic derivative-cost contracts. Existing
  smooth sorting and quantile kernels retain their current implementations.

### Fixed

- CI runs every test module. The unit-test shards named test directories one by one, so
  `tests/benchmarks`, `tests/reductions`, `tests/scripts` and the root-level test modules
  ran in no job. The general shard now runs `tests` minus what the other shards and the
  integration job own, `tests/benchmarks` has its own shard, and
  `tests/test_ci_shards.py` fails when a test module is left out. The `test` extra gains
  `pyyaml`, which that check reads.
- `./setup.sh` on Apple Silicon syncs a `metal` extra that was never declared, so it
  failed at `uv sync`; the extra is now declared (`jax-metal`, arm64 macOS only) and
  included in `all`. Its help named a `gpu` extra renamed `cuda12` in 0.1.1. A test
  checks that every extra `setup.sh` names is declared.
- CI no longer reports success for tests it did not run. The end-to-end and performance
  jobs selected tests by markers no test carries and passed on zero tests; they are
  removed, the unit shards deselect only what the runners cannot satisfy, and coverage
  combination fails without data. `tests/test_ci_shards.py` also fails when a marker is
  deselected by every job. The benchmarks shard installs the `benchmark` extra that the
  scib-metrics bridge tests import; the Lennard-Jones benchmark tests, whose 4,096-particle
  run takes over 300 s on a CPU runner, are marked `slow`; the positioning test names
  Substrax with the other siblings.
- The combined coverage floor is checked on pull requests too, not only on pushes to main,
  and coverage is no longer uploaded to Codecov: the upload was never read back, and
  coverage.py in the Test Coverage job is the gate. `tests/test_ci_coverage.py` checks both.

## [0.1.3] - 2026-09-09

### Changed

- `eager_iter`, `eager_get_batch` and `eager_reset` are imported from `datarax.sources`,
  their public home in datarax 0.1.7; the private `datarax.sources._eager_source_ops`
  path this package used is gone there, so the floor is `datarax>=0.1.7`.

## [0.1.2] - 2026-09-09

### Changed

- The sibling floors are datarax 0.1.6, avitai-artifex 0.1.5, opifex 0.2.2 and
  calibrax 0.1.5, and `substrax` joins the runtime dependencies and the ecosystem
  packages the runtime check verifies. The declared jax floor is 0.11.1 and the flax
  floor 0.12.9, what every lock already resolved. Python 3.13 is supported.
- `ProteinExtensionConfig` is imported from its home,
  `artifex.generative_models.core.configuration`.
- `scripts/verify_gpu_setup.py` reports the device identity substrax detects
  (platform, device kind, count, kinds) and `--require-gpu` reads the kind.
- `diffbio.__version__` is read from the installed distribution's metadata instead
  of a hand-maintained string, which had stayed at 0.1.0 through the 0.1.1 release.
- The four advanced example pages that built `nnx.Optimizer` without `wrt=` and
  called `update(grads)` now match flax 0.12: `wrt=nnx.Param` and
  `update(model, grads)`.
- Publishing uses PyPI trusted publishing (OIDC) and `twine check --strict`; the
  README installs from PyPI, with `setup.sh` for a source checkout.
- CI checks that `uv.lock` matches `pyproject.toml`; the ruff hooks no longer
  receive `uv.lock`, which `identify` classifies as TOML.

### Removed

- The direct `orbax-checkpoint` dependency (nothing in this package imports it; it
  stays a transitive dependency of the siblings).
- `scripts/generate_benchmark_plots.py` and the sixteen images it rendered under
  `docs/assets/images/benchmarks/`, which no page referenced, and the unused
  `annotate_heatmap` helper.

## [0.1.1] - 2026-08-30

### Changed

- **Requires Python 3.12 or later.** jax 0.11.0 dropped 3.11, and this release
  takes that jax line.
- **The `gpu` extra is renamed `cuda12`.** JAX names its own extras for the CUDA
  major version and publishes no `gpu` extra, and this package also ships
  `metal`, which is a GPU.
- Resolves to jax 0.11.1, jaxlib 0.11.1, flax 0.12.9, optax 0.2.8 and grain
  0.2.18, and raises the sibling floors to opifex 0.2.1, avitai-artifex 0.1.4,
  calibrax 0.1.2 and datarax 0.1.5.
- `flax>=0.12.1` and `optax>=0.2.8` are now required; below those, flax lacks
  `nnx.Variable.set_value` and optax sets a jax config option removed in 0.10,
  which takes out collection for the whole suite.
- `dm-haiku>=0.0.17` is constrained. It arrives through `jax-md`, and up to
  0.0.16 it binds `jax.core.DropVar` at import, which jax removed in 0.11.0.
- `datasets` is declared in the `benchmark` extra, where
  `benchmarks/crossmodality` uses it. It had been arriving transitively through
  the sibling packages, which now keep their heavy dependencies behind extras.

### Fixed

- `top_k_mask` stays inside the `[0, 1]` bound it documents. The isotonic solver
  could finish one float32 ULP outside it; the forward value is saturated onto
  the bound while the backward pass keeps the projection's own gradient, so the
  gradients are unchanged.
- Benchmark training constructs its optimizer through the shared Opifex boundary
  rather than calling `optax.adamw` directly, preserving the optimizer exactly.

## [0.1.0] - 2026-05-02

Initial public release of DiffBio: end-to-end differentiable bioinformatics
pipelines built on JAX, Flax NNX, and the Datarax / Artifex / Opifex /
Calibrax ecosystem.

### Added

- 40+ differentiable operators across alignment, variant calling, single-cell
  analysis, drug discovery, epigenomics, multi-omics, RNA structure, protein
  structure, molecular dynamics, foundation models, and preprocessing.
- Six end-to-end pipelines: `VariantCallingPipeline`,
  `EnhancedVariantCallingPipeline`, `SingleCellPipeline`,
  `DifferentialExpressionPipeline`, `PerturbationPipeline`, and
  `PreprocessingPipeline`.
- Soft-operations primitive layer (`diffbio.core.soft_ops`) with
  straight-through and gradient-replacement variants for use inside
  differentiable bioinformatics workflows.
- Dataset sources for FASTA, BAM, AnnData, MoleculeNet, and indexed views.
- Dataset splitters for random, stratified, scaffold, Tanimoto cluster, and
  sequence-identity splits.
- Loss functions for alignment, biological regularization, single-cell
  analysis, statistical models, and metric learning.
- Training utilities (`Trainer`, `TrainingConfig`, optimizer factories,
  synthetic data generation, gradient clipping).
- Documentation site: getting-started guides, user-guide, API reference,
  examples (basic / intermediate / advanced), and contributor guides.
- Benchmark suite under `benchmarks/` with tier-based runner
  (`run_all.py --tier ci|nightly|full`) and SOTA baseline comparisons across
  single-cell, alignment, RNA structure, protein, molecular dynamics, and
  statistical domains.
- CI/CD: sharded unit tests with `pytest-xdist`, integration / e2e /
  performance jobs, coverage aggregation, security scanning, build
  verification, and documentation deployment workflows.
