# Descriptor

Every descriptor is standardized after it is computed: each column is scaled to zero mean and unit variance over the whole pool, so clustering weighs all columns equally (new in 4.1).

## `acsf`

Atom-Centered Symmetry Functions (ACSF) descriptor from [DScribe](https://singroup.github.io/dscribe/latest/tutorials/descriptors/acsf.html).

```ini
[acsf]
r_cut        = 8.0
g2_params    = [[1, 1], [1, 2], [1, 3]]
g4_params    = [[1, 1, 1], [1, 2, 1], [1, 1, -1]]
pca          = True
n_components = 0.98
```

`r_cut` : `float`.
: The smooth cutoff value in angstroms.

`g2_params` : `list[list]` | default = `None`.
: A list of pairs of $\eta$ and $R_s$ parameters for $G^2$ functions.

`g3_params` : `list[list]` | default = `None`.
: A list of $\kappa$ parameters for $G^3$ functions.

`g4_params` : `list[list]` | default = `None`.
: A list of triplets of $\eta$, $\zeta$ and $\lambda$ parameters for $G^4$ functions.

```{note}
Check out the [`ACSF.__init__`](https://singroup.github.io/dscribe/latest/tutorials/descriptors/acsf.html#dscribe.descriptors.acsf.ACSF.__init__) for more details.
```

`vector_pooling` : `str` | default = `stats`.
: Pooling across atoms: `stats`, `mean`, `sum`, `max`, or `None` (per-atom vectors of the asymmetric unit, the default before 4.1). `stats` joins four vectors: the mean and the standard deviation over all atoms, then the same two weighted by atomic number.

`pca` : `bool` | default = `False`.
: Apply PCA compression to the ACSF vector. For a pool above 50,000 structures, the PCA model is fitted on a random sample of about 50,000 structures and then applied to all.

`n_components` : `float` | `int` | default = `None`.
: Number of components to keep. Only used when `pca` is `True`.

```{note}
Check out the [scikit-learn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) for more details.
```

---

## `uma_emb`

Embeddings of the [UMA](https://huggingface.co/facebook/UMA) model from Meta
FAIR: the L = 0 embedding of every atom from the model backbone (128 values
per atom for `uma-s-1p1`), pooled over the atoms. Requires GPU and the
`fairchem` extra.

```ini
[uma_emb]
model_name     = uma-s-1p1
vector_pooling = stats
```

`model_name` : `str` | default = `uma-s-1p1`.
: Pretrained model name. See [fairchem docs](https://fair-chem.github.io/quickstart/).

`task_name` : `str` | default = `omc`.
: The UMA task. See [fairchem docs](https://fair-chem.github.io/quickstart/#available-tasks).

`inference_settings` : `str` | `dict` | default = `None`.
: Speed and precision settings of fairchem. Either the name of a fairchem
  preset (`multigpu`, `high-precision`, `batch`, `traineval`, `nitro`,
  `default`) or the fields of a fairchem `InferenceSettings`, e.g.
  `{'tf32': True, 'merge_mole': True}`. `None` uses `multigpu`.
  `multigpu` is TF32 with merged MOLE experts and a compiled model: the
  fastest for a pool of one composition, energies repeat to a few meV per
  cell. `high-precision` is FP32. See the [fairchem docs](https://facebookresearch.github.io/fairchem/ase-calculator).

`batch_size` : `int` | default = `16`.
: Structures evaluated per forward pass on the GPU. Other ranks send their
  structures to the GPU ranks in batches of this size. A batch that does not
  fit in the GPU memory is split in two and retried.

`max_workers_per_gpu` : `int` | default = `1`.
: MPI ranks per node that share one GPU; the other ranks feed them structures.

`vector_pooling` : `str` | default = `stats`.
: Pooling across atoms: `stats`, `mean`, `sum` or `max`. `stats` joins four vectors: the mean and the standard deviation over all atoms, then the same two weighted by atomic number (512 values for `uma-s-1p1`).

`pca` : `bool` | default = `False`.
: Apply PCA compression to the pooled vector, as for `acsf`. The result is saved as `uma_emb_pca`.

`n_components` : `float` | `int` | default = `None`.
: Number of components to keep. Only used when `pca` is `True`.
