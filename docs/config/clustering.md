# Clustering

Clustering sections define how structures are grouped. The workflow task name
combines the clustering method and the selection method
(e.g. `ap_center`, `kmeans_window`).

---

## `ap`

[Affinity Propagation](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.AffinityPropagation.html)
clustering.

```ini
[ap]
feature_name            = acsf_pca
n_clusters              = 100
damping                 = 0.5
max_iter                = 200
convergence_iter        = 15
max_sampling_attempts   = 10
preference_range        = quantile
clusters_tol            = 5
max_ap_attempts         = 10
max_ap_workers          = 8
debug_mode              = False
```

`feature_name` : `str`.
: Key in `xtal.info` saving the feature vector (e.g. `acsf_pca`, `acsf`).

`n_clusters` : `int` | `float`.
: Target number of clusters. A float in (0, 1) is a fraction of the sample that AP is fitted on (the whole pool with `sample_fraction = 1.0`). An integer is the absolute number of clusters.

`sample_fraction` : `float` | default = `1.0`.
: Fraction of the pool that AP is fitted on, drawn at random with the run seed. Every other structure then gets the cluster of the nearest exemplar. A float `n_clusters` is a fraction of the sample.

`max_samples` : `int` | default = `None`.
: Size of the sample when the fit does not fit in memory. AP needs about 28 n² bytes per AP worker for n structures. Genarris compares this with the free memory of the node before the fit. If the memory is too small, it prints a warning and fits on `max_samples` random structures. With `None`, Genarris uses the largest sample that fits in 80 % of the free memory (about 30,000 structures on a 256 GB node with 8 AP workers). The key has no effect when the memory is sufficient.

`group_by_asu` : `bool` | default = `False`.
: If `True`, cluster the crystals of each ASU separately. `n_clusters`, `sample_fraction` and `max_samples` then apply to each ASU. The selection of the task (e.g. `center`, `score`) selects from every cluster of every ASU. It needs crystals from a `crystal_generation` task that follows `asu_generation`.

`damping` : `float` | default = `0.5`.
: Damping factor for AP (between 0.5 and 1.0).

`max_iter` : `int` | default = `200`.
: Maximum AP iterations.

`convergence_iter` : `int` | default = `15`.
: Iterations with no change before declaring convergence.

`max_sampling_attempts` : `int` | default = `10`.
: Outer iterations to adjust preference and reach `n_clusters`.

`preference_range` : `str` | `list[float]` | default = `quantile`.
: Initial preference range. available options are `quantile` and `mean-median`.

`clusters_tol` : `int` | `float` | default = `0.05`.
: Tolerance on the final cluster count. An integer is absolute; a float is relative to `n_clusters`.

`max_ap_attempts` : `int` | default = `10`.
: Maximum retries per AP worker when clustering fails to converge.

`max_ap_workers` : `int` | default = `8`.
: Maximum MPI ranks used as AP workers. Additional ranks wait.

`debug_mode` : `bool` | default = `False`.
: Print per-iteration AP diagnostics.

`ids_file` : `str` | default = `ids.dat`.
: Working file with the structure ids, in the task's `tmp/` directory.

`simmat_file` : `str` | default = `similarity_matrix.dat`.
: Working file with the similarity matrix (memory-mapped).

`feature_file` : `str` | default = `acsf.dat`.
: Working file with the feature vectors (memory-mapped).

---

## `kmeans`

[MiniBatchKMeans](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.MiniBatchKMeans.html)
clustering.

```ini
[kmeans]
feature_name    = acsf_pca
n_clusters      = 100
save_info       = False
```

`feature_name` : `str`.
: Key in `xtal.info` saving the feature vector (e.g. `acsf_pca`, `acsf`).

`n_clusters` : `int` | `float`.
: Target number of clusters. A float in (0, 1) is a fraction of the sample that k-means is fitted on (the whole pool with `sample_fraction = 1.0`). An integer is the absolute number of clusters.

`sample_fraction` : `float` | default = `1.0`.
: Fraction of the pool that k-means is fitted on, drawn at random with the run seed. Every structure then gets the cluster of the nearest centroid. A float `n_clusters` is a fraction of the sample. If the features of the sample need more than 80 % of the free memory of the node, Genarris prints a warning and fits on the largest sample that fits.

`group_by_asu` : `bool` | default = `False`.
: If `True`, cluster the crystals of each ASU separately, as in `[ap]`.

`save_info` : `bool` | default = `False`.
: Store per-structure distance to cluster center in `xtal.info`.
