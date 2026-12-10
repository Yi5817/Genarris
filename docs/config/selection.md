# Selection

A selection keeps part of the pool. After a clustering method it selects in
each cluster: `ap_center`, `ap_window`, `ap_score`, and the same with `kmeans`.
`window` and `score` also run alone as a task and then select from the whole
pool. Configure a selection under its own section name.

The Genarris 3.x key names `filter`, `cluster_name` and `n_structs_per_cluster`
still work in `[center]` and `[window]`.

---

## `center`

Selects one structure from each cluster.

```ini
[center]
energy_key      = None
```

`cluster_key` : `str` | default = `None`.
: Key in `xtal.info` containing the cluster label. `None` takes the
  clustering method of the task (e.g. `ap`, `kmeans`).

`energy_key` : `str` | default = `None`.
: Key in `xtal.info` holding an energy; the structure with the lowest value
  in each cluster is selected. `None` selects the exemplar identified during
  clustering.

---

## `window`

Selects the structures within an energy window above the lowest energy, in
each cluster or in the whole pool.

```ini
[window]
energy_key      = lbfgs_maceoff
energy_window   = 10.0
max_structs     = None
```

`cluster_key` : `str` | default = `None`.
: Key in `xtal.info` containing the cluster label. `None` takes the
  clustering method of the task; without one the whole pool is one cluster.

`energy_key` : `str`.
: Key in `xtal.info` holding the energy.

`energy_window` : `float`.
: Window width in kJ/mol above the lowest energy of the cluster.

`max_structs` : `int` | default = `None`.
: Maximum structures to keep per cluster, lowest energies first. `None`
  means no limit.

`z` : `int` | default = `None`.
: Number the energy is divided by before it is compared with the window.
  `None` takes `[master] z` for crystals and 1 for ASUs.

---

## `score`

Selects the structures of low energy and high density, in each cluster or in
the whole pool. The score of a structure is its position in the order of
energy (lowest first) plus its position in the order of density (highest
first); the structures with the lowest score are kept. Needs crystals.

```ini
[score]
energy_key      = uma
fraction        = 0.1
```

`cluster_key` : `str` | default = `None`.
: Key in `xtal.info` containing the cluster label. `None` takes the
  clustering method of the task; without one the whole pool is one cluster.

`energy_key` : `str`.
: Key in `xtal.info` holding the energy.

`fraction` : `float` | default = `0.1`.
: Fraction of each cluster to keep; at least one structure per cluster.
