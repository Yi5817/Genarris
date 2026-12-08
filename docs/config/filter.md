# Filter

Keeps or drops structures of the pool by name or by an `xtal.info` value, and
adds structures from files. Every key is optional; the filters are applied in
the order below.

```ini
[filter]
keep_names  = None
keep_file   = None
drop_names  = None
require     = None
add_path    = None
```

`keep_names` : `list[str]` | default = `None`.
: Names of the structures to keep; every other structure is dropped.

`keep_file` : `str` | default = `None`.
: Text file with one structure name per line to keep.

`drop_names` : `list[str]` | default = `None`.
: Names of the structures to drop.

`require` : `dict` | default = `None`.
: `xtal.info` key and value a structure must have, e.g.
  `{"bfgs_uma_converged": True}`.

`add_path` : `list[str]` | default = `None`.
: Files readable by `ase.io.read`, or `structures.json` files of other runs,
  whose structures are added to the pool.
