# Changelog

## 0.2.0

### Breaking changes

- `df.vary(column(s), name=None, **tags)`: the column first and the name last, as RDataFrame `Vary` (was
  `vary(name, column, ...)`); a list of columns varies them together. `vary_branches` is removed: variations stored as
  branches are a loop over `vary([columns], name=syst, up=[...], down=[...])`.
- `compute()` lost `exact=`, `engine=`, `dense_fraction=` and `cutoff=`: one variation engine (fused), whose varied
  histograms equal a brute-force rerun up to the float summation order of the correction (~1e-15 relative); nominal
  results are unchanged bit for bit.
- `hep.nth(x, k)` without `fill` gives `None` where there is no k-th object (`ak.pad_none(x, k + 1)[:, k]`); a
  selection treats `None` as failing and histograms / sums skip it.
- ROOT files are read and written by akstream's own C++ (`akstream.root`), not uproot. Building from source needs the
  compression libraries libdeflate, zstd, liblzma and liblz4 (the wheels bundle them). The extensions use nanobind
  instead of pybind11.
- Linux only: wheels for x86_64 and aarch64 (no macOS wheels any more).
- `xrootd` (the XRootD Python package) is a dependency: `root://` uses its client (XRootD 5 or 6), the one an LCG view
  or a conda environment already has, or pip's wheel elsewhere; `AKSTREAM_XRDCL` selects another client.
- Tracing of `aks.apply` and fusion are on by default; an `aks.apply` whose function traces to lazy operations emits
  an `aks.ApplyWarning` (it adds nothing).

### Reading and writing

- Native C++ ROOT I/O: TTree reading (zlib via libdeflate, LZMA, LZ4, ZSTD; parallel decompression; mmap, `http://`,
  `root://`) and writing (`to_root`), `aks.root.open` / `aks.root.recreate`.
- TH1D / TH2D / TH3D / THnD written byte-identical to ROOT 6.40 and read back (`aks.root.Hist`).
- `aks.read_parquet` and `df.to_parquet` (pyarrow, the `[parquet]` extra).
- `aks.read_samples`: several samples in one frame, each with its own files, step and constants; results per sample;
  `aks.to_hist` as a dense view with dataset / variation axes.
- `read_root(timeout=30)` per request, and replica lists `files=[[url1, url2], ...]` with immediate failover
  (`aks.ReplicaMismatch` on differing entry counts).
- Varied `to_root` / `to_parquet` into one file, as RDataFrame Snapshot with `fIncludeVariations`.

### Columns and expressions

- Plain awkward and scikit-hep vector code on lazy columns (`ak.<function>`, `aks.zip` / `ak.zip(with_name=...)`,
  `v.deltaR(w)`).
- Awkward-style row selections (`mll[mll > 100]`) and object-level intermediates (`ak.flatten` / `ak.unflatten`).
- `aks.correction` (correctionlib, the same bits as a C++ `evaluate`), `aks.elementwise` (declared element-wise
  kernels, recomputed per row under variations), `hep.libm` (the C math library).
- 4-vectors with extra fields (`aks.p4(..., pdgId=, charge=)`), `hep.nth` of a collection, `aks.IntCategory` axes.
- C++ kernels for jagged gathers, `ak.argsort`, per-row sums / any / all / num; the C math library for the
  transcendental functions, so the results are the same bits on every CPU.

### Examples

- `examples/`: eight runnable scripts (quickstart, objects, systematics, samples, eager mode, snapshots, external
  functions, remote files) on NanoAOD-like files they write themselves; `tests/test_examples.py` runs them.

### Running and debugging

- `aks.explain(..., analyze=True)`: the plan of a `compute`, its opaque calls and what they cost.
- Eager mode, `aks.eager()` / `AKSTREAM_EAGER=1`: columns are computed when defined, on the first chunk, so errors
  raise on the defining line and reprs show values; `aks.value(x, variation=...)`. The graph and results are those of
  lazy mode.
- Variation engine: a direct pass for dense variations, bounded stacking for sparse ones; faster and less memory on
  analyses with many systematics.

### Fixes

- `aks.compute(..., df.report())`: a cutflow is filled in the same pass as the other results (it raised; read through
  `.value` alone it took a pass of its own).
- A variation whose alternative reads the column it replaces (`vary("Muon_pt", up="Muon_pt * 1.002")`) no longer
  loops forever in `compute(validate=...)` and in eager mode's `aks.value`: alternatives are computed from nominal
  values there too, as in the variation engine.
- `hep.libm` functions work with `workers > 1` (they could not be pickled).
- A result whose construction fails is no longer left booked on the dataset.
- `hep.flat` of a record raises a `TypeError` instead of a `RecursionError`.

## 0.1.0

First release.
