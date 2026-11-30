# akstream API

akstream reads ROOT trees with its own C++ reader (`akstream.root`), chunk by chunk, and evaluates lazy column expressions on them. One pass over the
files fills every booked result; systematic variations are evaluated only on the rows they change. The interface
mixes three styles that all build the same lazy graph:

* **RDataFrame**: `define`, `filter(name=)`, `vary`, `hist`, `report`, C++ expression strings;
* **pandas**: `df["x"] = ...`, `df[mask]`;
* **awkward**: collections (`df.Jet.pt`), `aks.<any awkward function>`, field-wise operations.

```python
import numpy as np
import akstream as aks
from akstream import hep

df = aks.read_root("skims/*.root", "Events", step=500_000)
df.vary(("Jet", "pt"), up="Jet_pt_jes_up", down="Jet_pt_jes_down", name="jes")
df["Jet"] = df.Jet[(df.Jet.pt > 25) & (abs(df.Jet.eta) < 4.7)]
df["Jet"] = df.Jet[aks.argsort(df.Jet.pt)[:, ::-1]]
df["ht"] = aks.sum(df.Jet.pt, axis=1)
_, i1, i2, mjj, detajj = hep.max_mass_pair(df.Jet)
df["mjj"] = mjj
vbf = df.filter("mjj > 400 && ht > 100", name="VBF")
h = aks.varied(vbf.hist("mjj", (40, 0, 4000), weight="genWeight"))
print(h.value)            # {"nominal": Hist, "jes:up": Hist, "jes:down": Hist}
print(vbf.report())       # cutflow
```

Runnable examples of everything below, on files they make themselves: [examples/](../examples/README.md).
Install: `pip install akstream` (Linux; see the [README](../README.md) for `root://`, LCG views and building from
source).

Contents: [Reading](#reading) ([several samples](#several-samples)) · [Columns](#columns-and-expressions) ·
[Collections](#collections) · [Selections](#selections) · [Variations](#variations) · [Results](#results) ·
[ROOT files](#root-files-akstreamroot) · [Running](#running) · [Debugging: eager mode](#debugging-eager-mode) ·
[External functions](#external-functions-correctionlib-kernels-onnx) · [Explaining a plan](#explaining-a-plan) ·
[Escape hatch: `aks.apply`](#escape-hatch-aksapply) · [4-vectors](#4-vectors-akstreamvector) ·
[HEP kernels](#hep-kernels-akstreamhep) · [RDataFrame compatibility](#reproducing-rdataframe-bit-for-bit) ·
[Rules](#rules) · [Not supported yet](#not-supported-yet)

---

## Reading

```python
aks.read_root(files, tree="Events", step=200_000, entry_start=0, entry_stop=None, threads=0, friends=None,
              rdf_compatible=False, remote_strategy=0, retries=3, retry_delay=10.0, timeout=30.0) -> Frame
```

| argument | |
|---|---|
| `files` | a path, a glob, a list of them, or `"file.root:tree"`; an entry that is itself a list holds replicas of one file (see [below](#replicas)) |
| `step` | entries per chunk: memory scales with it (a few hundred thousand is typical) |
| `entry_start`, `entry_stop` | entry range (applied when there is a single file) |
| `threads` | decompression threads per process (0: the calling thread) |
| `friends` | `{tree name: files}` friend trees (as `TTree::AddFriend`): one file per main file, same order, same entries; their branches become columns. `aks.Friend(files, match={"gj_event": "event"})` also checks, on every chunk, that the friend branch equals the main-tree branch |
| `rdf_compatible` | evaluate as C++ / RDataFrame does (see [below](#reproducing-rdataframe-bit-for-bit)) |
| `remote_strategy`, `retries`, `retry_delay` | what to do with chunks that cannot be read (see [below](#unreadable-chunks-remote-files)) |
| `timeout` | seconds per request to the file server (see [below](#timeout)); `None`: no limit (XRootD's own for `root://`) |

`root://` files are read with the XRootD client of the `xrootd` Python package (installed with akstream, or the one of
an LCG view or a conda environment): one already loaded in the process (by ROOT or uproot) is used as is, and
`AKSTREAM_XRDCL=/path/to/libXrdCl.so.N` selects another. XRootD 5 and 6 are supported.

Only the branches that the booked results need are read. `df.branches`, `df.dtypes` and `df.collections` describe
the tree; `df.entry` is the entry number in its file (`rdfentry_`).

### Unreadable chunks (remote files)

A chunk can fail to read (an xrootd timeout, a broken basket), or a file to open. `remote_strategy` decides
(after every [replica](#replicas) of the file was tried):

| | |
|---|---|
| `0` / `"raise"` (default) | raise at the first failure |
| `1` / `"skip"` | warn, skip the chunk (or the file), go on |
| `2` / `"retry"` | warn, go on with the other chunks, then retry the failed ones: `retries` rounds, `retry_delay` seconds apart (files that cannot be opened are retried at once); still failing: skipped |

After the run, `aks.last_failed` lists the skipped chunks as records `{"file", "start", "stop", "error", "tree",
"friends", "match"}` (`stop` None: the whole file, it could not be opened); `aks.last_stats["failed_chunks"]` counts
them. The records survive JSON, and a list of them is a valid `files` argument: a frame over exactly those chunks,
with the same friends. The results of a run with skipped chunks are those of the chunks that were read, so the two
runs add up:

```python
df = aks.read_root(files, remote_strategy="retry", retry_delay=30)
h = df.hist("mll", (80, 70, 150), weight="genWeight")
aks.compute(h, workers=8)
json.dump(aks.last_failed, open("failed.json", "w"))           # if not empty
...                                                             # later
df2 = aks.read_root(json.load(open("failed.json")))
h2 = df2.hist("mll", (80, 70, 150), weight="genWeight")         # the same booking
total = h.value + h2.value
```

Notes: with `"retry"`, the rows of a retried chunk come after the others in `to_root` / `collect`; a chunk is read
before it is processed, so a failure never leaves a chunk half-filled (the exception: a branch read lazily in the
middle of a chunk, which is read in bulk from the second chunk on, raises); a skipped chunk of data is missing
luminosity, so check `aks.last_failed` before using the result.

### Timeout

Every file is opened with `timeout=30` seconds (`read_root(timeout=...)`, `read_samples(timeout=...)`), so that a
server that stops answering raises, and `remote_strategy` applies, instead of hanging: without one, an XRootD request
waits for the client's own limit, 30 minutes. The limit is per request (an open, a stat, one vector read), not per
chunk (for `root://` whole seconds, rounded up: the XRootD client takes an int): over a slow link with large chunks a single vector
read can take longer, so raise it there. A timed-out read
carries the hint in its error (and in the records). `timeout=None` sets no limit.

### Replicas

An entry of `files` that is a list holds alternative URLs of one file (the CMS filesets list several per file):

```python
files = [["root://cmsdcadisk.fnal.gov//store/.../a.root", "root://eoscms.cern.ch//store/.../a.root"], ...]
df = aks.read_root(files, remote_strategy="retry")
```

The first URL names the file everywhere (records, samples, friends, output parts). A failed open or read moves on to
the next replica at once (no `retry_delay`), and a replica that works stays in use for the later chunks of that
process; a chunk fails, and `remote_strategy` applies, only when every replica failed (`retry` rounds go through them
again). The records keep the list (`"replicas"`), so `read_root(aks.last_failed)` tries them all again. Replicas must
be identical: one with another number of entries than the one counted first raises `aks.ReplicaMismatch`, whatever
the strategy. Lists of replicas work in `read_samples` files and in friends too; glob patterns are not expanded in
them.

### Several samples

`aks.read_samples(samples, tree="Events", step=200_000, threads=0, rdf_compatible=False,
remote_strategy=0, retries=3, retry_delay=10.0, timeout=30.0)` is one frame over several samples:

```python
df = aks.read_samples({
    "DY":   {"files": "skims/DY_*.root", "xs": 6077.0, "is_data": False},
    "EWKZ": {"files": [...], "xs": 1.2, "step": 100_000, "is_data": False},
    "data": {"files": [...], "genWeight": 1.0, "is_data": True},   # a constant standing in for a missing branch
})
df["weight"] = df.genWeight * df.xs / df.sum("genWeight")     # per sample, see below
histos = df.hists({"mll": (80, 70, 150)}, weight="weight")
histos["mll"].value["DY"]                     # a hist.Hist; with aks.varied: histos["mll"].value["DY"]["jes:up"]
```

- Each sample: `files` (path, glob, list), optional `tree` and `step`; every other key is a constant column with one
  value per sample (numbers, booleans). `df.sample` is the sample of each row (`df.sample == "DY"`). A chunk never mixes
  samples.
- A branch missing from a sample's files is an error when that sample's chunks need it, even if a selection then drops
  their rows (it is read for the whole chunk): give it as a constant of that sample (`"genWeight": 1.0` for data).
- Results are per sample: histograms, sums, counts, group sums, cutflows (`{sample: value}`; every sample, also without
  rows). A variation runs only on the samples whose files have the branches its alternatives read: the others have only
  `"nominal"` (`aks.to_hist` uses that sample's nominal for them). `collect` / `peek` are over every sample (add the
  `sample` column); `to_root` / `to_parquet` write one file with a `sample` column, or one per sample with `{sample}` in
  the path.
- Memory: per (sample, variation) only what exists. If you ever want one hist with sample / variation axes (dense),
  `aks.to_hist(histos["mll"].value)` builds it from the dictionary.
- Every sample runs the same graph: a part of the analysis for some samples only (a DY reweighting, signal theory
  uncertainties, nothing generator-level for data) is computed for all of them (`aks.where(df.is_dy, w_dy, 1.0)`
  evaluates `w_dy` on data too). When samples differ like that, build one frame per sample instead, with Python `if`s
  on what the sample is, so that each graph has only its own columns and reads only its own branches, and call
  `compute` once per sample, as one job per dataset ([examples/04_samples.py](../examples/04_samples.py) shows both).

**Sums inside expressions** (`df.genWeight / df.sum("genWeight")`, `df.count()`; per sample with `read_samples`):
a sum is known only at the end of a pass, so
- when it only multiplies or divides histogram / sum weights, the pass fills with 1 in its place and each histogram is
  scaled at the end (`sumw * s`, `sumw2 * s^2`): one pass, the sum and the histograms over exactly the same chunks;
- anywhere else (a selection, a histogram axis, a written column, a non-linear expression), it is computed in a pass of
  its own before, with a RuntimeWarning naming the use. With `remote_strategy="skip"` the two passes may then read
  different chunks.
A sum computed before (`s.value`) is a plain constant. Sums of unskimmed files give the generated sum of weights.

**Parquet files**: `aks.read_parquet(files, step=200_000, entry_start=0, entry_stop=None, threads=0,
rdf_compatible=False)` reads flat ntuples: one row per entry, columns of numbers, booleans or lists of them (NanoAOD
style `nJet`, `Jet_pt`, `Jet_eta`, ...: collections as in `read_root`). Only the columns the results need are read;
chunks need not align with the row groups (a row group is decoded once); parquet nulls come as option types (None).
Other columns (strings, nested records or lists) are skipped with a warning. Friends and `remote_strategy` are
ROOT-only. Needs pyarrow (`pip install akstream[parquet]`).

**Arrays in memory**: `aks.from_arrays(data, step=200_000, rdf_compatible=False)` is a frame over a dict
`{name: array}` (numpy, or awkward for lists), an awkward record array, or a pandas DataFrame, one entry per row.
Record fields become `name_field` columns, so a table from `df.to_awkward(["mll", "Jet"])` comes back with its `Jet`
collection. Everything works as on a file: selections, variations, histograms, `to_root`, workers.

```python
small = aks.from_arrays(sel.to_awkward(["mll", "ht", "Jet"]))     # continue on a selected table
t = aks.from_arrays(pandas_df)                                      # from pandas (one row per event)
```

## Columns and expressions

A column is lazy: an `Expr`. Nothing is read or computed until a result is requested.

```python
df.mll                        # a branch or a defined column
df["mll"]                     # the same
df["ratio"] = df.mu2_pt / df.mu1_pt               # pandas-style, in place
df2 = df.define("ratio", "mu2_pt / mu1_pt")       # RDataFrame-style, a new frame
df2 = df.define(ratio="mu2_pt / mu1_pt", one=1.0) # several at once
df["w"] = 1.0                                     # a constant column
```

Available on columns:

* Python operators (`+ - * / // % ** & | ^ ~ < <= == != > >=`, `abs`); `and` / `or` / `not` cannot be overloaded:
  use `& | ~` (in expression strings they are translated);
* numpy ufuncs: `np.sqrt(e)`, `np.cos(e)`, ...;
* row-local numpy functions: `np.where`, `np.clip`, `np.select`, `np.isnan`, `np.maximum`, `np.minimum`, `np.stack`
  (`axis=1`), `np.digitize`, `np.interp`, `np.full_like`, ...;
* every awkward function, lazily: `aks.sum(x, axis=1)`, `aks.num`, `aks.argsort`, `aks.local_index`, `aks.pad_none`,
  `aks.fill_none`, `aks.firsts`, `aks.where`, `aks.combinations`, ...; plain `ak.sum(x, axis=1)`, `ak.zip(...)`, ...
  given lazy columns are the same lazy calls (awkward's `__awkward_function__` dispatch), so awkward code runs as it is;
* records with a behavior: `ak.zip({...}, with_name="Momentum4D")` (or `aks.zip`, or `vector.zip`) is a lazy column
  of scikit-hep vector records: their properties (`v.mass`, `v.px`, `v.rapidity`), methods (`v.deltaR(w)`,
  `v.boost_p4(w)`), `v1 + v2`, `v[v.pt > 30]` and `ak.combinations(v, 2)` are lazy too (vector is registered in the
  worker processes); akstream's own `aks.p4` (below) is faster and follows ROOT's arithmetic;
* `e.astype(np.float32)`, indexing `e[:, 0]`, `e[:, ::-1]`, `e[mask]`, attribute access on records / 4-vectors
  (`e.mass`) and method calls (`e.deltaR(f)`), `e["field"]` on dict-valued columns;
* `e[mask]` with **one boolean per row** selects rows, as in awkward (`mll[mll > 100]`, `jets[ak.num(jets) >= 2]`):
  the same rows as `df[mask]` (columns of both combine), and a result booked on the frame with such a column is
  filled on those rows (`df.hist(df.mll[m], weight=df.genWeight)` takes the weight there). A jagged mask keeps
  objects, as before. Which one it is comes from the types (the expression evaluated on empty inputs at booking time);
* `ak.flatten(x)` (the objects of every row one after the other) as an intermediate that comes back to rows:
  `ak.unflatten(f(ak.flatten(x)), ak.num(x, axis=1))`; under a variation it is recomputed with its row inputs on the
  changed rows. It cannot be selected or booked itself (book the jagged column: it fills one entry per object), and
  `ak.flatten(x[ak.argmax(y, axis=1, keepdims=True)])` / `ak.flatten(ak.pad_none(x, 1, clip=True))` are one value per
  row (row columns);
* `ak.broadcast_arrays(a, b)`, `ak.broadcast_fields`, `ak.unzip`: a tuple of lazy columns.

Not row-local, so not expressions: totals (`ak.sum(x, axis=None)`: `df.sum`), single rows or row ranges (`x[3]`,
`x[10:20]`: `df.head`, `df.peek`), and an object-level array as the final value (`ak.ravel(x)`).

**Expression strings** (in `define`, `filter`, `eval`, `hist`, weights, `vary`) accept Python or C++ syntax:
`&&`, `||`, `!`, `true` / `false`, `std::abs(x)`, and the conditional `c ? a : b` (nested, inside brackets and
function arguments). Names resolve to columns; `abs`, `min`, `max`, `sqrt`, `where`, `np`, `ak`, `aks` are available;
`df.eval(expr, local={...})` adds names.

```python
df["reg"] = df.eval("mll > 120 ? 1 : (mll > 90 && njet >= 2 ? 2 : 0)")
df.filter("110 < mll < 150 and njet >= 2")    # Python syntax too; chained comparisons work
```

`df.peek(expr, n=1000)` computes an expression now, on the first `n` entries of the input (the selections apply after,
so a selected frame gives fewer rows); `df.head(n, columns)` returns its rows among the first `n` entries.

## Collections

A collection is the set of jagged branches `X_<field>` sharing a prefix `X` (NanoAOD naming: `Jet_pt`, `Jet_eta`,
...), with the counter `nX` when the tree has one. `df.Jet` is an awkward-like record view of those columns:

```python
df.Jet.pt            # the column Jet_pt (also df.Jet["pt"], df["Jet", "pt"], df["Jet_pt"])
df.Jet.fields        # ["pt", "eta", ...]
```

**Fields are columns**: these three are the same assignment, and every one of them is what `df.Jet.pt` returns
afterwards.

```python
df.Jet["pt_raw"] = df.Jet.pt * (1 - df.Jet.rawFactor)
df["Jet", "pt_raw"] = ...
df["Jet_pt_raw"] = ...
```

A scalar, or one value per event, is broadcast to the objects; a jagged value must have the collection's object
counts (checked when it is computed, with an error naming the field):

```python
df.Jet["is_data"] = False
df.Jet["genpt"] = np.float32(-1)       # the scalar's dtype is kept: float32 here
df.Jet["w"] = df.genWeight             # every jet of the event gets the event's value
df.Jet["genpt"] = df.GenJetMatch.pt    # a friend's per-jet branch: counts checked
```

**Replacing the collection** selects / reorders every field at once (and updates `nX`):

```python
df["Jet"] = df.Jet[df.Jet.pt > 25]                    # jagged boolean mask
df["Jet"] = df.Jet[aks.argsort(df.Jet.pt)[:, ::-1]]   # jagged integer index (here: sort by decreasing pt)
df["goodJet"] = df.Jet[df.Jet.good]                   # a new collection goodJet_*
```

Only the fields used downstream are ever computed: a collection with 150 fields costs what its used fields cost.

**Other collection operations**

```python
jets = df.Jet[df.Jet.pt > 30]          # a selected collection (not assigned): a value like any other
jets[["pt", "eta"]]                    # a subset of fields
lead = aks.fill_none(aks.pad_none(df.Jet, 2, clip=True), 0.0)   # field-wise awkward functions
lead[:, 0].pt, lead[:, 1].eta          # one object per event
df.Jet.p4                              # 4-vectors from pt, eta, phi, mass
aks.zip({"pt": a, "eta": b})           # a collection from columns
```

The awkward functions applied field by field to a collection are `pad_none`, `fill_none`, `firsts`, `singletons`,
`drop_none`, `mask`, `is_none`, `values_astype`; any other awkward function receives the zipped record array.

## Selections

```python
z = df.filter("mll > 70 && mll < 110", name="Z window")     # a named filter: a line of the cutflow
z = df[(df.mll > 70) & (df.mll < 110)]                       # the same, pandas-style
```

A selection is a new frame: every column of its parent is available on it (taken on its rows when used). Columns
assigned on a frame after a selection was made from it are not seen by the selection (as a pandas copy). A result
must use the columns of the frame it is booked on; mixing columns of different selections is an error.

## Variations

```python
df.vary("w", up="genWeight * pu_up", down=df.genWeight * df.pu_down, name="pu")   # any tag names, not only up / down
df.vary(["Jet_pt", "Jet_mass"], up=["Jet_pt_jer_up", "Jet_mass_jer_up"],          # columns varied together:
        down=["Jet_pt_jer_down", "Jet_mass_jer_down"], name="jer")                 # one alternative per column
```

* The order is RDataFrame's `Vary(columns, expression, tags, variationName)`: the column(s) first, the name last. A
  variation is called `"<name>:<tag>"` (`"jes:up"`). `name` defaults to the column name for one column (as in
  RDataFrame) and is required for a list. Registering the same `name:tag` on a column again with a different
  alternative is an error.
* `column` is a column name, a collection field `("Jet", "pt")`, or a list of them; an `alternative` is a branch /
  column name, an expression string, or a lazy column (a list of them, in the order of the columns, for a list).
* A varied **branch** varies wherever it is read. A varied **defined column** varies from that point on (it gets a
  node of its own, so an identical expression elsewhere is not affected).
* Everything downstream of a varied column follows: selections, sorts, collection replacements, results. Declare the
  variations of the branches **before** you select or sort the collection: `df["Jet"] = df.Jet[df.Jet.pt > 25]`
  written before `df.vary(("Jet", "pt"), ...)` selects with the nominal pt (as RDataFrame's `Vary` acts on the
  column as defined so far). Varied branches such as `Jet_pt_jes_up` are fields of the collection, so they are
  selected along with it.
* An alternative is computed from nominal values: `vary("Muon_pt", up="Muon_pt * 1.002")` scales the nominal pt
  (as RDataFrame's `Vary`), also in `compute(validate=...)`'s full recomputation and in eager mode's `aks.value`.
* `aks.varied(result)` makes a result's value a dict `{"nominal": ..., "<variation>": ...}` with every variation that
  affects it (or `aks.varied(result, ["jes:up"])`).

Evaluation: per chunk, each variation is recomputed only on the rows where it changes something (see
[internals](internals.md)). A variation that moves every row (a weight, a muon scale) costs about one nominal pass.

## Results

| | value |
|---|---|
| `df.hist(x, bins, range=, weight=, name=)` | `hist.Hist` with Weight storage. `x`: a column or an expression string; a jagged `x` fills one entry per object. `bins`: `(n, lo, hi)`, a list of edges, `aks.Regular(n, lo, hi)`, `aks.Variable(edges)`, `aks.IntCategory([0, 1, 2])`, or a `hist` Regular / Variable / IntCategory axis; or `bins=n, range=(lo, hi)`. An IntCategory axis needs an integer (or bool) column (a float one is refused, as boost-histogram); values that are not a category go to its overflow bin |
| `df.hist([x, y, z], axes=[...], weight=)` | an n-dimensional histogram, one axis per column (each in any of the forms above), e.g. `axes=[(80, 70, 150), [0, 1, 2, 5], aks.IntCategory([0, 1, 2])]`; per-event columns are repeated for each object of a jagged one |
| `df.hists({name: binning or (column, binning)}, weight=, varied=)` | `{name: result}` |
| `df.sum(column, weight=)` | a float: the sum of `column` (weighted), or of `weight` alone: `df.sum("weight")` is the sum of weights |
| `df.count()` | the number of rows (entries passing the selections) |
| `df.groupby(key).sum(column, weight=)`, `.count()` | `{key value: total}` |
| `df.report(weight=)` | cutflow `[(filter name, entries, efficiency vs previous, cumulative efficiency)]` (sums of weights with `weight=`); `print(report)` shows a table; filled in the same pass as the results it is given to `compute` with |
| `df.collect(columns)` | an awkward record array (or `df[["a", "b"]].collect()`) |
| `df.to_root(path, columns, tree="Events", compression=)` | writes a TTree with `akstream.root` (compression: `"zstd:5"`, `("lz4", 4)`, `505`; default zlib 1); value `{"files": [...], "entries": n}`. Collections are written as `nX` + `X_<field>`; `("Jet", ["pt", "eta"])` writes a collection with only those fields |
| `df.to_parquet(path, columns, row_group_entries=200_000, compression="auto", counters=True)` | the same rows and columns as `to_root`, written with pyarrow as a flat parquet file: plain columns as they are, a collection as `nX` (int32; `counters=False`: none) + `X_<field>` lists, one row group per `row_group_entries` rows; `aks.varied` as for `to_root` |
| `aks.varied(df.to_root("out.root", cols))` | one file for every variation (as RDataFrame's Snapshot with `fIncludeVariations`, ROOT 6.40): the rows the selection keeps in the nominal or in at least one variation, in entry order. `col` is the nominal value on every row (also where only a variation selects it; a nominal value that cannot be computed there, e.g. `jets[:, 1]` with one nominal jet, is written as 0 with a warning). `col__<v>` (`"jes:up"` -> `col__jes_up`; a collection `X`: `nX__jes_up`, `X_<field>__jes_up`) only where variation v can change `col`: its value where v selects the row, 0 / empty elsewhere. `passed`: the nominal selection keeps the row; `passed__<v>` only for the variations that can change the selection (for the others it is `passed`). Read back, `X_<field>__<v>` form the collection `X__<v>`. The same with `to_parquet` |
| `aks.varied(df.to_root("out/{tag}/f.root", cols))` | one file per variation in the same pass: `{variation}`, `{group}` and `{tag}` in the path (`"jet:jes_up"` -> group `jet`, tag `jes_up`; nominal = `"nominal"`) |

### Conversions

Computed when called (every selected row in memory, as `collect`), the inverse of `aks.from_arrays`:

| | |
|---|---|
| `df.to_awkward(columns)` | an awkward record array; a collection (`"Jet"`) is a field of jagged records |
| `df.to_numpy(columns, dtype=None)` | a 2-d array, rows x columns in the given order (per-row columns only; the common dtype, or `dtype`) |
| `df.to_pandas(columns)` | a pandas DataFrame, one row per row of the frame; with jagged columns, awkward's `ak.to_dataframe` layout (one row per object, `(entry, subentry)` index) |

`columns` defaults to the defined columns. A typical use: fit something on a table, then use it as constants in the
streaming graph:

```python
x = sel.to_numpy(["mjj", "detajj", "ptll"])          # one pass, the selected rows only
mean, std = x.mean(axis=0), x.std(axis=0)            # or sklearn's StandardScaler().fit(x)
for i, c in enumerate(["mjj", "detajj", "ptll"]):
    sel[f"{c}_scaled"] = (sel[c] - mean[i]) / std[i]
```

`aks.Regular(n, lo, hi, convention="boost")` bins as boost-histogram; `convention="root"` as ROOT's `TAxis::FindBin`
(the two can differ by one bin exactly at an edge).

## ROOT files (`akstream.root`)

Reading and writing in C++ (a port of rootrs; no ROOT, no uproot), for files of trees and histograms outside the
streaming frame (`read_root` uses the same reader).

**Reading**:

```python
with aks.root.open("nano.root") as f:          # a path, file://, http:// or root:// (timeout= seconds per request)
    f.keys()                                   # ["Events;1", "dir;1", "dir/h;1", ...] (recursive=False: top level)
    f.classnames()                             # {"Events;1": "TTree", "dir/h;1": "TH1D", ...}; f.classname("dir/h")
    t = f["Events"]                            # a Tree ("dir/tree;2": a path and a cycle)
    t.num_entries, t.keys()
    t.typenames()                              # {"Muon_pt": "var * float32", "nMuon": "int32", ...}
    a = t.arrays(["nMuon", "Muon_pt"], entry_start=0, entry_stop=100_000, threads=4)   # {name: numpy / awkward}
    pt = t.array("Muon_pt")
    h = f["dir/h"]                             # a histogram: aks.root.Hist
    h.to_hist()                                # a hist.Hist (Weight storage with fSumw2, labelled axes as StrCategory)
    values, edges = h.to_numpy()               # as np.histogram (flow=True: with the under- / overflow bins)
    h.values, h.variances, h.errors, h.entries, h.cls, h.stats   # with the flow bins; ROOT's stored statistics
```

Readable branches: numbers and bool, fixed-size arrays `x[k]`, jagged `x[n]` (NanoAOD), `std::vector` / `RVec` of
numbers, `TLeafC` strings; zlib, LZMA, LZ4, ZSTD and uncompressed baskets. Not readable: leaf lists, `Double32_t` /
`Float16_t`, split classes (`keys()` lists them; `typenames()` says why). Histograms: TH1 / TH2 / TH3 (D, F, I, S, C)
and THnT.

**Writing**: `aks.root.write(path, {name: array}, tree="Events", compression=None)` writes one tree (records as
`X_field` branches with an `nX` counter, as uproot); `aks.root.TreeWriter(path, tree)` writes one cluster per
`extend()`; `aks.root.recreate(path, compression=None)` writes a file of histograms, trees and directories:

```python
with aks.root.recreate("histos.root") as f:
    f["h_mll"] = h                                  # a hist / boost-histogram object: TH1D / TH2D / TH3D, THnD beyond 3 axes
    f["VBF/mjj/histo_DY"] = h2                      # directories made on the way
    f.put("h", h, title="...", entries=n, thn=False)  # fEntries / title / THnD on request
    f["h_np"] = np.histogram(x, bins=edges)         # numpy histograms (no flow bins)
    f["h_raw"] = aks.root.Hist([(40, 0, 200), [0, 1, 2.5, 5]], values, variances)  # explicit, with or without flow
    t = f.mktree("VBF/Events"); t.extend({...})      # trees in the same file
```

| | |
|---|---|
| axes | Regular (fXmin, fXmax), Integer, Boolean as regular; Variable and transformed Regular as fXbins (the exact edges); IntCategory / StrCategory as labelled bins (one label per bin, overflow in the overflow bin); a missing under- / overflow bin is 0 |
| sumw2 | Weight storage writes fSumw2 = the variances; Double / Int64 storages write none (ROOT then uses sqrt(content)); Mean / WeightedMean (profiles) are refused |
| statistics | fTsumw, fTsumw2, fTsumwx, ... as ROOT's `TH1::ResetStats` computes them from the bins (in-range bins at the bin centres); fEntries, unless given, as ResetStats sets it in ROOT 6.40: over every cell, (sum w)^2 / sum w^2 with fSumw2, sum w without; THnD: the same sums, none without errors (fTsumw2 = -1, as THnBase) |
| format | the bytes ROOT 6.40 writes for the same histogram (tested byte for byte: TH1D / TH2D / TH3D / THnD, labels, variable edges, negative weights); ROOT, uproot and hadd read the files |

## Running

```python
aks.compute(*results, workers=1, validate=0, max_entries=None, read_ahead="auto", ...) -> [values]
result.value      # computes every result booked on the dataset that is not done yet (one pass, as RDataFrame)
```

| option | |
|---|---|
| `workers` | processes (spawned; the graph is sent with cloudpickle); chunks are split into contiguous tasks, results merged; files: one part per task |
| `validate=k` | on the first `k` chunks, also evaluate every variation by brute force and check the histograms agree (a varied histogram is nominal + a correction on the rows that change: equal to a full recomputation up to float summation order, ~1e-15 relative) |
| `max_entries` | stop after this many entries |
| `read_ahead` | read the next chunk in a background thread: `"auto"` (when at least two cores are available), an int, or 0 |
| `batch_rows` | stacking of the variations that replace the same branches (see the docstring) |
| `fuse` | element-wise groups evaluated as one block program (default on; `AKSTREAM_FUSE=0` disables) |

`aks.last_stats` holds timings of the last run (read, nominal, variations, rows recomputed).

## Debugging: eager mode

```python
aks.eager()                       # on: every column defined from now on is also computed at once
df = aks.read_root("skims/*.root", step=200_000)
df["ht"] = aks.sum(df.Jet.pt[df.Jet.pt > 25], axis=1)   # computed now, on the first chunk: an error raises here
df.ht                             # Expr(...) on entries [0, 200000) of skims/a.root, 200000 rows: [312.5 87.1 ...]
sel = df.filter(df.mll > 110)     # Frame(..., selection 7: 41250 of 200000 rows on entries [0, 200000) of ...)
aks.value(sel.ht)                 # numpy / awkward values of a column or collection (also without eager mode)
aks.value(sel.ht, variation="jes:up")
with aks.eager(entries=1000): ... # only the first 1000 entries; sample="DY": the first chunk of that sample
aks.eager(False)                  # off; AKSTREAM_EAGER=1 (or =<entries>) switches it on at import
```

Eager mode evaluates on one chunk, the first of the input (all `step` entries of it, the chunk `compute()` processes
first), the same values `compute()` gets there: branches are read when first needed, each node once (values are kept
per dataset, so memory grows with the number of columns looked at). The graph is the one lazy mode builds (an
`aks.apply` traces as without eager mode), so the same code then runs unchanged over every file with `compute()`; the
rules stay those of lazy columns (no truth value, no `len`). What changes:

| | |
|---|---|
| errors | raised on the line that defines the column (with a note naming the chunk), not inside `compute()` |
| `repr` | an `Expr` / collection shows its values on the chunk; a `Frame` its rows there |
| variations | nominal values; `aks.value(x, variation="jes:up")` evaluates one by brute force on demand |
| results | not filled eagerly (`df.hist`, `df.sum`): their columns are |
| sums in expressions | `df.genWeight / df.sum("genWeight")` uses the sum over the eager chunk (a `RuntimeWarning` says so) |
| attributes | `x.pt` on a record column, a method before its call: computed by the operation that uses them |

## External functions: correctionlib, kernels, ONNX

Write analysis code with lazy columns: operators, numpy ufuncs, the row-local numpy functions (`np.where`, `np.clip`,
`np.searchsorted`, ...), awkward functions (`ak.argmin(x, axis=1)`, `ak.local_index`, `ak.mask`, nested broadcasting
with `x[:, :, None]`), `akstream.hep` and `akstream.vector`. A function written that way works on frame columns (it
builds graph nodes: fused, recomputed per row under variations, visible to `aks.explain`) and on arrays alike. What
lazy columns cannot express is called through a declared interface:

```python
jec = aks.correction("jet_jerc.json.gz", "Summer24_V1_MC_L1L2L3Res_AK4PFPuppi", compound=True)
df.Jet["sf"] = jec(df.Jet.area, df.Jet.eta, df.Jet.pt_raw, df.Rho_fixedGridRhoFastjetAll, df.Jet.phi)
w = aks.correction("puWeights.json.gz", "Collisions24_BCDEFGHI_goldenJSON")(df.Pileup_nTrueInt, "nominal")

cb_invcdf = aks.elementwise(my_extension.cb_invcdf)            # fn(*flat numpy arrays) -> flat array (or dict)
df["u"] = cb_invcdf(df.mean, df.sigma, df.alpha, df.n, df.rnd)

rel2 = hep.libm.pow(df.mu1_ptErr / df.mu1_pt, 2.0)              # the C math library, as C++ calls it
score = aks.onnx("model.onnx", [df.mll, df.njet, df.mjj])       # stacked float32 inputs
```

* `aks.correction(path, key, compound=False)`: a correctionlib correction, called with its inputs in order (columns,
  numbers, strings such as the systematic). Jagged inputs are evaluated per object, per-row ones repeated per object;
  the values are converted to the declared input types (real -> float64, int -> int64), as the C++ `evaluate` does,
  so the outputs are the same bits as a C++ / RDataFrame call. `.inputs` lists them; the same correction on the same
  columns is one node. Needs correctionlib.
* `aks.elementwise(fn)`: an element-wise kernel (C++, C, numpy) of flat arrays, `out[i]` from the inputs' element `i`
  only. The contract cannot break row-locality, so the node is recomputed on the changed rows like any other.
* `hep.libm.cos / sin / sinh / cosh / exp / log / atan2 / hypot / pow`: the C math library element-wise in float64.
  numpy's versions can differ in the last bit (`np.power(x, 2.0)` is `x * x`; its SIMD sin / cos / exp / log with
  AVX-512): a port of C++ code uses these.
* `aks.onnx(path, inputs, output=0, transform=None)`: an ONNX model on stacked float32 inputs, treated as expensive
  (its inputs are compared with nominal first; only the rows that really changed are scored again).

These are the *opaque calls* of a plan: `aks.explain` lists them, and `aks.last_stats["opaque"]` has their rows and
seconds, nominal and under the variations.

**Checks**: `aks.checked(value, condition, message)` is `value`, with `ValueError(message)` if `condition` fails on
a row. `aks.checkpoint(e)` asks the engine to compare `e` with nominal under variations: what reads `e` is recomputed
only on the rows where `e` changed (as before an expensive node).

## Explaining a plan

```python
print(aks.explain(h1, h2))                   # or h.explain(): what compute(h1, h2) would run, as text
print(aks.explain(h1, h2, verbose=True))     # + every node in evaluation order
print(aks.explain(h1, h2, analyze=True))     # runs it: timings, and each opaque call's rows and seconds
```

The plan lists the input, the branches read in bulk, the graph (nodes by kind, the element-wise ones fused into block
programs), the selections, the results, every pass of variations (what each replaces, how many nodes it affects,
where it is compared with nominal, which opaque calls it reaches) and the opaque calls, grouped by function, with the
reason a user function did not trace. `analyze=True` adds what each opaque call cost: a call recomputed on several
times its nominal rows under the variations is the first thing to rewrite with lazy columns.

## Escape hatch: `aks.apply`

`aks.apply(fn, *columns, when=None, **kwargs)` and `df.apply(fn, columns, outputs=, prefix=, when=, **kwargs)` call
arbitrary user code (a function of arrays, or of a chunk dict for `df.apply`): akstream first calls it on the lazy
columns, and when that works the result is the graph of lazy operations it built (apply then adds nothing, and an
`aks.ApplyWarning` says so). Otherwise the call is opaque: the function must be row-local (row i of the output from
row i of the inputs), a promise akstream can only check with `compute(validate=...)`; it is not fused, and under a
variation it is called again on every row whose inputs changed. Keep it for code you cannot rewrite yet (an existing
analysis package run unchanged); `aks.explain(..., analyze=True)` shows what it costs.

```python
df = df.apply(build_jets, ["Jet_pt", "Jet_eta"], wp=0.3)          # fn(chunk dict, **kw) -> dict: new columns
df["ht"] = aks.apply(ht_of, df.Jet.pt, when=[df.Jet.pt[df.Jet.pt > 30]])
```

`when=[columns]`: only the rows where those columns change trigger a recomputation (e.g. the selected jets, for a
function that reads all the jets but uses only the selected ones); a promise about fn, checked by
`compute(validate=...)`.

## 4-vectors (`akstream.vector`)

```python
mu1 = aks.p4(df.mu1_pt, df.mu1_eta, df.mu1_phi, df.mu1_mass)    # lazy; df.Jet.p4 for a collection
mu1 = aks.p4(df.mu1_pt, df.mu1_eta, df.mu1_phi, df.mu1_mass, pdgId=df.mu1_pdgId)   # extra fields: mu1.pdgId
j1 = aks.p4(hep.nth(df.Jet, 0))                                   # a record or collection; None where no jet
ll = mu1 + mu2
ll.mass, ll.pt, ll.eta, ll.phi, ll.px, ll.e                       # computed only when used
phi_cs, cos_cs = aks.collins_soper(mu1, mu2, df.mu1_charge)       # mu1 = the positive lepton where charge > 0
dr = aks.delta_r(j1, j2)
```

On arrays (inside chunk functions): `vector.p4(pt, eta, phi, mass)`, `vector.add`, `vector.collins_soper`,
`vector.delta_phi`, `vector.delta_r`; per event (numpy) or per object (jagged). A `P4` is a dict of its components (px,
py, pz, e; pt, eta, phi, mass when built from them), so it travels through selections and variations like any column.
Extra fields (`pdgId=`, `charge=`, ...) are kept as given (their own dtype; a scalar or a per-event value is repeated
for each object of jagged vectors) and read as `v.pdgId`; a sum of vectors has none, and names a 4-vector already uses
(`pt`, `mass`, `px`, `rapidity`, ...) are refused. The loops are C++ (see
[internals](internals.md#the-c-extension-akstream_core)) and follow the plain numpy formulas operation by operation.

## HEP kernels (`akstream.hep`)

Single-pass versions of common jagged operations. They take awkward arrays (inside chunk functions) or lazy columns
(then the result is lazy; a tuple of lazy columns where the function returns a tuple).

| function | equivalent awkward code |
|---|---|
| `hep.nth(x, k, fill=None)` | `ak.pad_none(x, k + 1)[:, k]`: the k-th object of each event, None where there is none; with `fill`, `ak.fill_none(..., fill)` (plain numbers, the fastest). `x` a collection: the k-th object as a record whose fields are computed when used: `j1 = hep.nth(df.Jet, 0)`, `j1.btag`, `mjj = aks.fill_none((aks.p4(j1) + aks.p4(j2)).mass, 0.0)` |
| `hep.pick(x, index, fill)` | the object at a per-event index (`fill` where the index is < 0 or out of range) |
| `hep.count(mask)` | `ak.sum(mask, axis=1)` |
| `hep.per_event_sum(x, mask=None)` | `ak.sum(x[mask], axis=1)`, in the values' own type |
| `hep.broadcast(per_event, x)` | one value per object of `x` |
| `hep.between(x, lo, hi)` | `lo < x < hi` per object, per-event bounds |
| `hep.isolated(eta, phi, refs, min_dr2)` | a flat boolean per object: ΔR² ≥ min_dr2 to every reference direction `refs = [(eta, phi), ...]` (one value per event each) |
| `hep.delta_phi(phi1, phi2)` | wrapped to (-π, π] |
| `hep.select_sort(keep, key, *fields, descending=True)` | the objects passing `keep`, sorted by `key` (stable), same for every field |
| `hep.max_mass_pair(jets or pt, eta, phi, mass, min_mass=400, min_deta=2.5, min_lead_pt=35, leading_only=False)` | `(found, i1, i2, mjj, detajj)`: the pair with the largest invariant mass passing the cuts (VBF tagging) |
| `hep.match_dr(a_eta, a_phi, b_eta, b_phi, max_dr, b_mask=None, unique=False)` | `(index, dr)` jagged like A: the nearest B object within ΔR < max_dr (-1 if none), or one-to-one greedy matching; trigger / gen / GenJet matching. ~17x faster than `ak.cartesian` + `argmin`, without the nA x nB pairs in memory |
| `hep.clean_dr(eta, phi, ref_eta, ref_phi, min_dr, ref_mask=None)` | a jagged boolean: no reference object within ΔR < min_dr (lepton-jet cleaning) |
| `hep.ancestor(pdg_id, mother_idx, targets, abs_id=True)` | per gen particle, the nearest ancestor whose \|pdgId\| is in `targets` (-1 if none), following the mother indices: `hep.ancestor(gen.pdgId, gen.genPartIdxMother, 23) >= 0` = from a Z |
| `hep.best_pair(leptons or pt, eta, phi, mass, charge, target=91.1876, flavour=None, opposite_charge=True)` | `(found, i1, i2, mass)`: the pair with mass closest to `target` (opposite charges; equal `flavour`, e.g. \|pdgId\|, when given): Z candidates |
| `hep.met_shift(met_pt, met_phi, pt_new, pt_old, phi, mask=None)` | `(pt, phi)`: MET with the objects' pT changes propagated (Type-1-like) |
| `hep.LumiMask(golden_json)(run, lumi)` | certified luminosity sections (a path or a dict) |

The results reproduce the awkward code bit for bit, dtype promotion included.

## Reproducing RDataFrame bit for bit

`read_root(..., rdf_compatible=True)` evaluates as C++ / RDataFrame code does:

* float literals in expression strings are doubles: `"x > 0.02"` and `"0.5 * x"` on a float32 `x` are evaluated in
  double (NumPy's default keeps float32 for a Python float);
* 4-vectors (`aks.p4`, `coll.p4`) and `hep.max_mass_pair` use ROOT's `PtEtaPhiMVector` arithmetic: E from
  pt·cosh η, sums converted back to (pt, η, φ, m), GenVector's negative-mass and φ-range rules, `.rapidity`.

Without it, results differ from RDataFrame only in the last bits. ROOT 6.40 is reproduced exactly, on any CPU: the
4-vectors and `hep` functions call the C math library's cos / sin / sinh / cosh / log / atan2, as ROOT does. numpy
functions in your own expressions (`np.sinh(eta)`, `"cosh(x)"`) are numpy's: on CPUs with AVX-512, numpy uses its own
SIMD versions there, which can differ from C++ in the last bit. ROOT 6.36 (LCG_108) builds GenVector with fused
multiply-adds, ~1e-16 relative, invisible once stored as float.

## Rules

* **Row-local expressions.** Row *i* of a column may depend only on row *i* of its inputs: elementwise maths and
  `axis=1` operations. Reductions across rows (`aks.sum(x)` without `axis=1`, `aks.sort` of a flat column,
  `np.cumsum`) are refused at run time; totals are results (`df.sum`, `df.hist`). This is what makes partial
  recomputation under variations exact.
* A lazy column has no truth value and no length: use `& | ~` and `aks.where`, not `and` / `or` / `if`.
* **None** (a missing value: `hep.nth` without `fill`, the 4-vector of a missing object, awkward option types)
  propagates through arithmetic and comparisons (`mjj > 400` is None where `mjj` is). A selection treats None as
  failing (the event is dropped); a histogram or a sum does not fill an entry with None in any of its columns or in
  its weight; `aks.fill_none(x, value)` replaces it.
* Indexing follows awkward, also in expression strings: element *i* of every row is `x[:, i]`
  (`"weight * LHEPdfWeight[:, 3]"`); `x[3]` would be row 3 (not row-local: refused).
* User functions (`apply`) must be row-local and deterministic, and return one entry per input row.

## Not supported yet

* **Per-sample branches inside `read_samples`**: a part of the graph computed and read for some samples only. Use one
  frame per sample meanwhile (see [several samples](#several-samples)).

* **String columns** (planned). `df["x"] = "DY"` makes a constant column of text (pandas semantics; expressions
  belong in `define("x", "...")`), but nothing downstream handles text yet: `hist`, `to_root` and comparisons fail
  on it. The plan: string constants and per-event string columns as numpy `<U` arrays (comparisons such as
  `df.sample == "DY"`), written by `to_root` as awkward strings (TLeafC branches), a string-category
  axis for `df.hist` (`hist.axis.StrCategory`: a process or region axis; integer categories already work with
  `aks.IntCategory`), string keys in `groupby`, string branches
  read from files; for heavy per-event use, pandas-style categoricals (integer codes + labels).
