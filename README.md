# akstream

Streaming, pandas-like analysis of ROOT trees with awkward arrays. ROOT files are read and written by akstream's own
C++ (`akstream.root`: local files, `http://` and `root://`, no ROOT and no uproot). Columns are lazy; one pass over the files fills every booked result; only the branches that the results
need are read; systematic variations (RDataFrame `Vary`) are evaluated on the rows that change: under a variation
only the rows whose inputs actually change are recomputed, and histograms are corrected there.

Documentation: [docs/api.md](docs/api.md) (the interface), [examples/](examples/README.md) (runnable scripts, from a
first histogram to systematics, several samples, snapshots and ONNX models, on files they make themselves) and
[docs/internals.md](docs/internals.md) (where the code is, how a run goes, the C++ extension). Changes:
[CHANGELOG.md](CHANGELOG.md).

```python
import akstream as aks

df = aks.read_root("skims/*.root", "Events", step=200_000)

# RDataFrame-style chains (each step returns a new frame) ...
df = (df.define("mu1", aks.p4(df.mu1_pt, df.mu1_eta, df.mu1_phi, df.mu1_mass))
        .define("mu2", aks.p4(df.mu2_pt, df.mu2_eta, df.mu2_phi, df.mu2_mass))
        .define("mll", "(mu1 + mu2).mass")
        .define("w", "genWeight * weight_sf_pu"))
# variations first, so that the selections / orderings below vary too (Vary acts on the column as defined so far)
jet = ["Jet_pt", "Jet_mass", "Jet_good", "Jet_bad"]          # stored variations: Jet_pt_jer_up, ...
for syst in ["jer", "jes_Regrouped_HF"]:
    df.vary(jet, up=[f"{c}_{syst}_up" for c in jet], down=[f"{c}_{syst}_down" for c in jet], name=syst)
df.vary("w", up="genWeight * weight_sf_pu_up", down="genWeight * weight_sf_pu_down", name="pu")

# ... pandas-style assignment, awkward-style collections: the same lazy columns
df["Jet"] = df.Jet[df.Jet.good & ~df.Jet.bad & (df.Jet.pt > 25)]   # every Jet_* field selected
df["Jet"] = df.Jet[aks.argsort(df.Jet.pt)[:, ::-1]]                 # and sorted
df.Jet["pt_raw"] = df.Jet.pt * (1 - df.Jet.rawFactor)              # a new field (= df["Jet", "pt_raw"] = df["Jet_pt_raw"])
df["njet"] = aks.num(df.Jet.pt, axis=1)
df["ht"] = aks.sum(df.Jet.pt, axis=1)

sel = df.filter("110 < mll && mll < 150", name="H window").filter("njet >= 2", name="2 jets")
sel["cos_cs"] = aks.collins_soper(sel.mu1, sel.mu2, sel.mu1_charge)[1]
sel["score"] = aks.onnx("model.onnx", [sel.ht, sel.njet, sel.mll])

hs = sel.hists({"score": (50, 0, 1), "cos_cs": (20, -1, 1), "ht": [0, 100, 200, 400, 1000]}, weight="w", varied=True)
cutflow = sel.report()
hs["score"].value  # {"nominal": hist.Hist, "jer:up": ..., "pu:up": ...}; every result is filled in the same pass
print(cutflow)     # entries after each named filter
```

Analysis code is written with the lazy columns themselves (numpy ufuncs, awkward functions, `akstream.hep`), and
external numerics are declared, so that every step stays visible to the engine:

```python
def build_jets(df, btag_wp):               # a plain function of the frame: defines columns
    jets = df.Jet[(df.Jet.pt > 25) & (abs(df.Jet.eta) < 4.7)]
    df["njet"] = ak.num(jets.pt, axis=1)
    df["nbtag"] = ak.sum(jets.btag > btag_wp, axis=1)

jec = aks.correction("jet_jerc.json.gz", "Summer24_V1_MC_L1L2L3Res_AK4PFPuppi", compound=True)  # correctionlib
print(aks.explain(h, analyze=True))        # the plan, and what each opaque call costs
```

`aks.apply` / `df.apply` remain as an escape hatch for code that cannot be rewritten yet (see the docs).

## Interface

| | |
|---|---|
| `aks.read_root(files, tree, step, entry_start, entry_stop, threads, friends, rdf_compatible)` | a `Frame` (files: path, glob, list or `file.root:tree`); `friends={tree: files}` = TTree friends (same entries, one file per main file), `aks.Friend(files, match={"gj_event": "event"})` also checks the alignment chunk by chunk; `rdf_compatible=True`: evaluate as C++ / RDataFrame does (double literals in expression strings, ROOT GenVector 4-vectors), to reproduce RDF code bit for bit |
| `read_root(..., remote_strategy=0 / 1 / 2, retries, retry_delay)`, `aks.last_failed` | unreadable chunks: raise / skip / retry at the end; the skipped ones as records, `read_root(aks.last_failed)` processes them later |
| `read_root(..., timeout=30)`, `files=[[url1, url2], ...]` | a server that stops answering raises instead of hanging (seconds per request); replicas of a file: the next one at once on a failure |
| `ak.zip({...}, with_name="Momentum4D")`, `vector.zip`, `ak.<function>(column)` | plain awkward / scikit-hep vector code on lazy columns: vector properties and methods (`v.mass`, `v.deltaR(w)`) are lazy |
| `x[mask]` (one boolean per row), `ak.unflatten(f(ak.flatten(x)), counts)` | awkward-style row selections inside expressions and object-level intermediates, exact under variations |
| `aks.read_samples({"DY": {"files": [...], "xs": 6077.0}, "data": {"files": [...], "genWeight": 1.0}}, tree, step)` | one `Frame` over several samples (per-sample `files`, `tree`, `step`; every other key a constant column, standing in for a branch the sample lacks); `df.sample == "DY"` in selections; results per sample: `histos["mll"].value["DY"]["jes:up"]` (a plain `hist.Hist`); a variation runs on the samples that have its branches |
| `df.genWeight * df.xs / df.sum("genWeight")` | a sum inside an expression (per sample with `read_samples`): applied at the end of the same pass when it only scales histogram / sum weights, else computed in a pass of its own first, with a warning |
| `aks.read_parquet(files, step, entry_start, entry_stop, threads)` | a `Frame` over flat-ntuple parquet files (numbers, booleans and lists of them: `nJet`, `Jet_pt`, ... as collections); other columns skipped with a warning; needs pyarrow (`pip install akstream[parquet]`) |
| `aks.from_arrays(data, step)` | a `Frame` over arrays in memory: a dict of numpy / awkward arrays, an awkward record array, or a pandas DataFrame |
| `df.to_awkward(cols)`, `df.to_numpy(cols)`, `df.to_pandas(cols)` | the selected rows, computed now (the inverse of `from_arrays`) |
| `df.entry` | the entry number in its file (`rdfentry_` of a one-file RDataFrame) |
| `df.x`, `df["x"]` | a branch, a defined column, or a collection (`df.Jet`: the jagged `Jet_*` branches, with `nJet` if the tree has it) |
| `df.Jet["f"] = v`, `df["Jet", "f"] = v`, `df["Jet_f"] = v` | the same assignment: a field is the column `Jet_f`; a scalar or a per-event column is broadcast to the objects, a jagged one is checked to have the collection's counts |
| `df["Jet"] = df.Jet[mask / index]`, `aks.pad_none(df.Jet, 2)`, `jets[:, 0]` | replace the collection (every field, and `nJet`) / field-wise awkward functions / one object per event |
| `df.define("y", value)`, `df.define(y=..., z=...)` | a new frame with more columns: value = lazy column, expression string (C++ or Python syntax: `&&`, `!`, `c ? a : b`, `std::abs`), constant |
| `df["y"] = value` | the same, pandas-style (in place) |
| `df.filter(cond, name=)`, `df[mask]` | a selection (new frame; every parent column available, taken lazily) |
| `df.report(weight=)` | cutflow of the named filters leading to a frame (filled with everything else) |
| `df.eval("...")`, `df[["a", "b"]]`, `df.columns`, `df.branches`, `df.dtypes` | as pandas |
| `coll[mask]`, `coll[index]`, `coll.pt`, `coll[["pt", "eta"]]`, `coll.p4` | collections: masks / sorts / indices touch only the fields used |
| operators, `np.<ufunc>(e)`, `np.where/clip/stack/...`, `aks.<any awkward function>` | lazy |
| `aks.p4(pt, eta, phi, m, **fields)`, `aks.p4(record)`, `coll.p4`, `v1 + v2`, `.mass .pt .eta .phi .px ...`, `aks.collins_soper(l1, l2, q1)`, `aks.delta_r` | 4-vectors (C++, `akstream.vector`); extra fields ride along (`aks.p4(..., pdgId=df.mu1_pdgId)` → `mu1.pdgId`; a sum has none); with `rdf_compatible`: ROOT's `PtEtaPhiMVector` arithmetic (`.rapidity` too) |
| `hep.max_mass_pair(df.Jet)`, `hep.pick(df.Jet.pt, idx, 0)`, ... | the `akstream.hep` kernels on lazy columns (tuples of lazy columns where they return tuples) |
| `aks.checked(value, condition, message)` | `value`, with `ValueError(message)` if `condition` fails on a row |
| `aks.correction(path, key)(*cols)`, `aks.elementwise(fn)(*cols)`, `hep.libm.pow(x, y)` | correctionlib, an element-wise kernel of flat arrays, the C math library: declared external calls (no `apply` needed) |
| `aks.onnx(path, cols)` | an ONNX model on stacked float32 inputs (treated as expensive) |
| `aks.explain(*results, analyze=, verbose=)`, `result.explain()` | the plan as text: reads, graph, fusion, selections, variations, opaque calls (with their cost after a run) |
| `aks.apply(fn, *cols, when=)`, `df.apply(fn, columns, ...)` | escape hatch for code that cannot be written with lazy columns (opaque, row-local by promise; `ApplyWarning` when not needed) |
| `df.hist(x, (n, lo, hi) / edges / axis, weight)`, `df.hist([x, y, ...], axes=[...])`, `df.hists({name: binning}, weight, varied)` | `hist.Hist` (Weight storage), any number of dimensions; axes `aks.Regular`, `aks.Variable`, `aks.IntCategory` (or the hist ones); x a column or expression string; jagged x fills per object |
| `df.sum(col, weight)`, `df.count()`, `df.groupby(key).sum(col) / .count()` | `df.count()` = the number of rows; a sum of weights is `df.sum("weight")` |
| `aks.eager(entries=, sample=)`, `aks.value(x, variation=)` | debugging: every column computed when defined, on the first chunk (errors on the defining line, values in `repr`); the same graph and results as lazy mode |
| `df.collect(cols)`, `df.head(n)`, `df.peek(expr)`, `df.to_root(path, cols)` | awkward arrays / a TTree written by `akstream.root` (collections as `nX` + `X_f`) |
| `aks.root.recreate(path)["dir/h"] = hist` | TH1D / TH2D / TH3D / THnD from hist, boost-histogram or numpy histograms (edges, labels, fSumw2, ROOT's statistics), in directories, with trees (`.mktree`) |
| `df.to_parquet(path, cols, row_group_entries, compression="auto", counters=True)` | the same rows and columns as `to_root`, as a flat parquet file (collections as `nX` + `X_f` lists; `aks.varied` too) |
| `aks.varied(df.to_root("out.root", cols))` | one file for every variation (as RDataFrame's Snapshot with `fIncludeVariations`): the rows selected in the nominal or in any variation; `col` = nominal value on every row, `col__jes_up` only where that variation changes `col`, `passed` and `passed__jes_up` (only variations that can move the selection) |
| `aks.varied(df.to_root("out/{tag}/f.root", cols))` | one file per variation in the same pass (`{variation}`, `{group}`, `{tag}`; nominal = "nominal"): per chunk the nominal rows with the rows a variation changes replaced by their recomputation |
| `df.vary(col, up=alt, down=alt, name=)`, `df.vary([col, ...], up=[alt, ...], down=[...], name=)` | variations `name:up`, `name:down` (col = a column, or `("Jet", "pt")`; a list = columns varied together; alternative = branch, expression string, or lazy column; name defaults to the column for one column); a varied branch varies wherever it is read, a varied defined column from there on |
| `aks.varied(result)` | its value becomes `{"nominal": ..., "<variation>": ...}` (every variation that affects it) |
| `aks.compute(*results, workers, validate, read_ahead, ...)` | one pass; `result.value` also triggers it (for every booked result, as RDataFrame) |

Expressions must be **row-local** (row *i* of the output depends only on row *i* of the inputs): elementwise maths and
`axis=1` operations. Reductions across rows (`aks.sum(x)` with `axis=None`, `aks.sort` of a flat column,
`np.cumsum`) are refused at run time with a clear error; totals are results (`df.sum`, `df.hist`).

## How it runs

* **Graph.** Every column is a node (`Source` branch, `Call`, `Take` = a parent column on a selection's rows, `Zip`
  = a record whose fields load on touch). Identical expressions are one node (hash-consing).
* **Reading.** `compute` walks the graph from the results: the branches reached are read per chunk in one bulk call
  (`akstream.root`: every basket planned, then decompressed in one pass; flat as numpy, jagged as awkward). Fields of a record handed whole to an awkward function are read lazily
  and, from the next chunk on, in bulk.
* **Nominal.** Per chunk, each node is evaluated once; a selection stores its row ids. Flat values are numpy (no
  awkward dispatch on per-event columns). Values are freed after their last consumer, except the ones a variation
  pass reads (nodes a variation does not recompute, compared nodes, masks, results).
* **Variations.** Per variation, the affected nodes are split into a cheap prefix (selections, masks)
  and the part downstream of expensive nodes (`aks.onnx`, opaque `aks.apply` calls). Phase 1 evaluates the prefix where the varied
  inputs differ and compares it with nominal: the rows R that change (for written results, `to_root`, R also holds
  every row whose varied inputs differ: no column-by-column comparison). Phase 2 evaluates everything downstream once, on
  the sub-chunk R, as a plain pass (unaffected columns are the nominal values on R); histograms are corrected by
  -fill(nominal on R) +fill(varied on R). Nodes changed only through selection membership keep their nominal values.
  A variation whose inputs differ on more than 30 % of the rows and that reaches no expensive node (a JES shift of
  every jet) is recomputed on the whole chunk instead (the direct pass, −fill(nominal) +fill(varied)): with most rows
  moving, the comparison costs more than it saves.
* **Precision.** A varied histogram is nominal + a correction on the rows that change, so it equals a full
  recomputation up to the float summation order of the weights (~1e-15 relative; integer counts are exact).
* **Checks.** `compute(validate=k)` evaluates every variation by brute force (all affected nodes on all rows) on the
  first *k* chunks and asserts the engine fills the same histograms.
* **Parallel.** `workers=N` spawns processes (the graph travels with cloudpickle) over contiguous chunk ranges;
  results merge (files: one part per task).

## akstream.hep: fast kernels for jagged collections

Generic operations most analyses need, as single passes over flat contents + offsets (numpy gathers, and a small C++
extension `akstream._core.hep` for the event loops). Row-local, so they work on lazy columns and under variations, and
bit-identical to the equivalent awkward code (dtype promotion included):

| | replaces |
|---|---|
| `hep.nth(x, k, fill=None)`, `hep.pick(x, index, fill)` | `ak.pad_none(x, k + 1)[:, k]` (None where there is no k-th object; with `fill`: `ak.fill_none(..., fill)`), `ak.firsts(x[local == index])`; `hep.nth(df.Jet, 0)` is the leading jet's record (`j1.pt`, `aks.p4(j1)`) |
| `hep.select_sort(keep, key, *fields)` | `x[keep][ak.argsort(key[keep], ascending=False, stable=True)]` for every field |
| `hep.count(mask)`, `hep.per_event_sum(x, mask)` | `ak.sum(mask, axis=1)`, `ak.sum(ak.where(mask, x, 0), axis=1)` |
| `hep.isolated(eta, phi, refs, min_dr2)`, `hep.between(x, lo, hi)` | Delta R cleaning against per-event directions, per-event bounds |
| `hep.max_mass_pair(pt, eta, phi, mass, ...)` | `ak.argcombinations` + 4-vector sums + `argmax` (VBF tagging) |
| `hep.match_dr(a_eta, a_phi, b_eta, b_phi, max_dr, unique=)`, `hep.clean_dr(...)` | `ak.cartesian` + Delta R + `argmin` (17x faster, no pair arrays) / lepton-jet cleaning |
| `hep.ancestor(pdg_id, mother_idx, targets)` | walking `genPartIdxMother` chains (a loop awkward cannot express) |
| `hep.best_pair(leptons, target=91.1876)` | `ak.argcombinations` + charge / flavour cuts + mass closest to a target |
| `hep.met_shift(...)`, `hep.LumiMask(json)` | MET propagation of object pT changes; golden-JSON luminosity mask |

## akstream.vector: Lorentz vectors

`vector.p4(pt, eta, phi, m)` (per event or jagged per object), sums, `.mass / .pt / .eta / .phi` computed only when
used, `vector.collins_soper(l1, l2, charge1)`, `delta_phi`, `delta_r`; one C++ loop each, the same formulas as the
plain numpy code operation by operation, with the C math library's cos / sin / sinh / asinh / atan2 (as ROOT):
bit-identical to numpy where numpy uses that library too (without AVX-512, where numpy has its own SIMD versions). A `P4` is a dict of its components, so it travels through selections and variations like any column; lazily
it is `aks.p4(...)` / `collection.p4`. The scikit-hep `vector` package was measured first: its numpy, awkward and numba
backends are no faster than hand-written numpy on these operations (the cost is cos / sin / sinh, which nothing avoids)
and do not reproduce the numpy formulas' rounding; the gain here is the Collins-Soper frame (one loop instead of ~60
temporaries) and not computing the eta / phi of sums that are not used.

`rdf_compatible=True` (`vector.RootP4`, and `hep.max_mass_pair(..., rdf_compatible=True)`) reproduces ROOT's
`PtEtaPhiMVector` arithmetic instead (ROOT GenVector is the reference implementation of these formulas): E from
pt cosh(eta), sums converted back to (pt, eta, phi, m), negative masses and phi ranges as GenVector. Bit-identical to
ROOT 6.40 on any CPU (the transcendental functions are the C math library's, not numpy's); ROOT 6.36 evaluates GenVector with fused multiply-adds on CPUs that have them, ~1e-16 relative, which
disappears once the result is stored as float.

**Install.** Linux only. `pip install akstream` installs a prebuilt wheel (x86_64 / aarch64, CPython 3.10-3.13; the
compression libraries are inside); otherwise the extensions are compiled at install time (a C++17 compiler, nanobind
and numpy fetched by pip, and the compression libraries libdeflate, zstd, liblzma and liblz4 from the system).

**root://.** akstream uses the XRootD client of the `xrootd` Python package, a dependency: in an LCG view (or a conda
environment with conda-forge's `xrootd`) it is already installed, so pip installs nothing more and akstream reads with
the view's client, the one ROOT uses; in a plain venv / uv / micromamba environment pip installs the `xrootd` wheel,
client and authentication plugins included. Kerberos, X509 proxies and tokens work as with `xrdcp` from that
environment. XRootD 5 and 6 are supported (a plugin for each, `akstream._xrootd5` / `_xrootd6`, built from the
client headers in `akstream/cpp/xrootd5`, `xrootd6`); `AKSTREAM_XRDCL=/path/to/libXrdCl.so.N` points to another
client when no `xrootd` package is importable.

**Build.** For a development install: `pip install -e .[test]`, `python setup.py build_ext --inplace`, or `./build.sh`
(in place, the sources compiled in parallel; the LCG_110 view has nanobind). The C++ is one extension,
`akstream._core` (submodules `hep`, `exec`, `rows`, `io`), plus the two `root://` plugins. The kernels are compiled
without fused multiply-add (`-ffp-contract=off`) and without the sin + cos -> sincos fusion (glibc's `sincos` rounds
differently) so its floating point matches numpy exactly.
`AKSTREAM_STATIC_LIBSTDCXX=1` links libstdc++ statically (for a build used where the compiler runtime is absent).

## Tests

    pip install -e .[test,onnx]
    pytest                                   # vs plain awkward / numpy on synthetic NanoAOD-like trees

The tests that compare with ROOT itself (GenVector arithmetic) run when PyROOT is importable and are skipped otherwise.

## License

BSD 3-Clause, see [LICENSE](LICENSE). akstream depends on awkward, numpy, hist, boost-histogram and
cloudpickle (all BSD-3-Clause), is built with nanobind (BSD-3-Clause) and links the compression libraries
libdeflate (MIT), zstd (BSD), liblzma (0BSD) and liblz4 (BSD-2); for `root://` it uses the XRootD client (LGPL-3) of
the `xrootd` package, and `akstream/cpp/xrootd5`, `xrootd6` hold unmodified XRootD client headers (LGPL-3, with their
license files). `akstream.root` is a C++ port of rootrs.
