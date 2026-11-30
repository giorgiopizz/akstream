"""akstream: streaming, pandas-like analysis of ROOT trees with awkward arrays.

    import akstream as aks

    df = aks.read_root("skims/*.root", "Events", step=200_000)
    df["ht"] = aks.sum(df.Jet.pt[df.Jet.pt > 25], axis=1)
    df.vary(["Jet_pt", "Jet_mass"], up=["Jet_pt_jer_up", "Jet_mass_jer_up"], down=["Jet_pt_jer_down", "Jet_mass_jer_down"],
            name="jer")
    sel = df.filter("mll > 110 && mll < 150")
    h = aks.varied(sel.hist("ht", bins=50, range=(0, 500), weight="genWeight"))
    aks.compute(h, workers=8)            # {"nominal": Hist, "jer:up": Hist, ...}

Every awkward function is available lazily as aks.<name> (aks.sum, aks.num, aks.firsts, aks.pad_none, ...); the ones
that act on each field (pad_none, fill_none, firsts, ...) also take a collection and return one. akstream.hep kernels
take lazy columns too (hep.max_mass_pair(df.Jet), hep.pick(df.Jet.pt, idx, 0)).
"""
import builtins
import os as _os
import warnings as _warnings
from importlib import metadata as _metadata

import awkward as _ak
import numpy as _np

from .eager_mode import eager, value
from . import eager_mode as _eager
from .engine import compute, last_failed, last_stats, varied
from .explain import explain
from .external import Correction, Elementwise, correction, elementwise
from .expr import Collection, Expr, call, zip_record
from .frame import Frame
from .io import ArraysDataset, Dataset, Friend, ParquetDataset, ReplicaMismatch, SamplesDataset
from .results import IntCategory, Regular, Variable, to_hist
from . import root
from . import vector as _vector

try:
    __version__ = _metadata.version("akstream")
except _metadata.PackageNotFoundError:  # a source tree that is not installed (python setup.py build_ext --inplace)
    __version__ = "unknown"

__all__ = ["read_root", "read_samples", "read_parquet", "from_arrays", "to_hist", "compute", "varied", "apply", "onnx", "checkpoint", "checked", "Frame", "Expr", "Collection",
           "Friend", "ReplicaMismatch", "IntCategory", "Regular", "Variable", "last_stats", "last_failed", "zip", "p4", "collins_soper", "delta_r", "eager", "value"]


def read_root(files, tree="Events", step=200_000, entry_start=0, entry_stop=None, threads=0, friends=None,
              rdf_compatible=False, remote_strategy=0, retries=3, retry_delay=10.0, timeout=30.0):
    """a Frame over the TTree `tree` of `files` (a path, a glob, a list, or 'file.root:tree'; local paths, http:// and
    root:// URLs, read by akstream.root). An entry of the list
    that is itself a list holds replicas of one file ([[url1, url2], ...], the first naming it): a failed open or read
    moves on to the next replica at once, and a replica that works stays in use; a chunk fails (remote_strategy) only
    when every replica failed. Replicas must be identical: another number of entries raises ReplicaMismatch.

    step     entries per chunk (memory scales with it)
    threads  decompression threads per process (0: the calling thread)
    friends  {tree name: files or aks.Friend(files, match={friend branch: main branch})}: friend trees
             (TTree::AddFriend), one file per main file in the same order, with the same entries; their branches are
             columns too; `match` branches are checked to agree entry by entry
    rdf_compatible  evaluate as C++ / RDataFrame code does, to reproduce it bit for bit: float literals in expression
             strings are doubles ("x > 0.02", "0.5 * x" on a float32 x are evaluated in double; NumPy's default keeps
             the column's float32), and 4-vectors / hep.max_mass_pair use ROOT's GenVector PtEtaPhiMVector arithmetic
             (vector.RootP4) instead of plain cartesian sums. Results differ only in the last bits.
    remote_strategy  what to do with a chunk (or file) that cannot be read, e.g. an xrootd timeout:
             0 / "raise"  raise at the first one (default)
             1 / "skip"   skip it and go on
             2 / "retry"  go on with the other chunks, then retry it: `retries` rounds, `retry_delay` seconds apart;
                          still failing: skipped
             The skipped chunks are in aks.last_failed after the run, as records {"file", "start", "stop", "error",
             ...}: read_root(aks.last_failed, ...) is a frame over exactly those chunks (to process them later and add
             the results). The results of a run with skipped chunks are those of the other chunks; with "retry", the
             rows of a retried chunk come after the others in to_root / collect.
    `files` may also be such a list of records.
    timeout  seconds per request to the file server (an open, a stat, one vector read: not per chunk; whole seconds,
             rounded up, as the XRootD client takes them), so that a server that stops answering raises (and
             remote_strategy applies) instead of hanging for XRootD's 30 minutes; raise it for a slow link with large
             chunks; None: no limit (XRootD's own default for root://)
    """
    ds = Dataset(files, tree, step, entry_start, entry_stop, threads, friends, rdf_compatible, remote_strategy, retries,
                 retry_delay, timeout)
    return Frame(ds, ds.root)


def read_samples(samples, tree="Events", step=200_000, threads=0, rdf_compatible=False, remote_strategy=0, retries=3,
                 retry_delay=10.0, timeout=30.0):
    """a Frame over several samples: {name: {"files": ..., "tree": ..., "step": ..., constant: value, ...}} (tree and
    step default to the arguments; every other key is a constant column of that sample: xs, is_data, ...).

    df.sample         the sample of each row; df.sample == "DY" in selections
    df.xs             a constant: its value on the rows of each sample (a constant named as a branch stands in for it
                      on that sample: {"data": {"files": ..., "genWeight": 1.0}})
    results           per sample: a histogram is {sample: hist} ({sample: {variation: hist}} with aks.varied; a
                      variation runs on the samples whose files have its branches); aks.to_hist(h) gives one hist with
                      a sample axis. collect is over every sample (with the sample column); to_root / to_parquet write
                      one file with a "sample" column, or one per sample with {sample} in the path
    df.sum(...) in an expression (df.genWeight * df.xs / df.sum("genWeight")): per sample; when it only scales
                      histogram / sum weights it is applied at the end of the same pass, else (a selection, a written
                      column) it needs a pass of its own before (with a warning)
    A chunk never mixes samples. A branch missing from a sample's files is an error when that sample's chunks need it
    (a selection does not avoid the read): give it as a constant of that sample.
    files, remote_strategy, retries, retry_delay, timeout: as read_root (replica lists too)"""
    ds = SamplesDataset(samples, tree, step, threads, rdf_compatible, remote_strategy, retries, retry_delay, timeout)
    return Frame(ds, ds.root)


def read_parquet(files, step=200_000, entry_start=0, entry_stop=None, threads=0, rdf_compatible=False):
    """a Frame over flat-ntuple parquet files (a path, a glob or a list): one row per entry, columns of numbers,
    booleans or lists of them (NanoAOD-style nJet, Jet_pt, Jet_eta, ...: collections as in read_root). Other columns
    (strings, nested records) are skipped with a warning. Needs pyarrow.

    step     rows per chunk (chunks need not align with the files' row groups: a row group is decoded once)
    entry_start, entry_stop  the row range, with a single file (as read_root)
    threads  0: decode on this thread; otherwise pyarrow's thread pool
    rdf_compatible  as read_root
    Columns with None (parquet nulls) come as awkward option types; df.to_parquet writes this layout back."""
    ds = ParquetDataset(files, step, entry_start, entry_stop, threads, rdf_compatible)
    return Frame(ds, ds.root)


def from_arrays(data, step=200_000, rdf_compatible=False):
    """a Frame over arrays in memory: a dict {name: array} (numpy, or awkward for lists), an awkward record array, or a
    pandas DataFrame; one entry per row. Record fields become name_field columns, so df.to_awkward(["Jet", ...]) comes
    back with its collections. Everything works as on a file (vary, hist, to_root, workers); `step` rows per chunk."""
    ds = ArraysDataset(data, step, rdf_compatible)
    return Frame(ds, ds.root)


def apply(fn, *args, name=None, when=None, trace=None, **kwargs):
    """a row-local user function of lazy columns: fn(*values, **kwargs) must return one value per input row (an array,
    or a dict of arrays: then e["name"] is one of its columns) and row i must depend only on row i of the inputs. Under
    a variation it is recomputed only on the rows whose inputs really changed (it is treated as expensive).

    when: optional list of expressions that decide, row by row, whether the output can change (e.g. the selected jets,
    for a function of all the jets that only uses the selected ones): under a variation fn is recomputed only where one
    of them changed, and still receives `args`. A promise about fn; compute(validate=...) checks it.

    trace: first call fn on the lazy columns themselves (default: on, unless AKSTREAM_TRACE=0; never with `when`).
    If everything fn does is something lazy columns support (awkward functions, numpy ufuncs, indexing, arithmetic),
    the result is that graph of akstream operations: each runs its fast path (akstream.jagged), element-wise steps are
    fused, and a variation recomputes it node by node. Anything else (a Python branch on values, a numpy function that
    is not row-local, a result that is not a column) falls back to the opaque call of fn. The columns are the same
    either way (the same awkward / numpy operations on the same inputs); histograms under a sparse variation can
    differ in the last bits (another set of rows is corrected)."""
    label = name or getattr(fn, "__name__", "apply")
    why = "trace=False" if not (TRACE if trace is None else trace) else "when=... (never traced)" if when is not None \
        else None
    if why is None:
        traced, why = _trace(fn, args, kwargs)
        if traced is not None:
            _warnings.warn(f"aks.apply({label}): it traced into lazy operations, so apply adds nothing: call {label} "
                           f"on the lazy columns directly (or define the columns in a plain function of the frame)",
                           ApplyWarning, stacklevel=3 if getattr(fn, "_akstream_chunk", False) else 2)
            return traced
    out = call(fn, *args, _name=label, _expensive=True, **kwargs)
    out.node.opaque = getattr(fn, "_akstream_opaque", "apply")
    out.node.trace_error = why
    if when is not None:
        triggers = [w.node for w in when]
        if any(t.space is not out.node.space for t in triggers):
            raise ValueError("apply(when=...): the trigger columns must be in the same selection as the inputs")
        out.node.set_trigger(triggers)
    return out


TRACE = _os.environ.get("AKSTREAM_TRACE", "1") != "0"  # on by default; AKSTREAM_TRACE=0: opaque calls


class ApplyWarning(UserWarning):
    """an aks.apply that was not needed (the function traced into lazy operations)."""


def _trace(fn, args, kwargs):
    """fn(*args, **kwargs) on the lazy columns: (its result, None) when that is a column (or a dict of columns), else
    (None, why it is not)."""
    try:
        with _eager.suspended():  # the graph of fn must not depend on eager mode (evaluated once it is known)
            out = fn(*args, **kwargs)
    except Exception as err:  # an operation lazy columns do not support: the opaque call
        text = str(err).strip().splitlines()[0] if str(err).strip() else ""
        return None, f"{type(err).__name__}: {text[:160]}" if text else type(err).__name__
    if isinstance(out, (Expr, Collection)):
        return out, None
    if isinstance(out, dict) and out and all(isinstance(v, (Expr, Collection)) for v in out.values()):
        return call(_columns, _name=getattr(fn, "__name__", "apply"), **out), None
    return None, f"returned {type(out).__name__}, not lazy columns"


def _columns(**columns):
    return columns


def _lazy(*args):
    from .graph import _nodes_in
    return any(True for _ in _nodes_in(_unwrap_all(args)))


def _unwrap_all(args):
    from .expr import _unwrap
    return _unwrap(args)


def p4(pt, eta=None, phi=None, mass=None, rdf_compatible=None, **fields):
    """Lorentz vectors from (pt, eta, phi, mass): a column of akstream.vector.P4 (lazy) for frame columns, a P4 for
    arrays. (mu1 + mu2).mass, .pt, .eta, .phi, .px ... are columns as well. rdf_compatible: ROOT's PtEtaPhiMVector
    arithmetic (vector.RootP4), bit for bit as RDataFrame code (default: the read_root setting for columns, else
    False). Extra fields are carried along: aks.p4(..., pdgId=df.mu1_pdgId) has mu1.pdgId (a sum of vectors has
    none). One argument: a collection or record with pt, eta, phi, mass fields (aks.p4(df.Jet), aks.p4(hep.nth(df.Jet,
    0))). None components (an event without that object) give None kinematics."""
    if eta is None and phi is None and mass is None:
        rec = pt
        get = (lambda f: rec[f]) if isinstance(rec, (dict, _ak.Array)) else (lambda f: getattr(rec, f))
        pt, eta, phi, mass = (get(f) for f in ("pt", "eta", "phi", "mass"))
    elif eta is None or phi is None or mass is None:
        raise TypeError("p4: give pt, eta, phi and mass, or one collection / record with those fields")
    _vector.check_fields(fields)
    if _lazy(pt, eta, phi, mass, *fields.values()):
        if rdf_compatible is None:
            rdf_compatible = _dataset_of(pt, eta, phi, mass).rdf_compatible
        return call(_vector.p4, pt, eta, phi, mass, rdf_compatible=rdf_compatible, _name="p4", **fields)
    return _vector.p4(pt, eta, phi, mass, rdf_compatible=bool(rdf_compatible), **fields)


def _dataset_of(*args):
    from .expr import _space_of
    return _space_of(_unwrap_all(args), {}).dataset


def _collins_soper(l1, l2, charge1):
    phi, cos_theta = _vector.collins_soper(l1, l2, charge1)
    return {"phi": phi, "cos_theta": cos_theta}


def collins_soper(l1, l2, charge1):
    """(phi_CS, cos theta_CS) of a lepton pair (l1 is the positive lepton where charge1 > 0)."""
    if _lazy(l1, l2, charge1):
        cs = call(_collins_soper, l1, l2, charge1, _name="collins_soper")
        return cs["phi"], cs["cos_theta"]
    return _vector.collins_soper(l1, l2, charge1)


def delta_r(a, b):
    """Delta R of two 4-vector columns."""
    if _lazy(a, b):
        return call(_vector.delta_r, a, b, _name="delta_r")
    return _vector.delta_r(a, b)


def _checked(value, condition, message):
    ok = _np.asarray(condition)
    if not ok.all():
        bad = int(_np.flatnonzero(~ok)[0])
        raise ValueError(f"{message} ({int((~ok).sum())} rows, the first at row {bad} of the chunk)")
    return value


def checked(value, condition, message):
    """value, after checking that `condition` holds on every row (else ValueError(message) when it is computed)."""
    return call(_checked, value, condition, message=message, _name="checked")


def checkpoint(expr):
    """mark a column as worth comparing with nominal under a variation: what reads it is recomputed only on the rows
    where its value changed (as before an expensive node)."""
    expr.node.checkpoint = True
    return expr


class OnnxModel:
    """an onnxruntime model applied to stacked float32 inputs; the session is created lazily in each process.
    output: an index or a name, or a list of them (then a dict name -> array). free_batch: a model exported with a fixed
    batch size gets a free batch dimension (in memory) so that every row is scored in one call."""
    _akstream_opaque = "onnx"

    def __init__(self, path, input_name=None, output=0, threads=1, transform=None, free_batch=False):
        self.path, self.input_name, self.output, self.threads = path, input_name, output, threads
        self.transform, self.free_batch = transform, free_batch
        self._session = None
        self._pid = None
        self.__name__ = f"onnx:{path}"

    def __getstate__(self):
        return {k: v for k, v in self.__dict__.items() if k != "_session"} | {"_session": None}

    def session(self):
        import os
        if self._session is None or self._pid != os.getpid():  # never reuse a session across fork
            import onnxruntime as ort
            self._pid = os.getpid()
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.threads
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            model = self.path
            if self.free_batch:
                import onnx
                proto = onnx.load(self.path)
                for tensor in list(proto.graph.input) + list(proto.graph.output):
                    dim = tensor.type.tensor_type.shape.dim[0]
                    dim.ClearField("dim_value")
                    dim.dim_param = "n"
                model = proto.SerializeToString()
            self._session = ort.InferenceSession(model, opts)
        return self._session

    def __call__(self, *columns):
        import numpy as np
        x = np.stack([np.asarray(c, np.float32) for c in columns], axis=1)
        if self.transform is not None:
            x = self.transform(x)
        s = self.session()
        name = self.input_name or s.get_inputs()[0].name
        names = [o.name for o in s.get_outputs()]
        wanted = list(self.output) if isinstance(self.output, (list, tuple)) else [self.output]
        keys = [names[w] if isinstance(w, int) else w for w in wanted]
        if len(x):
            outputs = {k: v for k, v in builtins.zip(names, s.run(None, {name: x}))}  # (aks.zip shadows zip here)
        else:  # no row: onnxruntime may refuse an empty batch
            outputs = {k: np.zeros((0, 1), np.float32) for k in keys}

        def column(out):
            if not len(x):  # reshape(0, -1) is ambiguous
                return np.zeros(0, out.dtype)
            return out.reshape(len(x), -1)[:, 0] if out.ndim > 1 and out.shape[1] == 1 else out
        if isinstance(self.output, (list, tuple)):
            return {k: column(outputs[k]) for k in keys}
        return column(outputs[keys[0]])


def onnx(path, inputs, input_name=None, output=0, threads=1, transform=None, free_batch=False):
    """score an ONNX model on the listed input columns (stacked as float32 in order). output: an index or name, or a
    list of them (a dict column: e["name"]); free_batch: make a fixed batch dimension free (models exported with 1)."""
    model = OnnxModel(path, input_name, output, threads, transform, free_batch)
    return apply(model, *inputs, name=f"onnx:{path.rsplit('/', 1)[-1]}", trace=False)


def zip(fields, counts=None, **kwargs):  # noqa: A001 (mirrors ak.zip)
    """lazy ak.zip of columns: a Collection whose fields stay separate until a record is really needed. With ak.zip's
    options (with_name="Momentum4D", behavior=..., depth_limit=...): the lazy ak.zip, a column of records with that
    behavior (scikit-hep vector's methods and properties work on it: v.mass, v.deltaR(w), v1 + v2)."""
    if not kwargs and isinstance(fields, dict) and all(isinstance(v, Expr) and not v.node.unaligned
                                                       for v in fields.values()):
        return zip_record(fields, counts)
    if counts is not None:
        raise TypeError("aks.zip(counts=...) only for a plain zip of columns (no ak.zip options)")
    return call(_zip, fields, _name="zip", **kwargs)


def _zip(fields, **kwargs):
    _ensure_behavior(kwargs.get("with_name"))
    return _ak.zip(fields, **kwargs)


def _ensure_behavior(with_name):
    """scikit-hep vector's awkward behaviors, registered in this process when a record name is one of them (worker
    processes start without the parent's vector.register_awkward())."""
    if with_name is None or with_name in _ak.behavior:
        return
    if with_name.startswith(("Momentum", "Vector")):
        try:
            import vector
        except ImportError:
            return
        vector.register_awkward()


_wrapped = {}
# awkward functions applied field by field when given a collection (the result is a collection)
_FIELDWISE = {"pad_none", "fill_none", "firsts", "singletons", "drop_none", "mask", "is_none", "values_astype"}
# awkward functions that mix rows when they act on the outermost axis (axis=None, 0, or -1 of a flat array)
_AXIS_FUNCTIONS = {"sum", "prod", "any", "all", "count", "count_nonzero", "min", "max", "argmin", "argmax", "mean",
                   "std", "var", "moment", "ptp", "softmax", "sort", "argsort", "local_index", "run_lengths",
                   "combinations", "argcombinations", "cartesian", "argcartesian", "flatten", "ravel", "cumsum",
                   "linear_fit", "corr", "covar", "nansum", "nanprod", "nanmin", "nanmax", "nanargmin", "nanargmax",
                   "nanmean", "nanstd", "nanvar", "firsts", "singletons", "pad_none", "num"}
# (ak.unflatten(values, counts) with its default axis=0 is how the objects of ak.flatten come back to rows; on a row
# column it changes the number of rows, which the row check refuses)


class _AxisChecked:
    """ak.<fn> that refuses to act across rows (the outermost axis) at run time."""

    def __init__(self, name, fn):
        import inspect
        self.name, self.fn = name, fn
        self.awkward_function = fn  # its fast path in akstream.jagged (execute._apply)
        self.__name__ = name
        self._sig = inspect.signature(fn)

    def __call__(self, *args, **kwargs):
        bound = self._sig.bind_partial(*args, **kwargs)
        axis = bound.arguments.get("axis", self._sig.parameters["axis"].default)
        first = next((a for a in bound.args if hasattr(a, "ndim")), None)
        ndim = first.ndim if first is not None else 1
        if axis is None or (axis if axis >= 0 else ndim + axis) == 0:
            from .execute import NonLocalError
            raise NonLocalError(f"aks.{self.name}(axis={axis}) on a {ndim}-dimensional column acts across rows: use "
                                f"axis=1 (per row), or a result (df.sum, df.hist) for totals")
        return self.fn(*args, **kwargs)


# awkward functions that return a tuple of arrays: one lazy column per array
_TUPLES = {"broadcast_arrays", "broadcast_fields", "unzip"}
_as_columns = {}


def _tuple_result(name, fn, args, kwargs):
    if name == "unzip":
        x = args[0]
        if isinstance(x, Collection):
            return tuple(x.field(f) for f in x.fields)
        from .infer import Unknown, empty_value
        try:
            fields = _ak.fields(empty_value(x.node))
        except Unknown:
            raise TypeError("ak.unzip of a lazy column whose fields are not known before computing it: take the "
                            "fields by name (x['a'], x.b)") from None
        return tuple(x[f] for f in fields) if fields else (x,)
    run = _as_columns.get(name)
    if run is None:
        def run(*a, **k):
            return {str(i): v for i, v in enumerate(fn(*a, **k))}
        run.__name__ = name
        _as_columns[name] = run
    out = call(run, *args, _name=name, **kwargs)
    return tuple(out[str(i)] for i in range(len(args)))


def _fieldwise(fn, coll, args, kwargs):
    """fn on every field of a collection: a collection (counts from its first field when computed)."""
    fields = coll.fields
    return Collection(coll.space, fields, lambda f: fn(coll.field(f), *args, **kwargs), None, getattr(coll, "_name", None))


def __getattr__(name):
    """aks.<awkward function>: the lazy version."""
    fn = getattr(_ak, name, None)
    if fn is None or not callable(fn) or name.startswith("_"):
        raise AttributeError(f"module 'akstream' has no attribute {name!r}")
    w = _wrapped.get(name)
    if w is None:
        import inspect
        target = fn
        if name in _AXIS_FUNCTIONS and "axis" in inspect.signature(fn).parameters:
            target = _AxisChecked(name, fn)

        def w(*args, **kwargs):
            if name in _FIELDWISE and args and isinstance(args[0], Collection):
                return _fieldwise(w, args[0], args[1:], kwargs)
            if name in _TUPLES:
                return _tuple_result(name, fn, args, kwargs)
            return call(target, *args, _name=name, **kwargs)
        w.__name__ = name
        w.__doc__ = f"lazy ak.{name}\n\n" + (fn.__doc__ or "")
        _wrapped[name] = w
    return w
