"""Per-chunk evaluation of the nominal values (ChunkContext): every needed node is computed once per chunk and
memoised. A selection space stores the root row ids of its rows (`index`), so that rows can be matched across spaces.
The variations are evaluated on top of it by fused.py (SubContext: the affected nodes on the rows that change).
"""
import operator
import sys
import time
import types

import awkward as ak
import numpy as np

from . import jagged
from . import rows as R
from .graph import Call, Scalar, Source, Take, Zip, _nodes_in, resolve

sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))

_MISSING = object()


class NonLocalError(RuntimeError):
    pass


def _call_args(node, value):
    """resolved arguments of a Call node."""
    return resolve(node.args, value), resolve(node.kwargs, value)


def _apply(fn, args, kwargs):
    """fn(*args, **kwargs), on the flat contents when the jagged arguments allow it (jagged.py: same result as awkward,
    without its broadcasting machinery)."""
    if fn is operator.getitem and len(args) == 2 and isinstance(args[0], ak.Array) and isinstance(args[1], ak.Array):
        out = jagged.mask(args[0], args[1])
        if out is None:
            out = jagged.index(args[0], args[1])
        if out is None:
            out = jagged.pick(args[0], args[1])
        if out is not None:
            return out
    target = getattr(fn, "awkward_function", fn)  # aks.<name> wraps some awkward functions (an axis check)
    if isinstance(target, types.FunctionType):
        fast = jagged.FUNCTIONS.get(target)
        if fast is not None:
            out = fast(*args, **kwargs)
            if out is not None:
                return out
    out = jagged.elementwise(fn, args, kwargs)
    return fn(*args, **kwargs) if out is None else out


def _check_length(node, value, n):
    if isinstance(value, dict):  # several columns (aks.apply returning a dict)
        for v in value.values():
            _check_length(node, v, n)
        return value
    if isinstance(value, (np.ndarray, ak.Array)):
        if len(value) != n and not node.unaligned:
            raise NonLocalError(f"{node!r} returned {len(value)} rows for {n} input rows: expressions must be row-local "
                                f"(axis=1 reductions, elementwise maths); use a result (df.sum, df.hist) for reductions")
        return value
    if np.isscalar(value) or isinstance(value, np.generic):
        raise NonLocalError(f"{node!r} returned a single value for {n} rows: expressions must be row-local; use a "
                            f"result (df.sum, df.hist) for reductions")
    raise TypeError(f"{node!r} returned a {type(value).__name__}, not an array")


def _static_dtype(node):
    """the numpy dtype of a node's (flat) values when it is known without computing it."""
    while True:
        if isinstance(node, Source):
            return node.dtype
        if isinstance(node, Take):
            node = node.parent
            continue
        if isinstance(node, Call) and node.name == "getitem" and node.args and hasattr(node.args[0], "space"):
            node = node.args[0]
            continue
        return None


def make_record(fields, length, counts, dtypes):
    """an awkward record array whose fields are only computed when touched.

    fields: name -> callable returning the field values (numpy per row, or jagged awkward per object)
    counts: numpy counts per row for a jagged collection, None for a per-row record
    dtypes: name -> numpy dtype or None (unknown: computed now)
    """
    contents, container = [], {}
    for i, (name, fn) in enumerate(fields.items()):
        dtype = dtypes.get(name)
        if dtype is None:
            values = fn()
            flat = np.asarray(ak.flatten(values, axis=1) if counts is not None else values)
            dtype = flat.dtype
            container[f"f{i}-data"] = flat
        else:
            container[f"f{i}-data"] = _flat_loader(fn, counts is not None, dtype)
        contents.append({"class": "NumpyArray", "primitive": ak.types.numpytype.dtype_to_primitive(np.dtype(dtype)),
                         "form_key": f"f{i}"})
    record = {"class": "RecordArray", "fields": list(fields), "contents": contents}
    if counts is None:
        form = record
    else:
        offsets = np.zeros(len(counts) + 1, np.int64)
        np.cumsum(counts, out=offsets[1:])
        container["o-offsets"] = offsets
        form = {"class": "ListOffsetArray", "offsets": "i64", "content": record, "form_key": "o"}
    return ak.from_buffers(ak.forms.from_dict(form), length, container, buffer_key="{form_key}-{attribute}")


def _flat_loader(fn, jagged, dtype):
    def load():
        values = fn()
        if jagged:
            values = ak.flatten(values, axis=1)
        return np.ascontiguousarray(np.asarray(values), dtype=dtype)
    return load


def _masks(space, known):
    """the selection masks still needed to know the rows of `space` (`known`: spaces whose rows are computed)."""
    return [s.mask for s in space.ancestors() if s.mask is not None and s.id not in known]


def _deps(node, known):
    if isinstance(node, Source):
        return []
    if isinstance(node, Call):
        return list(_nodes_in((node.args, node.kwargs))) + _masks(node.space, known)
    if isinstance(node, Take):
        return [node.parent] + _masks(node.space, known)
    if isinstance(node, Zip):
        return ([node.counts] if node.counts is not None else []) + _masks(node.space, known)
    return list(node.inputs())


class ChunkContext:
    """nominal values of one chunk. With `subst` (node id -> node) it evaluates a variation by brute force (every
    affected node recomputed on every row): the reference the variation engine is validated against. The alternatives
    themselves are computed from nominal values, in `nominal` (a context of the same chunk without substitutions, made
    when first needed), as the variation engine does: an alternative may read the column it replaces
    (vary("Muon_pt", up="Muon_pt * 1.002"))."""

    phase = "nominal"  # a variation pass: "variation" (the opaque-call counters)

    def __init__(self, chunk, subst=None, consumers=None, stats=None, nominal=None):
        self.chunk = chunk
        self.stats = stats  # the run's stats: opaque calls counted there (None: not counted, e.g. brute force)
        self.n = chunk.n
        self.values = {}
        self._remaining = dict(consumers) if consumers is not None else None
        self._local = {}
        self._index = {}
        self._inverse = {}
        self._rows_of = {}
        self.subst = subst or {}
        self._alts = {a.id for a in self.subst.values()}
        self._nominal = nominal

    # ------------------------------------------------------------ spaces
    def local_index(self, space):
        """positions, in the parent space, of the rows of `space`."""
        li = self._local.get(space.id)
        if li is None:
            mask = self.value(space.mask)
            if not (isinstance(mask, np.ndarray) and mask.dtype == bool and mask.ndim == 1):
                raise TypeError(f"a selection mask must be one boolean per row, got {type(mask).__name__} "
                                f"{getattr(mask, 'dtype', '')}")
            li = self._local[space.id] = np.flatnonzero(mask)
        return li

    def index(self, space):
        """root row ids of the rows of `space` (None for the root space: the identity)."""
        if space.is_root:
            return None
        ids = self._index.get(space.id)
        if ids is None:
            li = self.local_index(space)
            parent = self.index(space.parent)
            ids = self._index[space.id] = li if parent is None else parent[li]
        return ids

    def size(self, space):
        return self.n if space.is_root else len(self.local_index(space))

    def value_at(self, node, space):
        """nominal values of `node` on the rows of `space` (node's own space, or a selection below it)."""
        if node.space is space:
            return self.value(node)
        key = (node.space.id, space.id)
        pos = self._rows_of.get(key)
        if pos is None:
            pos = self._rows_of[key] = self.positions(node.space, self.index(space))
        return R.take(self.value(node), pos)

    def inverse(self, space):
        """root id -> position in the space's rows (-1 if not a row): positions and membership as one gather."""
        inv = self._inverse.get(space.id)
        if inv is None:
            ids = self.index(space)
            inv = np.full(self.n, -1, np.int64)
            inv[ids] = np.arange(len(ids))
            self._inverse[space.id] = inv
        return inv

    def positions(self, space, ids):
        """positions of root ids (rows of `space`) in the space's nominal values."""
        if space.is_root:
            return ids
        if len(ids) < 64:
            return np.searchsorted(self.index(space), ids)
        return self.inverse(space)[ids]

    def is_row(self, space, ids):
        """mask over ids: the root id is a nominal row of `space`."""
        if space.is_root:
            return np.ones(len(ids), bool)
        if len(ids) < 64:
            return R.member(ids, self.index(space))
        return self.inverse(space)[ids] >= 0

    # ------------------------------------------------------------ values
    def value(self, node):
        """the value of `node`, its dependencies first, with an explicit stack: deep recursion would make the Python
        interpreter map and unmap 16 kB frame-stack chunks over and over (a page fault storm)."""
        v = self.values.get(node.id, _MISSING)
        if v is not _MISSING:
            return v
        values = self.values
        stack = [node]
        while stack:
            n = stack[-1]
            if n.id in values:
                stack.pop()
                continue
            missing = [d for d in self._deps(n) if d.id not in values]
            if missing:
                stack.extend(missing)
                continue
            stack.pop()
            values[n.id] = self._compute(n) if n.id not in self._alts else self._nominal_context().value(n)
            if self._remaining is not None:
                self.release(n.inputs())
        return values[node.id]

    def _deps(self, node):
        """the nodes `node` is computed from (and the selection masks its rows come from)."""
        alt = self.subst.get(node.id)
        if alt is not None:
            return [alt]
        if node.id in self._alts:  # computed in the nominal context
            return []
        return _deps(node, self._local)

    def _nominal_context(self):
        if self._nominal is None:
            self._nominal = ChunkContext(self.chunk)
        return self._nominal

    def release(self, nodes):
        """one consumer of each node is done: free the values nobody else will read."""
        if self._remaining is None:
            return
        for i, n in {n.id: n for n in nodes if n is not None}.items():
            if i not in self._remaining:  # not counted (e.g. the inputs of a variation's alternative): kept
                continue
            left = self._remaining[i] - 1
            self._remaining[i] = left
            if left <= 0:
                self.values.pop(i, None)
                if isinstance(n, Source):
                    self.chunk.arrays.pop(n.branch, None)

    def _compute(self, node):
        alt = self.subst.get(node.id)
        if alt is not None:
            return self.value(alt)
        if isinstance(node, Source):
            return self.chunk.get(node.branch)
        if isinstance(node, Scalar):
            ds = self.chunk.reader.dataset
            return node.value_for(ds.sample_of(self.chunk.path) if hasattr(ds, "sample_of") else None)
        if isinstance(node, Call):
            args, kwargs = _call_args(node, self.value)
            if node.opaque is not None and self.stats is not None:
                t0 = time.perf_counter()
                out = _check_length(node, R.normalize(_apply(node.fn, args, kwargs)), self.size(node.space))
                key = f"opaque.{node.id}.{self.phase}"
                self.stats[key + "_rows"] += self.size(node.space)
                self.stats[key + "_seconds"] += time.perf_counter() - t0
                return out
            return _check_length(node, R.normalize(_apply(node.fn, args, kwargs)), self.size(node.space))
        if isinstance(node, Take):
            return R.take(self.value(node.parent), self.local_index(node.space))
        if isinstance(node, Zip):
            counts = None if node.counts is None else np.asarray(self.value(node.counts))
            fields = {f: (lambda n=n: self.value(n)) for f, n in node.fields.items()}
            if counts is None and node.fields:
                first = self.value(next(iter(node.fields.values())))
                if not isinstance(first, np.ndarray):
                    counts = np.asarray(ak.num(first, axis=1))
            dtypes = {f: _static_dtype(n) for f, n in node.fields.items()}
            return make_record(fields, self.size(node.space), counts, dtypes)
        raise TypeError(node)

