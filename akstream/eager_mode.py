"""Eager mode (debugging): every lazy column is also computed as soon as it is defined, on one chunk of the input.

    aks.eager()                      # on: the first chunk of the input (all its `step` entries)
    df["ht"] = aks.sum(df.Jet.pt[df.Jet.pt > 25], axis=1)   # computed now: an error raises on this line
    df.ht                            # Expr(...) on entries [0, 200000) of file.root: [312.5, 87.1, ...]
    aks.value(df.ht)                 # the numpy / awkward values (also without eager mode: computed then)
    aks.value(df.ht, variation="jes:up")
    with aks.eager(entries=1000): ...   # only the first 1000 entries; aks.eager(False) switches it off

The graph is the same as without eager mode (the values are kept on the side, per dataset), so the code that runs
eagerly runs unchanged in compute() over every file: a lazy column still has no truth value and no length. Results
(df.hist, df.sum) are not filled eagerly; their columns are. A sum inside an expression (df.genWeight /
df.sum("genWeight")) is the sum over the eager chunk (with a warning). AKSTREAM_EAGER=1 switches it on at import
(AKSTREAM_EAGER=<n>: the first n entries).

One chunk context per dataset holds every value it computed (no value is freed: memory grows with the number of
columns looked at); the branches are read when first needed, the whole chunk at once.
"""
import contextlib
import os
import warnings
import weakref

import awkward as ak
import numpy as np

from .execute import ChunkContext
from .graph import Call, Scalar, walk

ON = False
ENTRIES = None  # None: the whole first chunk
SAMPLE = None  # several samples (read_samples): the first chunk of this sample (None: of the first one)
_suspended = 0
_contexts = weakref.WeakKeyDictionary()  # dataset -> EagerContext


class EagerContext(ChunkContext):
    """the values of the eager chunk of one dataset; variations evaluated by brute force on demand (contexts of their
    own, sharing the chunk's branches)."""

    def __init__(self, dataset, chunk=None, where=None, subst=None, nominal=None):
        if chunk is None:
            chunk, where = _read_chunk(dataset)
        super().__init__(chunk, subst=subst, nominal=nominal)
        self.dataset, self.where = dataset, where
        self._varied = {}

    def _compute(self, node):
        if isinstance(node, Scalar) and node.id not in self.subst:
            r = node.result
            acc = r._fill_with(lambda n: self.value_at(n, r.space), self.size(r.space))
            warnings.warn(f"akstream eager mode: {type(r).__name__.lower()} {getattr(r, 'name', '') or ''} in an "
                          f"expression is computed over the eager chunk only ({self.where})", RuntimeWarning,
                          stacklevel=2)
            return float(acc.sumw[0])
        return super()._compute(node)

    def varied(self, variation, node):
        """the value of `node` under `variation` (every varied node above it replaced by its alternative)."""
        subst = {n.id: n.variations[variation] for n in walk([node]) if variation in n.variations}
        if not subst:
            known = sorted({v for n in walk([node]) for v in n.variations})
            raise KeyError(f"variation {variation!r} does not change {node!r}; the variations above it: {known}")
        key = (variation, frozenset(subst))
        ctx = self._varied.get(key)
        if ctx is None:
            ctx = self._varied[key] = EagerContext(self.dataset, self.chunk, self.where, subst, nominal=self)
        return ctx.value(node)


def _read_chunk(dataset):
    chunks = dataset.chunks()
    if SAMPLE is not None:
        if SAMPLE not in getattr(dataset, "sample_names", ()):
            raise ValueError(f"aks.eager(sample={SAMPLE!r}): no such sample in {getattr(dataset, 'sample_names', [])}")
        chunks = [c for c in chunks if dataset.sample_of(c[0]) == SAMPLE]
    if not chunks:
        raise ValueError("akstream eager mode: the input has no entries")
    path, start, stop = chunks[0]
    if ENTRIES is not None:
        stop = min(stop, start + int(ENTRIES))
    chunk = dataset.reader(()).read(path, start, stop)  # nothing prefetched: each branch read when first needed
    where = f"entries [{start}, {stop}) of {path}"
    if getattr(dataset, "sample_names", None):
        where += f" (sample {dataset.sample_of(path)})"
    return chunk, where


def context(dataset):
    ctx = _contexts.get(dataset)
    if ctx is None:
        ctx = _contexts[dataset] = EagerContext(dataset)
    return ctx


def define(node):
    """eager mode: compute a node now (Expr creation); an error gets a note saying where it was computed. Not an
    attribute (x.pt, v.deltaR before its call: a method) nor an unaligned node (ak.flatten): the operation that uses
    them computes them."""
    if _suspended or node.unaligned or (isinstance(node, Call) and node.fn is getattr):
        return
    ctx = context(node.space.dataset)
    try:
        ctx.value(node)
    except Exception as err:
        if hasattr(err, "add_note"):
            err.add_note(f"akstream eager mode: computing {node!r} on {ctx.where}")
        raise


def value(x, variation=None):
    """the values of a lazy column (Expr) or collection on the eager chunk (the first chunk of the input, or
    aks.eager(entries=..., sample=...)): numpy for flat columns, awkward otherwise. Works without eager mode too."""
    from .expr import Collection, Expr
    if isinstance(x, Collection):
        x = x.to_expr()
    if not isinstance(x, Expr):
        raise TypeError(f"aks.value takes a lazy column or collection, not {type(x).__name__} (a result: result.value "
                        f"computes it over every file, aks.compute(..., max_entries=n) over the first n entries)")
    node = x.node
    if node.unaligned:
        raise TypeError("aks.value of a column computed from ak.flatten: look at the row column it is unflattened into")
    ctx = context(node.space.dataset)
    return ctx.value(node) if variation is None else ctx.varied(variation, node)


def rows(space):
    """the number of rows of a selection on the eager chunk, and of the chunk."""
    ctx = context(space.dataset)
    return ctx.size(space), ctx.n, ctx.where


def show(x, label):
    """repr of an Expr / Collection in eager mode: where, and the values (or why they cannot be computed)."""
    try:
        v = value(x)
    except Exception as err:  # noqa: BLE001 (a repr does not raise)
        return f"{label} (eager mode: not computable, {type(err).__name__}: {str(err).splitlines()[0][:200]})"
    if isinstance(v, np.ndarray):
        text = np.array2string(v, threshold=10, edgeitems=4, max_line_width=100)
    elif isinstance(v, ak.Array):
        text = v._repr(100) if hasattr(v, "_repr") else str(v)
    else:
        text = repr(v)
    return f"{label} on {context(x.space.dataset).where}, {len(v)} rows:\n{text}"


@contextlib.contextmanager
def suspended():
    """no eager evaluation inside (aks.apply tracing: the graph a function makes must not depend on eager mode)."""
    global _suspended
    _suspended += 1
    try:
        yield
    finally:
        _suspended -= 1


class _Mode:
    def __init__(self, previous):
        self.previous = previous

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        _set(*self.previous)
        return False


def _set(on, entries, sample):
    global ON, ENTRIES, SAMPLE
    if (entries, sample) != (ENTRIES, SAMPLE):
        _contexts.clear()  # another chunk
    ON, ENTRIES, SAMPLE = bool(on), entries, sample


def eager(on=True, entries=None, sample=None):
    """eager mode on (or off): every lazy column defined from now on is also computed at once, on the first chunk of
    its input (all `step` entries of it; `entries=n`: only the first n; `sample=`: the first chunk of that sample of
    read_samples). Also a context manager: `with aks.eager(): ...` restores the previous mode at the end."""
    previous = (ON, ENTRIES, SAMPLE)
    _set(on, entries, sample)
    return _Mode(previous)


_env = os.environ.get("AKSTREAM_EAGER", "")
if _env not in ("", "0"):
    _set(True, int(_env) if _env.isdigit() and _env != "1" else None, None)
