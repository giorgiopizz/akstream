"""Results: what a pass over the data produces (histograms, sums, collected columns, ROOT files).

A result is a definition (the nodes it reads, its space, its options) plus a *state* (the accumulators), kept apart so
that worker processes fill their own states and the parent merges them.

Histograms (and sums / counts, histograms without axes) are filled with numpy bincount on a flat bin index. Varied
histograms are corrected per chunk: correction += fill(varied values of changed rows) - fill(nominal values of the
same rows), and varied = nominal + correction at the end; a bin with no entry in the variation is set to exactly 0. In
exact mode a varied histogram is instead filled with every row of its selection ("direct"), as a full recomputation.
"""
import functools

import awkward as ak
import numpy as np

from . import jagged
from . import rows as R
from .graph import lift

# ---------------------------------------------------------------- axes


class Regular:
    """uniform bins. convention "boost": index = floor((x - lo) / (hi - lo) * n), as boost-histogram / hist;
    "root": floor(n * (x - lo) / (hi - lo)), as ROOT's TAxis::FindBin (the two can differ by one bin at an edge)."""

    def __init__(self, bins, start, stop, name=None, label=None, convention="boost"):
        self.bins, self.start, self.stop = int(bins), float(start), float(stop)
        self.name, self.label = name, label
        if convention not in ("boost", "root"):
            raise ValueError("convention: 'boost' or 'root'")
        self.convention = convention

    def index(self, x):
        """bin index with flow: 0 underflow, 1..bins, bins+1 overflow (NaN -> overflow)."""
        if self.convention == "root":
            x = np.asarray(x, np.float64)
            inside = (x >= self.start) & (x < self.stop)
            with np.errstate(invalid="ignore"):  # NaN / inf: replaced below
                z = (self.bins * (x - self.start) / (self.stop - self.start)).astype(np.int64)
            z += 1
            return np.where(inside, z, np.where(x < self.start, 0, self.bins + 1))
        z = (np.asarray(x, np.float64) - self.start) / (self.stop - self.start)
        out = np.full(z.shape, self.bins + 1, np.int64)
        inside = (z >= 0) & (z < 1)
        out[inside] = (z[inside] * self.bins).astype(np.int64) + 1
        out[z < 0] = 0
        return out

    @property
    def size(self):
        return self.bins + 2

    def key(self):
        return ("r", self.bins, self.start, self.stop, self.convention)

    def to_hist(self, default="x"):
        import hist
        return hist.axis.Regular(self.bins, self.start, self.stop, name=self.name or default, label=self.label)


class Variable:
    def __init__(self, edges, name=None, label=None):
        self.edges = np.asarray(edges, np.float64)
        self.name, self.label = name, label

    def index(self, x):
        x = np.asarray(x, np.float64)
        out = np.searchsorted(self.edges, x, side="right")  # 0 underflow ... len(edges) overflow
        out[np.isnan(x)] = len(self.edges)
        return out.astype(np.int64)

    @property
    def size(self):
        return len(self.edges) + 1

    def key(self):
        return ("v",) + tuple(self.edges.tolist())

    def to_hist(self, default="x"):
        import hist
        return hist.axis.Variable(self.edges, name=self.name or default, label=self.label)


class IntCategory:
    """integer categories (as hist.axis.IntCategory): one bin per category, in the given order, plus an overflow bin
    for every other value."""

    def __init__(self, categories, name=None, label=None):
        self.categories = np.asarray(categories, np.int64).reshape(-1)
        if len(np.unique(self.categories)) != len(self.categories):
            raise ValueError(f"IntCategory: repeated categories in {self.categories.tolist()}")
        self.name, self.label = name, label
        self._order = np.argsort(self.categories, kind="stable")
        self._sorted = self.categories[self._order]

    def values(self, x):
        """the column as int64; a float column is refused (as boost-histogram), not truncated."""
        x = np.asarray(x)
        if x.dtype.kind not in "iub":
            raise TypeError(f"IntCategory axis {self.name or ''}: needs an integer (or bool) column, got {x.dtype} "
                            "(cast it, e.g. aks.values_astype(x, np.int64), or bin it with a Regular / Variable axis)")
        return x.astype(np.int64, copy=False)

    def index(self, x):
        x = self.values(x)
        n = len(self.categories)
        if n == 0:
            return np.zeros(x.shape, np.int64)
        pos = np.minimum(np.searchsorted(self._sorted, x), n - 1)
        out = self._order[pos].astype(np.int64)
        out[self._sorted[pos] != x] = n  # not a category: overflow
        return out

    @property
    def size(self):
        return len(self.categories) + 1

    def key(self):
        return ("c",) + tuple(self.categories.tolist())

    def to_hist(self, default="x"):
        import hist
        return hist.axis.IntCategory(self.categories.tolist(), name=self.name or default, label=self.label)


AXES = (Regular, Variable, IntCategory)


def make_axis(bins=None, range=None, edges=None, name=None, axis=None):
    if axis is not None:
        return _from_hist_axis(axis) if not isinstance(axis, AXES) else axis
    if edges is not None:
        return Variable(edges, name)
    if isinstance(bins, (list, tuple, np.ndarray)):
        return Variable(bins, name)
    if bins is None or range is None:
        raise ValueError("a histogram axis needs bins + range, or edges")
    return Regular(bins, range[0], range[1], name)


def _from_hist_axis(a):
    import boost_histogram as bh

    if isinstance(a, bh.axis.Regular) and a.transform is None:
        return Regular(a.size, a.edges[0], a.edges[-1], getattr(a, "name", None))
    if isinstance(a, (bh.axis.Regular, bh.axis.Variable)):
        return Variable(a.edges, getattr(a, "name", None))
    if isinstance(a, bh.axis.IntCategory):
        if a.traits.growth or not a.traits.overflow:
            raise TypeError(f"unsupported axis {a!r}: an IntCategory with an overflow bin and no growth")
        return IntCategory(list(a), getattr(a, "name", None), getattr(a, "label", None))
    raise TypeError(f"unsupported axis {a!r}: Regular, Variable or IntCategory (StrCategory needs string columns)")


# ---------------------------------------------------------------- accumulators
class Acc:
    """sum of weights, sum of squared weights and entry count per bin (flow included)."""
    __slots__ = ("sumw", "sumw2", "count")

    def __init__(self, size):
        self.sumw = np.zeros(size)
        self.sumw2 = np.zeros(size)
        self.count = np.zeros(size, np.int64)

    def add(self, other, sign=1):
        if sign > 0:
            self.sumw += other.sumw
            self.sumw2 += other.sumw2
            self.count += other.count
        else:
            self.sumw -= other.sumw
            self.sumw2 -= other.sumw2
            self.count -= other.count

    def reset(self):
        self.sumw[:] = 0
        self.sumw2[:] = 0
        self.count[:] = 0


class Result:
    """base class. `nodes()` are the graph nodes read; `space` the selection.

    A result is lazy: `result.value` runs the pass (for every result booked on the dataset) and returns the value
    (a hist.Hist, a float, an awkward array, ...); `result[...]` indexes the value."""
    variations = None  # set by aks.varied: the variation names to fill ("auto" = every one that affects the result)

    def __init__(self, frame):
        self.space = frame._space
        self.dataset = frame._dataset
        self.frame = frame
        self._value = None
        self._done = False
        self.dataset.booked.append(self)

    def __init_subclass__(cls, **kwargs):
        """a result whose construction fails (e.g. an unknown column) is not left booked: it would break every later
        compute of the dataset."""
        super().__init_subclass__(**kwargs)
        init = cls.__dict__.get("__init__")
        if init is None:
            return

        @functools.wraps(init)
        def checked_init(self, *args, **kw):
            try:
                init(self, *args, **kw)
            except BaseException:
                booked = getattr(getattr(self, "dataset", None), "booked", None)
                if booked is not None and self in booked:
                    booked.remove(self)
                raise
        cls.__init__ = checked_init

    def __getitem__(self, item):
        return self.value[item]

    def __getattr__(self, name):
        # only for attributes a result does not have: no computation here (the engine probes results with hasattr)
        if name.startswith("_"):
            raise AttributeError(name)
        raise AttributeError(f"{type(self).__name__!r} is a lazy akstream result and has no attribute {name!r}: "
                             f"`.value` computes it (e.g. h.value.{name})")

    def __repr__(self):
        state = f"computed: {type(self._value).__name__}" if self._done else "not computed yet; .value computes it"
        return f"<akstream {type(self).__name__} result, {state}>"

    def nodes(self):
        return []

    def all_nodes(self):
        return list(self.nodes()) + [s.mask for s in self.space.ancestors() if s.mask is not None]

    # --- state protocol
    def init_state(self):
        raise NotImplementedError

    def fill(self, state, ctx):
        raise NotImplementedError

    def end_chunk(self, state):
        pass

    def merge(self, a, b):
        raise NotImplementedError

    def finalize(self, state):
        raise NotImplementedError

    # --- lazy value (computes every booked result of the dataset in one pass, as RDataFrame)
    @property
    def value(self):
        if not self._done:
            from .engine import compute
            pending = [r for r in self.dataset.booked if not r._done]
            compute(*pending)
        return self._value

    def _set(self, value):
        self._value, self._done = value, True
        if self in self.dataset.booked:
            self.dataset.booked.remove(self)


def _boost_axis(a):
    """the boost-histogram axis with the same binning as an akstream axis, or None (ROOT convention)."""
    import boost_histogram as bh
    if isinstance(a, Variable):
        return bh.axis.Variable(a.edges)
    if isinstance(a, Regular) and a.convention == "boost":
        return bh.axis.Regular(a.bins, a.start, a.stop)
    if isinstance(a, IntCategory):
        return bh.axis.IntCategory(a.categories.tolist(), overflow=True)
    return None


_BOOST_CACHE = {}


def _boost_hists(axes, ntargets):
    """(Weight-storage, Int64-storage) boost histograms with a leading target axis, cached and reset; None when an
    axis has no boost equivalent."""
    key = (tuple(a.key() for a in axes), ntargets)
    hit = _BOOST_CACHE.get(key)
    if hit is None:
        import boost_histogram as bh
        baxes = [_boost_axis(a) for a in axes]
        if any(b is None for b in baxes):
            hit = _BOOST_CACHE[key] = False
        else:
            target = bh.axis.Integer(0, ntargets, underflow=False, overflow=False)
            hit = _BOOST_CACHE[key] = (bh.Histogram(target, *baxes, storage=bh.storage.Weight()),
                                       bh.Histogram(target, *baxes, storage=bh.storage.Int64()))
    if hit is False:
        return None
    hit[0].reset()
    hit[1].reset()
    return hit


def _per_row_none(x):
    """(numpy values, valid or None) of a per-row column: an option array (None: no value) is filled with 0."""
    if isinstance(x, ak.Array) and x.ndim == 1:
        if x.layout.is_option:
            return np.asarray(ak.fill_none(x, 0)), ~np.asarray(ak.is_none(x), bool)
        return np.asarray(x), None
    return x, None


def _flat_columns(columns, weight):
    """flat columns and weights of one fill: jagged columns give one entry per object, per-row ones are repeated. An
    entry with None in any column or in the weight is not filled; `keep` (None: every entry) says which were kept,
    before the removal (to select the matching rows of a per-entry target)."""
    counts = None
    for c in columns:
        if isinstance(c, ak.Array) and c.ndim > 1:
            counts = np.asarray(ak.num(c, axis=1))
            break
    flat, keep = [], None

    def drop(valid):
        nonlocal keep
        if valid is not None:
            keep = valid if keep is None else keep & valid

    for c in columns:
        if isinstance(c, ak.Array) and c.ndim > 1:
            v = ak.flatten(c, axis=1)
            if v.layout.is_option:
                drop(~np.asarray(ak.is_none(v), bool))
                v = ak.fill_none(v, 0)
            flat.append(np.asarray(v))
        else:
            c, valid = _per_row_none(c)
            flat.append(c if counts is None else jagged.repeat(c, counts))
            drop(valid if counts is None or valid is None else jagged.repeat(valid, counts))
    if weight is not None:
        weight, valid = _per_row_none(weight)
        weight = np.asarray(weight, np.float64)
        if counts is not None:
            weight = jagged.repeat(weight, counts)
            valid = None if valid is None else jagged.repeat(valid, counts)
        drop(valid)
    if keep is not None:
        flat = [x[keep] for x in flat]
        weight = None if weight is None else weight[keep]
    return flat, weight, counts, keep


def accumulate(axes, columns, weight, target=None, ntargets=1, n=None):
    """(entries, sum w, sum w^2) per bin (flow included) of ntargets histograms sharing the axes, flattened with the
    target outermost; `target` gives each row's histogram (None: all in histogram 0). Boost-convention axes are binned
    and accumulated by boost-histogram (C++); ROOT-convention axes by numpy (bin index + bincount)."""
    size = int(np.prod([a.size for a in axes])) if axes else 1
    total = size * ntargets
    flat, w, counts, keep = _flat_columns(columns, weight)
    flat = [a.values(x) if isinstance(a, IntCategory) else x for a, x in zip(axes, flat)]
    if target is not None and counts is not None:
        target = jagged.repeat(target, counts)
    if target is not None and keep is not None:
        target = np.asarray(target)[keep]
    rows = len(flat[0]) if flat else (len(w) if w is not None else int(n or 0))
    hists = _boost_hists(axes, ntargets) if axes and rows > 0 else None
    if hists is not None:
        hw, hc = hists
        t = np.zeros(rows, np.int64) if target is None else np.asarray(target, np.int64)
        if w is None:
            hc.fill(t, *flat)
            count = np.asarray(hc.view(flow=True)).reshape(-1).astype(np.int64)
            return count, count.astype(np.float64), count.astype(np.float64)
        hw.fill(t, *flat, weight=w)
        hc.fill(t, *flat)
        view = hw.view(flow=True)
        return (np.asarray(hc.view(flow=True)).reshape(-1).astype(np.int64), np.asarray(view.value).reshape(-1).copy(),
                np.asarray(view.variance).reshape(-1).copy())
    index = np.zeros(rows, np.int64)
    stride = 1
    for axis, x in zip(reversed(axes), reversed(flat)):
        index += axis.index(x) * stride
        stride *= axis.size
    if target is not None:
        index += np.asarray(target, np.int64) * size
    count = np.bincount(index, minlength=total)
    if w is None:
        f = count.astype(np.float64)
        return count, f, f.copy()
    return count, np.bincount(index, weights=w, minlength=total), np.bincount(index, weights=w * w, minlength=total)


def _fill_arrays(axes, columns, weight):
    """flat bin index + flat weights of one fill; jagged columns (one entry per object) broadcast the per-row ones."""
    counts = None
    for c in columns:
        if not isinstance(c, np.ndarray):
            counts = np.asarray(ak.num(c, axis=1))
            break
    flat = []
    for c in columns:
        if isinstance(c, np.ndarray):
            flat.append(c if counts is None else jagged.repeat(c, counts))
        else:
            v = ak.flatten(c, axis=1)
            flat.append(np.asarray(ak.fill_none(v, np.nan)) if v.layout.is_option else np.asarray(v))
    if weight is not None:
        weight = np.asarray(weight, np.float64)
        if counts is not None:
            weight = jagged.repeat(weight, counts)
    index = np.zeros(len(flat[0]) if flat else (len(weight) if weight is not None else 0), np.int64)
    stride = 1
    for axis, x in zip(reversed(axes), reversed(flat)):
        index += axis.index(x) * stride
        stride *= axis.size
    return index, weight


_lift = lift


class Hist(Result):
    """a weighted histogram (no axes: a sum / count)."""
    _deferred = ()  # [(sum result, power)]: sums inside the weight, applied at the end (engine._resolve_scalars)

    def __init__(self, frame, columns, axes, weight=None, name=None):
        super().__init__(frame)
        self.columns = [_lift(c.node) for c in columns]
        self.weight = _lift(weight.node) if weight is not None else None
        self.axes = axes
        self.size = int(np.prod([a.size for a in axes])) if axes else 1
        self.name = name

    def nodes(self):
        return self.columns + ([self.weight] if self.weight is not None else [])

    def init_state(self):
        # corr: variation -> correction to nominal; direct: variation -> varied histogram (exact mode)
        return {"nominal": Acc(self.size), "chunk": Acc(self.size), "corr": {}, "direct": {}}

    def _acc(self, columns, weight, n):
        acc = Acc(self.size)
        count, sumw, sumw2 = accumulate(self.axes, columns, weight, n=n)
        acc.count += count
        acc.sumw += sumw
        acc.sumw2 += sumw2
        return acc

    def _fill_with(self, get, n):
        cols = [get(c) for c in self.columns]
        return self._acc(cols, get(self.weight) if self.weight is not None else None, n)

    def fill(self, state, ctx):
        acc = self._fill_with(lambda node: ctx.value_at(node, self.space), ctx.size(self.space))
        state["chunk"] = acc
        state["nominal"].add(acc)

    def merge(self, a, b):
        a["nominal"].add(b["nominal"])
        for kind in ("corr", "direct"):
            for v, c in b[kind].items():
                if v in a[kind]:
                    a[kind][v].add(c)
                else:
                    a[kind][v] = c
        return a

    def _finish(self, acc):
        if not self.axes:
            return {"sumw": float(acc.sumw[0]), "sumw2": float(acc.sumw2[0]), "count": int(acc.count[0])}
        import hist
        h = hist.Hist(*[a.to_hist(f"x{i}" if len(self.axes) > 1 else "x") for i, a in enumerate(self.axes)], storage=hist.storage.Weight(), name=self.name)
        shape = tuple(a.size for a in self.axes)
        view = h.view(flow=True)
        view.value = acc.sumw.reshape(shape)
        view.variance = acc.sumw2.reshape(shape)
        h._akstream_count = acc.count.reshape(shape)  # unweighted entries per bin (ROOT fEntries)
        return h

    def _scale(self, sample):
        """the product of the deferred sums (per sample) to the powers they enter the weight with."""
        f = 1.0
        for res, p in self._deferred:
            v = res._value
            f *= float(v[sample] if isinstance(v, dict) else v) ** p
        return f

    def finalize(self, state, sample=None):
        out = self._finalize(state)
        if not self._deferred:
            return out
        f = self._scale(sample)
        for h in (out.values() if self.variations is not None else [out]):
            if isinstance(h, dict):  # no axes: a sum
                h["sumw"] *= f
                h["sumw2"] *= f * f
            else:
                view = h.view(flow=True)
                view.value *= f
                view.variance *= f * f
        return out

    def _finalize(self, state):
        nominal = self._finish(state["nominal"])
        if self.variations is None:
            return nominal
        out = {"nominal": nominal}
        for v in self.variation_names:
            if v in state["direct"]:
                out[v] = self._finish(state["direct"][v])
                continue
            acc = Acc(self.size)
            acc.add(state["nominal"])
            if v in state["corr"]:
                acc.add(state["corr"][v])
                empty = acc.count == 0
                acc.sumw[empty] = 0.0
                acc.sumw2[empty] = 0.0
            out[v] = self._finish(acc)
        return out


class Sum(Hist):
    def __init__(self, frame, column=None, weight=None):
        # sum(column * weight): a histogram without axes, weighted by the product
        if column is not None and weight is not None:
            weight = column * weight
        elif column is not None:
            weight = column
        super().__init__(frame, [], [], weight)

    def finalize(self, state, sample=None):
        out = super().finalize(state, sample)
        pick = (lambda d: d["sumw"]) if self.weight is not None else (lambda d: d["count"])
        if self.variations is None:
            return pick(out)
        return {k: pick(v) for k, v in out.items()}


class Report:
    """a cutflow: entries (or sum of weights) after each filter of a chain, filled with every other result."""

    def __init__(self, steps):
        self.steps = steps  # [(label, Sum)]

    @property
    def value(self):
        values = [r.value for _, r in self.steps]
        if values and isinstance(values[0], dict):  # several samples: one cutflow each
            return {name: self._rows([v[name] for v in values]) for name in values[0]}
        return self._rows(values)

    def _rows(self, values):
        out, prev = [], None
        first = None
        for (label, _), n in zip(self.steps, values):
            first = n if first is None else first
            out.append((label, n, n / prev if prev else float("nan"), n / first if first else float("nan")))
            prev = n
        return out

    def __repr__(self):
        value = self.value
        if isinstance(value, dict):
            return "\n\n".join(f"{name}:\n" + self._table(rows) for name, rows in value.items())
        return self._table(value)

    def _table(self, rows):
        width = max(len(r[0]) for r in rows)
        lines = [f"{label:<{width}}  {n:>14.6g}  {eff:8.2%}  {cum:8.2%}" if i else f"{label:<{width}}  {n:>14.6g}"
                 for i, (label, n, eff, cum) in enumerate(rows)]
        return "\n".join(lines)


class GroupSum(Result):
    """sum of a column (or count) per distinct value of a key column (nominal only): {key: value}."""

    def __init__(self, frame, key, column=None, weight=None):
        super().__init__(frame)
        self.key = key.node
        if column is not None and weight is not None:
            weight = column * weight
        elif column is not None:
            weight = column
        self.weight = weight.node if weight is not None else None

    def nodes(self):
        return [self.key] + ([self.weight] if self.weight is not None else [])

    def init_state(self):
        return {}

    def fill(self, state, ctx):
        keys = np.asarray(ctx.value(self.key))
        uniq, inverse = np.unique(keys, return_inverse=True)
        if self.weight is None:
            sums = np.bincount(inverse, minlength=len(uniq))
        else:
            sums = np.bincount(inverse, weights=np.asarray(ctx.value(self.weight), np.float64), minlength=len(uniq))
        for k, v in zip(uniq.tolist(), sums.tolist()):
            state[k] = state.get(k, 0) + v

    def merge(self, a, b):
        for k, v in b.items():
            a[k] = a.get(k, 0) + v
        return a

    def finalize(self, state):
        return dict(sorted(state.items()))


class Collect(Result):
    """the values of some columns, concatenated over all chunks (nominal only; with several samples, over all of
    them: add the "sample" column to tell them apart)."""
    per_sample = False

    def __init__(self, frame, columns, names=None):
        super().__init__(frame)
        self.names = list(names) if names is not None else list(columns)
        self.columns = [frame._column_node(c) for c in columns]

    def nodes(self):
        return self.columns

    def init_state(self):
        return {n: [] for n in self.names}

    def fill(self, state, ctx):
        for name, node in zip(self.names, self.columns):
            state[name].append(_copy(ctx.value(node)))

    def merge(self, a, b):
        for k in a:
            a[k].extend(b[k])
        return a

    def finalize(self, state):
        out = {name: _concat(parts) for name, parts in state.items()}
        if any(isinstance(v, dict) for v in out.values()):
            return out  # a dict-valued column (aks.apply returning a dict): a dict of columns
        return ak.zip(out, depth_limit=1) if out else ak.Array([])


def _copy(v):
    if isinstance(v, dict):
        return {k: _copy(x) for k, x in v.items()}
    return ak.to_packed(v) if isinstance(v, ak.Array) else np.array(v, copy=True)


def _concat(parts):
    if not parts:
        return np.empty(0)
    if isinstance(parts[0], dict):
        return {k: _concat([p[k] for p in parts]) for k in parts[0]}
    if all(isinstance(p, np.ndarray) for p in parts):
        return np.concatenate(parts)
    return ak.concatenate(parts)


class ToRoot(Result):
    """write columns to a ROOT TTree with akstream.root (collections as nX + X_field branches; ("X", [fields]) writes a
    collection with only those fields; strings as TLeafC).

    With aks.varied(...) and a plain path: one file for every variation, as RDataFrame's Snapshot with
    fIncludeVariations. Its rows are those of the selection in the nominal or in at least one variation, in entry order:
        col              the nominal value on every row (also where only a variation selects the row)
        col__<v>         where variation v can change col ("jes:up" -> col__jes_up; a collection X: nX__jes_up and
                         X_<field>__jes_up), its value where v selects the row, 0 / an empty list elsewhere
        passed           the nominal selection keeps the row
        passed__<v>      only for the variations that can change the selection: v keeps the row
    With {variation} (or {group} / {tag}: "jet:jes_up" -> group "jet", tag "jes_up"; the nominal is "nominal" for all
    three) in `path`: one file per variation, holding the rows of its selection with its values. Either way, per chunk:
    the nominal rows with the rows a variation changes replaced by their recomputation (fused engine)."""

    merged = False  # one file for every variation (set by plan_layout)

    def __init__(self, frame, path, columns, tree="Events", basket_entries=200_000, compression=None):
        super().__init__(frame)
        self.path, self.tree = str(path), tree
        self.basket_entries = basket_entries
        self.compression = compression
        self.names, self.columns = [], []
        from .expr import Collection
        # several samples: one file per sample with {sample} in the path, else one file with a "sample" column
        self.per_sample = "{sample}" in self.path
        columns = list(columns)
        if getattr(frame._dataset, "sample_names", None) and not self.per_sample and "sample" not in columns:
            columns.append("sample")
        for c in columns:
            if isinstance(c, tuple):  # ("Jet", ["pt", "eta", ...]): a collection with only these fields
                c, fields = c
                col = frame[c][list(fields)]
            else:
                col = frame[c]
            if isinstance(col, Collection):
                for f in col.fields:
                    self.names.append((c, f))
                    self.columns.append(col.field(f).node)
            else:
                self.names.append((c, None))
                self.columns.append(frame._column_node(c))
        self.out_names = list(self.names)

    def nodes(self):
        return self.columns

    def plan_layout(self, plan):
        """with every variation in one file: the varied columns of each variation, the variations that can change the
        selection (they get a passed__<v> flag), and the written names."""
        self.merged = self.variations is not None and not any(k in self.path for k in ("{variation}", "{group}", "{tag}"))
        if not self.merged:
            return
        self.selection_variations = [v for v in self.variation_names if self.space.id in plan.fused[v].space_affected]
        self.varied_columns = {v: [i for i, n in enumerate(self.columns) if n.id in plan.fused[v].value_affected]
                               for v in self.variation_names}
        out = list(self.names)
        for v in self.variation_names:
            suffix = "__" + v.replace(":", "_")
            out += [(self.names[i][0] + suffix, self.names[i][1]) for i in self.varied_columns[v]]
        out.append(("passed", None))
        out += [("passed__" + v.replace(":", "_"), None) for v in self.selection_variations]
        names = [_flat_name(c, f) for c, f in out]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise ValueError(f"varied {type(self).__name__}: names written twice {dup}")
        self.out_names = out

    def init_state(self):
        return {"writers": {}, "part": None, "sample": None, "chunk": None, "corr": {}}

    # ------------------------------------------------------------ writers (one per variation)
    SUFFIX = ".root"

    def _file_path(self, variation, part, sample=None):
        path = self.path
        fields = {"sample": sample} if self.per_sample else {}
        if self.variations is not None and not self.merged:
            if not any(k in path for k in ("{variation}", "{group}", "{tag}")):
                raise ValueError(f"a varied to_root path needs {{variation}} (or {{group}} / {{tag}}): {path}")
            group, _, tag = variation.partition(":")
            fields.update(variation=variation, group=group, tag=tag or group)
        if fields:
            path = path.format(**fields)
        return path if part is None else path.replace(self.SUFFIX, f"_part{part}{self.SUFFIX}")

    def _writer(self, state, variation):
        w = state["writers"].get(variation)
        if w is None:
            w = state["writers"][variation] = {"path": None, "file": None, "tree": None, "buffer": [], "buffered": 0,
                                               "entries": 0}
        return w

    def _append(self, state, variation, values, n):
        w = self._writer(state, variation)
        w["buffer"].append([ak.to_packed(v) if isinstance(v, ak.Array) else np.array(v, copy=True) for v in values])
        w["buffered"] += n
        if w["buffered"] >= self.basket_entries:
            self._flush(state, variation)

    # ------------------------------------------------------------ nominal
    def fill(self, state, ctx):
        values = [ctx.value(n) for n in self.columns]
        n = ctx.size(self.space)
        if not self.merged:
            self._append(state, "nominal", values, n)
        if self.variations is not None:
            ids = ctx.index(self.space)
            state["chunk"] = (np.arange(ctx.n) if ids is None else ids, values)
            state["corr"] = {}
            if self.merged:
                state["ctx"] = ctx  # the nominal values of the rows only a variation selects are computed at the end

    # ------------------------------------------------------------ variations
    def record_variation(self, state, variation, changed, ids, values, replace_all=False):
        """the rows `ids` (root ids, sorted) of this chunk's varied selection with their varied values, computed for the
        `changed` root ids (replace_all: every row was recomputed)."""
        state["corr"][variation] = (changed, ids, values, replace_all)

    def _varied_rows(self, state, v):
        """(root ids, values) of the rows of variation v's selection in this chunk."""
        ids, nominal = state["chunk"]
        hit = state["corr"].get(v)
        if hit is None:  # nothing changes in this chunk
            return ids, nominal
        changed, new_ids, new_values, replace_all = hit
        if replace_all:
            return new_ids, new_values
        keep = np.flatnonzero(~R.member(ids, changed))
        all_ids = np.concatenate([ids[keep], new_ids])
        order = np.argsort(all_ids, kind="stable")
        from_new = order >= len(keep)
        return all_ids[order], [R.combine(R.take(a, keep), b, from_new) for a, b in zip(nominal, new_values)]

    def end_chunk(self, state):
        if self.variations is None or state["chunk"] is None:
            return
        if self.merged:
            self._end_chunk_merged(state)
        else:
            for v in self.variation_names:
                ids, values = self._varied_rows(state, v)
                self._append(state, v, values, len(ids))
        state["chunk"], state["corr"] = None, {}
        state.pop("ctx", None)

    def _end_chunk_merged(self, state):
        from .fused import NominalOnRows
        ids, nominal = state["chunk"]
        varied = {v: self._varied_rows(state, v) for v in self.variation_names}
        rows = R.union(ids, *[varied[v][0] for v in self.selection_variations])
        base = nominal
        if len(rows) > len(ids):  # rows only a variation selects: their nominal values
            extra = rows[~R.member(rows, ids)]
            sub = NominalOnRows(state["ctx"], extra)
            values = []
            for i, n in enumerate(self.columns):
                try:
                    values.append(sub.value(n))
                except Exception as err:  # noqa: BLE001 (e.g. jets[:, 1] where the nominal has one jet)
                    values.append(_default_rows(nominal[i], len(extra)))
                    if not state.setdefault("warned", set()) & {i}:
                        state["warned"].add(i)
                        import warnings
                        name = _flat_name(*self.names[i])
                        warnings.warn(f"varied {type(self).__name__}: the nominal value of {name} cannot be computed on "
                                      f"the rows only a variation selects ({type(err).__name__}: {err}): written as "
                                      f"0 / empty there (passed is False on those rows)", RuntimeWarning, stacklevel=2)
            from_extra = R.member(rows, extra)
            base = [R.combine(a, b, from_extra) for a, b in zip(nominal, values)]
        out = list(base)
        for v in self.variation_names:
            vids, vvals = varied[v]
            present = R.member(rows, vids) if len(vids) != len(rows) else None
            for i in self.varied_columns[v]:
                x = vvals[i]
                out.append(x if present is None else R.combine(_default_rows(x, int((~present).sum())), x, present))
        out.append(R.member(rows, ids))
        out += [R.member(rows, varied[v][0]) for v in self.selection_variations]
        self._append(state, "merged", out, len(rows))

    # ------------------------------------------------------------ output
    def _branches(self, parts):
        groups = {}
        for (col, field), i in zip(self.out_names, range(len(self.out_names))):
            vals = [p[i] for p in parts]
            v = np.concatenate(vals) if all(isinstance(x, np.ndarray) for x in vals) else ak.concatenate(vals)
            if field is None:
                groups[col] = v
            else:
                groups.setdefault(col, {})[field] = v
        return {k: (ak.zip(v) if isinstance(v, dict) else v) for k, v in groups.items()}

    def _flush(self, state, variation):
        w = self._writer(state, variation)
        if not w["buffer"]:
            return
        from . import root
        data = self._branches(w["buffer"])
        if w["file"] is None:
            path = self._file_path(variation, state["part"], state.get("sample"))
            w["file"] = w["tree"] = root.TreeWriter(path, self.tree, self.compression, field_name=_field_name)
            w["path"] = path
        if w["buffered"] or not w["file"].entries:
            w["tree"].extend(data)  # zero rows: the first extend still types the branches
        w["entries"] += w["buffered"]
        w["buffer"], w["buffered"] = [], 0

    def end_task(self, state):
        names = ["merged"] if self.merged else \
            ["nominal"] + list(getattr(self, "variation_names", []) if self.variations is not None else [])
        for v in names:
            self._flush(state, v)  # zero-row chunks are buffered too: an empty selection still writes its typed tree
            w = state["writers"].get(v)
            if w is None:
                continue
            if w["file"] is not None:
                w["file"].close()
        out = {v: {"path": [w["path"]] if w["path"] else [], "entries": w["entries"]}
               for v, w in state["writers"].items()}
        state.clear()
        state.update({"outputs": out})
        return state

    def merge(self, a, b):
        out = {}
        for v in set(a["outputs"]) | set(b["outputs"]):
            x, y = a["outputs"].get(v, {"path": [], "entries": 0}), b["outputs"].get(v, {"path": [], "entries": 0})
            out[v] = {"path": x["path"] + y["path"], "entries": x["entries"] + y["entries"]}
        return {"outputs": out}

    def finalize(self, state):
        out = {v: {"files": o["path"], "entries": o["entries"]} for v, o in state["outputs"].items()}
        if self.merged:
            return out.get("merged", {"files": [], "entries": 0})
        return out if self.variations is not None else out["nominal"]


def _field_name(outer, inner):
    """the branch of field `inner` of the collection `outer`: X_<inner>, and X_<inner>__<v> for a varied collection
    X__<v> (its counter is nX__<v>)."""
    if outer == "":
        return inner
    base, sep, variation = outer.partition("__")
    return f"{base}_{inner}__{variation}" if sep else f"{outer}_{inner}"


def _flat_name(col, field):
    return col if field is None else _field_name(col, field)


def _default_rows(like, k):
    """k rows of 0 (numbers) or empty lists (lists of numbers) of the type of `like`: a varied column where its
    variation does not select the row (as RDataFrame's default-constructed values)."""
    from . import jagged
    if isinstance(like, np.ndarray):
        return np.zeros((k,) + like.shape[1:], like.dtype)
    s = jagged.simple(like)
    if s is not None:
        return jagged.wrap(np.zeros(k + 1, np.int64), s[1][:0])
    return ak.Array([None] * k)


class ToParquet(ToRoot):
    """write columns to a flat-ntuple parquet file with pyarrow, as ToRoot (the same rows per variation): plain columns
    as they are, a collection as nX (int32; counters=False: none) + X_<field> list columns. One row group per
    `row_group_entries` rows."""

    SUFFIX = ".parquet"

    def __init__(self, frame, path, columns, row_group_entries=200_000, compression="auto", counters=True):
        from .io import _pyarrow
        _pyarrow()
        super().__init__(frame, path, columns, None, row_group_entries, compression)
        self.counters = counters
        names = [c if f is None else f"{c}_{f}" for c, f in self.names]
        if counters:
            names += [f"n{c}" for c in dict.fromkeys(c for c, f in self.names if f is not None)]
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise ValueError(f"to_parquet: columns written twice {dup} (a collection's counter nX and fields X_f come "
                             f"with it: drop the explicit column, or counters=False)")

    def _table(self, parts):
        import awkward as ak
        from .io import _pyarrow
        pa = _pyarrow()
        names, arrays, counters = [], [], {}
        for i, (col, field) in enumerate(self.out_names):
            vals = [p[i] for p in parts]
            v = np.concatenate(vals) if all(isinstance(x, np.ndarray) for x in vals) else ak.concatenate(vals)
            arr, counts = _to_arrow(pa, v)
            if field is not None and self.counters and col not in counters:
                counters[col] = len(names)
                names.append(f"n{col}")
                arrays.append(pa.array(np.zeros(len(v), np.int32) if counts is None else counts.astype(np.int32)))
            names.append(_flat_name(col, field))
            arrays.append(arr)
        return pa.Table.from_arrays(arrays, names=names)

    def _flush(self, state, variation):
        w = self._writer(state, variation)
        if not w["buffer"]:
            return
        table = self._table(w["buffer"])
        if w["file"] is None:
            path = self._file_path(variation, state["part"], state.get("sample"))
            w["file"] = _pyarrow_writer(path, table.schema, self.compression)
            w["path"] = path
        elif table.schema != w["file"].schema:
            table = table.cast(w["file"].schema)
        if w["buffered"]:
            w["file"].write_table(table)
        w["entries"] += w["buffered"]
        w["buffer"], w["buffered"] = [], 0


def _pyarrow_writer(path, schema, compression):
    from .io import _pyarrow
    pa = _pyarrow()
    if compression == "auto":  # not every pyarrow build has zstd (LCG_110's has not)
        compression = "zstd" if pa.Codec.is_available("zstd") else "snappy"
    return pa.parquet.ParquetWriter(path, schema, compression=compression or "none")


def _to_arrow(pa, v):
    """(pyarrow array, counts per row or None) of a column: numpy as is, lists of numbers as a 32-bit list array
    (64-bit offsets past 2^31 elements), anything else (option types) through awkward."""
    import awkward as ak
    from . import jagged
    if isinstance(v, np.ndarray):
        return pa.array(v), None
    s = jagged.simple(v)
    if s is not None:
        offsets, data = s
        kind = pa.ListArray if offsets[-1] < 2 ** 31 else pa.LargeListArray
        dtype = np.int32 if kind is pa.ListArray else np.int64
        return kind.from_arrays(pa.array(offsets.astype(dtype)), pa.array(data)), np.diff(offsets)
    arr = ak.to_arrow(v, extensionarray=False, list_to32=True)
    counts = np.asarray(ak.fill_none(ak.num(v, axis=1), 0)) if v.ndim > 1 else None
    return arr, counts


def to_hist(histos):
    """{sample: hist} or {sample: {variation: hist}} (the value of a histogram of aks.read_samples) as one hist.Hist
    with a "dataset" StrCategory axis of the samples (hist reserves "sample") and a "variation" one after the
    histogram's axes: h[..., hist.loc("DY")]. A variation a sample does not have (data and a JES variation) is that
    sample's nominal there."""
    import hist
    samples = list(histos)
    varied = isinstance(next(iter(histos.values())), dict)
    variations = list(dict.fromkeys(v for name in samples for v in histos[name])) if varied else None
    first = next(iter(histos.values()))
    h0 = first["nominal"] if varied else first
    axes = list(h0.axes) + [hist.axis.StrCategory(samples, name="dataset")]
    if varied:
        axes.append(hist.axis.StrCategory(variations, name="variation"))
    out = hist.Hist(*axes, storage=hist.storage.Weight(), name=h0.name)
    view = out.view(flow=True)
    for i, name in enumerate(samples):
        for j, v in enumerate(variations or [None]):
            h = histos[name] if v is None else histos[name].get(v, histos[name]["nominal"])
            src = h.view(flow=True)
            dst = view[..., i] if v is None else view[..., i, j]
            dst["value"] = src.value
            dst["variance"] = src.variance
    return out
